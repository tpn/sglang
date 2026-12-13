# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Fused EAGLE-2 / EAGLE-3 / MTP tree drafting and construction via ``cuda.coop.cutlass``.

Fuses three multi-launch speculative-decoding bottlenecks on Hopper/Blackwell into
single-launch, CUDA-Graph-safe CUTLASS CuTe DSL kernels with LTO-inlined CUB block
primitives (``coop.topk_max_keys``, ``coop.merge_sort_keys``, ``coop.sum``):

1. ``coop_select_top_k_tokens_later``: Fuses parent-child score expansion,
   deterministic Top-K selection + descending sort, token gather, parent offset
   bookkeeping, and hidden-state branch gather into 1 launch per draft step.
2. ``coop_organize_draft_results``: Fuses multi-step ``score_list`` / ``token_list`` /
   ``parents_list`` concatenation, global candidate Top-K selection, ascending
   index sort, and token gather into 1 launch without intermediate HBM buffers.
3. ``coop_build_tree_kernel_efficient``: Fuses ``bonus_tokens`` prepend,
   ``retrieve_*`` buffer initialization, cooperative sequence-length prefix reduction,
   parallel ``O(1)``/SMEM parent-child/sibling link construction, and tree attention
   mask generation (``FULL_MASK``, ``QLEN_ONLY``, ``QLEN_ONLY_BITPACKING``) into 1 launch.

Imports and toolchain checks are lazily guarded so CUDA 12, ROCm, CPU, or
``nvidia-cutlass-dsl<4.9`` environments fall back cleanly to SGLang's stock path.
"""

import functools
import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import torch

from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_MAX_TENSOR_EXTENT = 1 << 42
_MAX_ORGANIZE_CANDIDATES = 2048
_MAX_VERIFY_TOKENS = 1024
_MAX_STEP_TOPK = 32

_coop_runtime_disabled = False
_logged_eagle_dispatch: set[str] = set()
_compiled_select_later_cache: Dict[Tuple[Any, ...], Any] = {}
_compiled_organize_cache: Dict[Tuple[Any, ...], Any] = {}
_compiled_build_tree_cache: Dict[Tuple[Any, ...], Any] = {}


def _log_eagle_dispatch_once(kernel_name: str) -> None:
    if kernel_name not in _logged_eagle_dispatch:
        _logged_eagle_dispatch.add(kernel_name)
        logger.info("Using cuda.coop.cutlass fused EAGLE kernel: %s", kernel_name)


@functools.lru_cache(maxsize=1)
def _resolve_cute_gpu_arch_flag() -> Optional[str]:
    """Return ``""`` when NVRTC natively supports ``compute_{major}{minor}a``,
    a forward-compatible family flag (e.g. ``" --gpu-arch sm_103f"`` on Vera Rubin
    SM 10.7 with CUDA 13.2-13.4 NVRTC) when supported, or ``None`` if unsupported."""
    if os.environ.get("CUTE_DSL_ARCH"):
        return ""
    major, minor = torch.cuda.get_device_capability()
    from cuda.bindings import nvrtc

    def _nvrtc_accepts(compute_arch: str) -> bool:
        err, prog = nvrtc.nvrtcCreateProgram(b"", b"arch_probe.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            return False
        try:
            c_err = nvrtc.nvrtcCompileProgram(
                prog, 1, [f"--gpu-architecture={compute_arch}".encode("ascii")]
            )[0]
            return c_err == nvrtc.nvrtcResult.NVRTC_SUCCESS
        finally:
            nvrtc.nvrtcDestroyProgram(prog)

    if _nvrtc_accepts(f"compute_{major}{minor}a"):
        return ""
    if major == 10:
        for fam in ("103f", "100f"):
            if _nvrtc_accepts(f"compute_{fam}"):
                return f" --gpu-arch sm_{fam}"
    if major == 12:
        for fam in ("120f", "120a"):
            if _nvrtc_accepts(f"compute_{fam}"):
                return f" --gpu-arch sm_{fam}"
    return None


@functools.lru_cache(maxsize=1)
def _probe_coop_toolchain() -> bool:
    """Return True iff CUDA 13 (13.1-13.4 NVRTC/nvJitLink), CuTe DSL >=4.9, and
    ``cuda.coop.cutlass`` are importable and compatible on the active CUDA device."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        major, _ = torch.cuda.get_device_capability()
        if major < 8:
            return False

        import cuda.bindings.driver  # noqa: F401
        import cuda.coop.cutlass as coop  # noqa: F401
        import cutlass  # noqa: F401
        import cutlass.cute  # noqa: F401
        from cuda.coop.cutlass._compiler._nvrtc import resolve_compile_context

        ctx = resolve_compile_context(
            ("cub/block/block_load.cuh", "cuda/std/cstdint", "nv/target")
        )
        nvrtc_major, nvrtc_minor = ctx.nvrtc_version
        jit_major, jit_minor = ctx.nvjitlink_version
        if nvrtc_major != 13 or not (1 <= nvrtc_minor <= 4):
            return False
        if jit_major != 13 or jit_minor < nvrtc_minor:
            return False
        if _resolve_cute_gpu_arch_flag() is None:
            return False
        return True
    except Exception as exc:
        logger.debug(
            "cuda.coop.cutlass toolchain unavailable, using stock path: %s", exc
        )
        return False


def is_coop_eagle_tree_available() -> bool:
    """Whether the ``cuda.coop.cutlass`` EAGLE tree fast path is active."""
    if _coop_runtime_disabled:
        return False
    if not envs.SGLANG_OPT_SPEC_COOP_EAGLE_TREE.get():
        return False
    return _probe_coop_toolchain()


def _disable_coop_on_compile_error(op_name: str, exc: BaseException) -> None:
    global _coop_runtime_disabled
    if not _coop_runtime_disabled:
        logger.warning(
            "Disabling cuda.coop.cutlass EAGLE fast path after %s compile failure: %s",
            op_name,
            exc,
        )
    _coop_runtime_disabled = True


def _is_batch_row_contiguous(tensor: torch.Tensor, bs: int) -> Tuple[bool, int, int]:
    """Check whether each batch slice ``tensor[b]`` is contiguous in memory.

    Returns ``(ok, row_width, batch_stride)`` where ``batch_stride`` may be 0 for
    broadcast/expanded views such as ``arange(...).expand(bs, -1)``.
    """
    if tensor.ndim < 2 or tensor.shape[0] != bs:
        return False, 0, 0
    width = math.prod(tensor.shape[1:])
    if width <= 1:
        return True, width, tensor.stride(0)
    if tensor.ndim == 2:
        return tensor.stride(1) == 1, width, tensor.stride(0)
    if tensor.ndim == 3:
        d1, d2 = tensor.shape[1], tensor.shape[2]
        ok = tensor.stride(2) == 1 and (d1 == 1 or tensor.stride(1) == d2)
        return ok, width, tensor.stride(0)
    return False, 0, 0


def _pointer_align(ptr_int: int, elem_bytes: int, max_align: int = 16) -> int:
    align = max_align
    while align > elem_bytes and (ptr_int % align) != 0:
        align //= 2
    return max(align, elem_bytes)


@functools.lru_cache(maxsize=1)
def _load_cute_primitives():
    """Import CuTe DSL + ``cuda.coop.cutlass`` helpers lazily on first use."""
    import cuda.bindings.driver as cuda_driver
    import cuda.coop.cutlass as coop
    import cutlass
    from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32, Uint64, cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import from_dlpack, make_ptr
    from cutlass.cutlass_dsl import dsl_user_op
    from cutlass.memory import SmemAllocator

    try:
        import tvm_ffi  # noqa: F401

        has_tvm_ffi = True
    except Exception:
        has_tvm_ffi = False

    @dsl_user_op
    def f32_to_bits_u32(x: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.bitcast(
                Uint32.mlir_type,
                Float32(x).ir_value(loc=loc, ip=ip),
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def fp32_to_sortable_u32(x: Float32) -> Uint32:
        bits = f32_to_bits_u32(x)
        # Canonicalize -0.0f to +0.0f so signed zeros tie-break by lowest index.
        if bits == Uint32(0x80000000):
            bits = Uint32(0)
        out = Uint32(0)
        # Match torch.topk: NaNs rank above +inf and tie-break by lowest index.
        if (bits & Uint32(0x7FFFFFFF)) > Uint32(0x7F800000):
            out = Uint32(0xFFFFFFFF)
        elif (bits & Uint32(0x80000000)) == Uint32(0):
            out = bits ^ Uint32(0x80000000)
        else:
            out = bits ^ Uint32(0xFFFFFFFF)
        return out

    globals().update(
        {
            "cuda_driver": cuda_driver,
            "coop": coop,
            "cutlass": cutlass,
            "cute": cute,
            "SmemAllocator": SmemAllocator,
            "fp32_to_sortable_u32": fp32_to_sortable_u32,
            "Float32": Float32,
            "Int32": Int32,
            "Int64": Int64,
            "Uint8": Uint8,
            "Uint16": Uint16,
            "Uint32": Uint32,
            "Uint64": Uint64,
        }
    )

    return (
        cuda_driver,
        coop,
        cutlass,
        cute,
        make_ptr,
        from_dlpack,
        has_tvm_ffi,
        SmemAllocator,
        fp32_to_sortable_u32,
        Float32,
        Int32,
        Int64,
        Uint8,
        Uint16,
        Uint32,
        Uint64,
    )


# ---------------------------------------------------------------------------
# 1. Fused per-step parent-child expansion & Top-K (_select_top_k_tokens_later)
# ---------------------------------------------------------------------------


def _build_select_later_launcher(
    topk: int,
    threads: int,
    items_per_thread: int,
    tok_is_i64: bool,
    has_hidden: bool,
    hidden_word_bytes: int,
):
    (
        cuda_driver,
        coop,
        cutlass,
        cute,
        _,
        _,
        _,
        SmemAllocator,
        fp32_to_sortable_u32,
        Float32,
        Int32,
        Int64,
        Uint8,
        Uint16,
        Uint32,
        Uint64,
    ) = _load_cute_primitives()

    topk_sq = topk * topk
    TokDtype = Int64 if tok_is_i64 else Int32
    if hidden_word_bytes == 8:
        HiddenWord = Uint64
    elif hidden_word_bytes == 4:
        HiddenWord = Uint32
    elif hidden_word_bytes == 2:
        HiddenWord = Uint16
    else:
        HiddenWord = Uint8

    @cute.kernel
    def _select_later_kernel(
        scores_ptr: cute.Pointer,
        topk_p_ptr: cute.Pointer,
        topk_idx_ptr: cute.Pointer,
        hidden_in_ptr: cute.Pointer,
        expand_out_ptr: cute.Pointer,
        cs_p_out_ptr: cute.Pointer,
        input_ids_out_t: cute.Tensor,
        parents_out_ptr: cute.Pointer,
        hidden_out_ptr: cute.Pointer,
        scores_s0: Int64,
        topk_p_s0: Int64,
        topk_idx_s0: Int64,
        hidden_in_s0_words: Int64,
        row_words: Int32,
        parent_offset: Int64,
    ):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        block = coop.this_block()
        smem = SmemAllocator()

        s_parent_scores = smem.allocate_tensor(Float32, cute.make_layout(topk), 16)
        s_expand_scores = smem.allocate_tensor(Float32, cute.make_layout(topk_sq), 16)
        s_sel_branch = smem.allocate_tensor(Int32, cute.make_layout(topk), 16)

        scores_t = cute.make_tensor(scores_ptr, cute.make_layout(_MAX_TENSOR_EXTENT))
        topk_p_t = cute.make_tensor(topk_p_ptr, cute.make_layout(_MAX_TENSOR_EXTENT))
        topk_idx_t = cute.make_tensor(
            topk_idx_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
        )
        expand_out_t = cute.make_tensor(
            expand_out_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
        )
        cs_p_out_t = cute.make_tensor(
            cs_p_out_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
        )
        parents_out_t = cute.make_tensor(
            parents_out_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
        )

        if tid < topk:
            s_parent_scores[tid] = scores_t[Int64(bid) * scores_s0 + Int64(tid)]
        cute.arch.sync_threads()

        key64 = coop.ThreadData(items_per_thread, dtype=Uint64)
        for item in cutlass.range_constexpr(items_per_thread):
            flat_idx = tid * items_per_thread + item
            k_val = Uint64(0)
            if flat_idx < topk_sq:
                flat_u = Uint32(flat_idx)
                p_branch = Int32(flat_u // Uint32(topk))
                c_col = Int32(flat_u % Uint32(topk))
                tp = topk_p_t[Int64(bid * topk + p_branch) * topk_p_s0 + Int64(c_col)]
                prod = s_parent_scores[p_branch] * tp
                s_expand_scores[flat_idx] = prod
                expand_out_t[Int64(bid * topk_sq + flat_idx)] = prod
                u = fp32_to_sortable_u32(prod)
                k_val = (Uint64(u) << Uint64(32)) | Uint64(Uint32(0xFFFFFFFF) - flat_u)
            key64[item] = k_val

        scratch = coop.TempStorage()
        selected64 = coop.topk_max_keys(
            block,
            key64,
            k=topk,
            valid_items=topk_sq,
            temp_storage=scratch,
        )
        sorted64 = coop.merge_sort_keys(
            block,
            selected64,
            descending=True,
            valid_items=topk,
            oob_default=Uint64(0),
            temp_storage=scratch,
        )
        cute.arch.sync_threads()

        for item in cutlass.range_constexpr(items_per_thread):
            rank_pos = tid * items_per_thread + item
            if rank_pos < topk:
                cs_u = Uint32(0xFFFFFFFF) - Uint32(sorted64[item] & Uint64(0xFFFFFFFF))
                cs_idx = Int32(cs_u)
                cs_p_out_t[Int64(bid * topk + rank_pos)] = s_expand_scores[cs_idx]
                p_sel = Int32(cs_u // Uint32(topk))
                c_sel = Int32(cs_u % Uint32(topk))
                tok_val = topk_idx_t[
                    Int64(bid * topk + p_sel) * topk_idx_s0 + Int64(c_sel)
                ]
                input_ids_out_t[Int64(bid * topk + rank_pos)] = TokDtype(tok_val)
                parents_out_t[Int64(bid * topk + rank_pos)] = (
                    Int64(cs_idx) + parent_offset
                )
                if cutlass.const_expr(has_hidden):
                    s_sel_branch[rank_pos] = p_sel

        if cutlass.const_expr(has_hidden):
            cute.arch.sync_threads()
            hidden_in_t = cute.make_tensor(
                hidden_in_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
            )
            hidden_out_t = cute.make_tensor(
                hidden_out_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
            )
            row_words_u = Uint32(row_words)
            total_words_u = Uint32(topk) * row_words_u
            w_idx = Uint32(tid)
            while w_idx < total_words_u:
                r = Int32(w_idx // row_words_u)
                col = Int32(w_idx % row_words_u)
                src_b = s_sel_branch[r]
                dst_off = Int64(bid * topk + r) * Int64(row_words) + Int64(col)
                src_off = Int64(bid * topk + src_b) * hidden_in_s0_words + Int64(col)
                hidden_out_t[dst_off] = HiddenWord(hidden_in_t[src_off])
                w_idx = w_idx + Uint32(threads)

    @cute.jit
    def _launch(
        scores_ptr: cute.Pointer,
        topk_p_ptr: cute.Pointer,
        topk_idx_ptr: cute.Pointer,
        hidden_in_ptr: cute.Pointer,
        expand_out_ptr: cute.Pointer,
        cs_p_out_ptr: cute.Pointer,
        input_ids_out_t: cute.Tensor,
        parents_out_ptr: cute.Pointer,
        hidden_out_ptr: cute.Pointer,
        scores_s0: Int64,
        topk_p_s0: Int64,
        topk_idx_s0: Int64,
        hidden_in_s0_words: Int64,
        row_words: Int32,
        parent_offset: Int64,
        bs: Int32,
        stream: cuda_driver.CUstream,
    ):
        _select_later_kernel(
            scores_ptr,
            topk_p_ptr,
            topk_idx_ptr,
            hidden_in_ptr,
            expand_out_ptr,
            cs_p_out_ptr,
            input_ids_out_t,
            parents_out_ptr,
            hidden_out_ptr,
            scores_s0,
            topk_p_s0,
            topk_idx_s0,
            hidden_in_s0_words,
            row_words,
            parent_offset,
        ).launch(grid=bs, block=threads, stream=stream)

    return _launch, TokDtype, HiddenWord


def try_coop_select_top_k_tokens_later(
    step_idx: int,
    topk_p: torch.Tensor,
    topk_index: torch.Tensor,
    hidden_states: Optional[torch.Tensor],
    scores: torch.Tensor,
    topk: int,
) -> Optional[
    Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]
]:
    """Fused ``cuda.coop.cutlass`` replacement for ``_select_top_k_tokens_later``.

    Returns ``None`` when capability gating or input layout predicates decline so
    the caller seamlessly executes the stock PyTorch path.
    """
    if not is_coop_eagle_tree_available():
        return None
    if not (1 <= topk <= _MAX_STEP_TOPK):
        return None
    if (
        not scores.is_cuda
        or not topk_p.is_cuda
        or not topk_index.is_cuda
        or topk_p.device != scores.device
        or topk_index.device != scores.device
        or scores.dtype != torch.float32
        or topk_p.dtype != torch.float32
        or topk_index.dtype not in (torch.int64, torch.int32)
    ):
        return None
    if scores.ndim != 2 or scores.shape[1] != topk:
        return None
    bs = scores.shape[0]
    if topk_p.shape != (bs * topk, topk) or topk_index.shape != (bs * topk, topk):
        return None
    if topk > 1 and (
        scores.stride(1) != 1 or topk_p.stride(1) != 1 or topk_index.stride(1) != 1
    ):
        return None
    if hidden_states is not None and (
        not hidden_states.is_cuda or hidden_states.device != scores.device
    ):
        return None

    has_hidden = hidden_states is not None and hidden_states.shape[0] > 0
    hidden_word_bytes = 1
    row_words = 0
    hidden_s0_words = 0
    if has_hidden:
        assert hidden_states is not None
        if (
            not hidden_states.is_cuda
            or hidden_states.ndim != 2
            or hidden_states.shape[0] != bs * topk
            or (hidden_states.shape[1] > 1 and hidden_states.stride(1) != 1)
        ):
            return None
        elem_bytes = hidden_states.element_size()
        row_bytes = hidden_states.shape[1] * elem_bytes
        stride0_bytes = hidden_states.stride(0) * elem_bytes
        ptr_int = hidden_states.data_ptr()
        for candidate_wb in (8, 4, 2, 1):
            if (
                row_bytes % candidate_wb == 0
                and stride0_bytes % candidate_wb == 0
                and ptr_int % candidate_wb == 0
            ):
                hidden_word_bytes = candidate_wb
                break
        row_words = row_bytes // hidden_word_bytes
        hidden_s0_words = stride0_bytes // hidden_word_bytes

    topk_sq = topk * topk
    device = scores.device
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    if dev_idx != torch.cuda.current_device():
        return None
    if bs == 0:
        expand_scores = torch.empty((0, topk, topk), dtype=torch.float32, device=device)
        topk_cs_p = torch.empty((0, topk), dtype=torch.float32, device=device)
        input_ids = torch.empty((0,), dtype=topk_index.dtype, device=device)
        parents = torch.empty((0, topk), dtype=torch.int64, device=device)
        out_hidden = (
            torch.empty_like(hidden_states) if hidden_states is not None else None
        )
        return (
            input_ids,
            out_hidden,
            topk_cs_p,
            (expand_scores, topk_index.view(0, topk_sq), parents),
        )

    if not topk_index.is_contiguous():
        topk_index = topk_index.contiguous()

    if has_hidden:
        threads = 256
    elif topk_sq <= 64:
        threads = 64
    elif topk_sq <= 128:
        threads = 128
    else:
        threads = 256
    items_per_thread = (topk_sq + threads - 1) // threads
    tok_is_i64 = topk_index.dtype == torch.int64

    (
        cuda_driver,
        _,
        cutlass,
        cute,
        make_ptr,
        from_dlpack,
        has_tvm_ffi,
        _,
        _,
        Float32,
        Int32,
        Int64,
        _,
        _,
        _,
        _,
    ) = _load_cute_primitives()

    expand_scores = torch.empty((bs, topk, topk), dtype=torch.float32, device=device)
    topk_cs_p = torch.empty((bs, topk), dtype=torch.float32, device=device)
    input_ids = torch.empty((bs * topk,), dtype=topk_index.dtype, device=device)
    parents = torch.empty((bs, topk), dtype=torch.int64, device=device)
    out_hidden: Optional[torch.Tensor]
    if has_hidden:
        assert hidden_states is not None
        out_hidden = torch.empty_like(
            hidden_states, memory_format=torch.contiguous_format
        )
    else:
        out_hidden = hidden_states

    scores_ptr_int = scores.data_ptr()
    tp_ptr_int = topk_p.data_ptr()
    ti_ptr_int = topk_index.data_ptr()
    scores_align = _pointer_align(scores_ptr_int, 4, 4)
    tp_align = _pointer_align(tp_ptr_int, 4, 4)
    ti_elem = 8 if tok_is_i64 else 4
    ti_align = _pointer_align(ti_ptr_int, ti_elem, ti_elem)
    parent_offset_val = topk_sq * (step_idx - 1) + topk

    cache_key = (
        dev_idx,
        topk,
        threads,
        items_per_thread,
        tok_is_i64,
        has_hidden,
        hidden_word_bytes,
        scores_align,
        tp_align,
        ti_align,
        has_tvm_ffi,
    )

    hin_addr = (
        hidden_states.data_ptr()
        if has_hidden and hidden_states is not None
        else scores_ptr_int
    )
    hout_addr = (
        out_hidden.data_ptr()
        if has_hidden and out_hidden is not None
        else scores_ptr_int
    )

    compiled_entry = _compiled_select_later_cache.get(cache_key)
    if compiled_entry is None:
        try:
            launch_fn, TokDtype, HiddenWord = _build_select_later_launcher(
                topk=topk,
                threads=threads,
                items_per_thread=items_per_thread,
                tok_is_i64=tok_is_i64,
                has_hidden=has_hidden,
                hidden_word_bytes=hidden_word_bytes,
            )
            p_scores = make_ptr(
                Float32,
                scores_ptr_int,
                cutlass.AddressSpace.gmem,
                assumed_align=scores_align,
            )
            p_tp = make_ptr(
                Float32, tp_ptr_int, cutlass.AddressSpace.gmem, assumed_align=tp_align
            )
            p_ti = make_ptr(
                TokDtype, ti_ptr_int, cutlass.AddressSpace.gmem, assumed_align=ti_align
            )
            p_hin_dummy = make_ptr(
                HiddenWord,
                hin_addr,
                cutlass.AddressSpace.gmem,
                assumed_align=hidden_word_bytes,
            )
            p_expand = make_ptr(
                Float32,
                expand_scores.data_ptr(),
                cutlass.AddressSpace.gmem,
                assumed_align=16,
            )
            p_csp = make_ptr(
                Float32,
                topk_cs_p.data_ptr(),
                cutlass.AddressSpace.gmem,
                assumed_align=16,
            )
            p_parents = make_ptr(
                Int64, parents.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=16
            )
            p_hout_dummy = make_ptr(
                HiddenWord,
                hout_addr,
                cutlass.AddressSpace.gmem,
                assumed_align=hidden_word_bytes,
            )
            in_ids_fake = cute.runtime.make_fake_compact_tensor(
                TokDtype, (cute.sym_int64(),), assumed_align=ti_elem
            )
            arch_flag = _resolve_cute_gpu_arch_flag() or ""
            if has_tvm_ffi:
                stream_arg = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
                compile_opts = f"--opt-level 2 --enable-tvm-ffi{arch_flag}"
            else:
                stream_arg = cuda_driver.CUstream(
                    torch.cuda.current_stream(device).cuda_stream
                )
                compile_opts = f"--opt-level 2{arch_flag}"
            compiled_fn = cute.compile(
                launch_fn,
                p_scores,
                p_tp,
                p_ti,
                p_hin_dummy,
                p_expand,
                p_csp,
                in_ids_fake,
                p_parents,
                p_hout_dummy,
                Int64(scores.stride(0)),
                Int64(topk_p.stride(0)),
                Int64(topk_index.stride(0)),
                Int64(hidden_s0_words),
                Int32(row_words),
                Int64(parent_offset_val),
                Int32(bs),
                stream_arg,
                options=compile_opts,
            )
            compiled_entry = (compiled_fn, TokDtype, HiddenWord)
            _compiled_select_later_cache[cache_key] = compiled_entry
            _log_eagle_dispatch_once("coop_select_top_k_tokens_later")
        except Exception as exc:
            _disable_coop_on_compile_error("coop_select_top_k_tokens_later", exc)
            return None

    compiled_fn, TokDtype, HiddenWord = compiled_entry
    if has_tvm_ffi:
        compiled_fn(
            scores_ptr_int,
            tp_ptr_int,
            ti_ptr_int,
            hin_addr,
            expand_scores.data_ptr(),
            topk_cs_p.data_ptr(),
            input_ids,
            parents.data_ptr(),
            hout_addr,
            scores.stride(0),
            topk_p.stride(0),
            topk_index.stride(0),
            hidden_s0_words,
            row_words,
            parent_offset_val,
            bs,
        )
    else:
        stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
        compiled_fn(
            make_ptr(
                Float32,
                scores_ptr_int,
                cutlass.AddressSpace.gmem,
                assumed_align=scores_align,
            ),
            make_ptr(
                Float32, tp_ptr_int, cutlass.AddressSpace.gmem, assumed_align=tp_align
            ),
            make_ptr(
                TokDtype, ti_ptr_int, cutlass.AddressSpace.gmem, assumed_align=ti_align
            ),
            make_ptr(
                HiddenWord,
                hin_addr,
                cutlass.AddressSpace.gmem,
                assumed_align=hidden_word_bytes,
            ),
            make_ptr(
                Float32,
                expand_scores.data_ptr(),
                cutlass.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                Float32,
                topk_cs_p.data_ptr(),
                cutlass.AddressSpace.gmem,
                assumed_align=16,
            ),
            from_dlpack(input_ids, assumed_align=ti_elem),
            make_ptr(
                Int64, parents.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                HiddenWord,
                hout_addr,
                cutlass.AddressSpace.gmem,
                assumed_align=hidden_word_bytes,
            ),
            Int64(scores.stride(0)),
            Int64(topk_p.stride(0)),
            Int64(topk_index.stride(0)),
            Int64(hidden_s0_words),
            Int32(row_words),
            Int64(parent_offset_val),
            Int32(bs),
            stream,
        )
    return (
        input_ids,
        out_hidden,
        topk_cs_p,
        (expand_scores, topk_index.view(bs, topk_sq), parents),
    )


# ---------------------------------------------------------------------------
# 2. Fused multi-step Top-K + index sort + gather (organize_draft_results)
# ---------------------------------------------------------------------------


def _build_organize_launcher(
    step_widths: Tuple[int, ...],
    parent_widths: Tuple[int, ...],
    k_sel: int,
    threads: int,
    items_per_thread: int,
    tok_is_i64: bool,
):
    (
        cuda_driver,
        coop,
        cutlass,
        cute,
        _,
        _,
        _,
        SmemAllocator,
        fp32_to_sortable_u32,
        _,
        Int32,
        Int64,
        _,
        _,
        Uint32,
        Uint64,
    ) = _load_cute_primitives()

    num_steps = len(step_widths)
    num_parent_steps = len(parent_widths)
    n_cand = sum(step_widths)
    p_total = sum(parent_widths)

    cum_step = []
    acc = 0
    for w in step_widths:
        cum_step.append(acc)
        acc += w
    cum_step_tuple = tuple(cum_step)

    cum_par = []
    p_acc = 0
    for pw in parent_widths:
        cum_par.append(p_acc)
        p_acc += pw
    cum_par_tuple = tuple(cum_par)

    TokDtype = Int64 if tok_is_i64 else Int32

    @cute.kernel
    def _organize_kernel(
        score_ptrs: tuple,
        token_ptrs: tuple,
        parent_ptrs: tuple,
        score_strides: tuple,
        token_strides: tuple,
        parent_strides: tuple,
        parent_out_ptr: cute.Pointer,
        top_idx_out_t: cute.Tensor,
        draft_tok_out_ptr: cute.Pointer,
    ):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        block = coop.this_block()
        smem = SmemAllocator()

        s_tokens = smem.allocate_tensor(TokDtype, cute.make_layout(n_cand), 16)

        key64 = coop.ThreadData(items_per_thread, dtype=Uint64)
        for item in cutlass.range_constexpr(items_per_thread):
            flat_idx = tid * items_per_thread + item
            k_val = Uint64(0)
            for s in cutlass.range_constexpr(num_steps):
                lo = cum_step_tuple[s]
                hi = lo + step_widths[s]
                if flat_idx >= lo:
                    if flat_idx < hi:
                        col = flat_idx - lo
                        sc_t = cute.make_tensor(
                            score_ptrs[s], cute.make_layout(_MAX_TENSOR_EXTENT)
                        )
                        tk_t = cute.make_tensor(
                            token_ptrs[s], cute.make_layout(_MAX_TENSOR_EXTENT)
                        )
                        sc_val = sc_t[Int64(bid) * score_strides[s] + Int64(col)]
                        tk_val = tk_t[Int64(bid) * token_strides[s] + Int64(col)]
                        s_tokens[flat_idx] = TokDtype(tk_val)
                        u = fp32_to_sortable_u32(sc_val)
                        k_val = (Uint64(u) << Uint64(32)) | Uint64(
                            Uint32(0xFFFFFFFF) - Uint32(flat_idx)
                        )
            key64[item] = k_val

        if cutlass.const_expr(num_parent_steps > 0):
            par_out_t = cute.make_tensor(
                parent_out_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
            )
            for ps in cutlass.range_constexpr(num_parent_steps):
                pw = parent_widths[ps]
                p_lo = cum_par_tuple[ps]
                par_in_t = cute.make_tensor(
                    parent_ptrs[ps], cute.make_layout(_MAX_TENSOR_EXTENT)
                )
                c_idx = Int32(tid)
                while c_idx < Int32(pw):
                    par_out_t[Int64(bid * p_total + p_lo) + Int64(c_idx)] = Int64(
                        par_in_t[Int64(bid) * parent_strides[ps] + Int64(c_idx)]
                    )
                    c_idx = c_idx + Int32(threads)

        scratch = coop.TempStorage()
        selected64 = coop.topk_max_keys(
            block,
            key64,
            k=k_sel,
            valid_items=n_cand,
            temp_storage=scratch,
        )
        sel_idx = coop.ThreadData(items_per_thread, dtype=Int32)
        for item in cutlass.range_constexpr(items_per_thread):
            sel_idx[item] = Int32(
                Uint32(0xFFFFFFFF) - Uint32(selected64[item] & Uint64(0xFFFFFFFF))
            )
        sorted_idx = coop.merge_sort_keys(
            block,
            sel_idx,
            descending=False,
            valid_items=k_sel,
            oob_default=0x7FFFFFFF,
            temp_storage=scratch,
        )
        cute.arch.sync_threads()

        draft_tok_out_t = cute.make_tensor(
            draft_tok_out_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
        )
        for item in cutlass.range_constexpr(items_per_thread):
            out_pos = tid * items_per_thread + item
            if out_pos < k_sel:
                chosen = sorted_idx[item]
                top_idx_out_t[Int64(bid * k_sel + out_pos)] = Int64(chosen)
                draft_tok_out_t[Int64(bid * k_sel + out_pos)] = s_tokens[chosen]

    @cute.jit
    def _launch(
        score_ptrs: tuple,
        token_ptrs: tuple,
        parent_ptrs: tuple,
        score_strides: tuple,
        token_strides: tuple,
        parent_strides: tuple,
        parent_out_ptr: cute.Pointer,
        top_idx_out_t: cute.Tensor,
        draft_tok_out_ptr: cute.Pointer,
        bs: Int32,
        stream: cuda_driver.CUstream,
    ):
        _organize_kernel(
            score_ptrs,
            token_ptrs,
            parent_ptrs,
            score_strides,
            token_strides,
            parent_strides,
            parent_out_ptr,
            top_idx_out_t,
            draft_tok_out_ptr,
        ).launch(grid=bs, block=threads, stream=stream)

    return _launch


def try_coop_organize_draft_results(
    score_list: List[torch.Tensor],
    token_list: List[torch.Tensor],
    parents_list: List[torch.Tensor],
    num_draft_token: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused ``cuda.coop.cutlass`` replacement for ``organize_draft_results``.

    Eliminates ``torch.cat(score_list)``, ``torch.cat(token_list)``,
    ``torch.topk``, ``torch.sort``, ``torch.gather``, and ``torch.cat(parents_list)``
    in favor of one LTO-inlined CUB Top-K + MergeSort kernel.
    """
    if not is_coop_eagle_tree_available():
        return None
    num_steps = len(score_list)
    if (
        num_steps == 0
        or num_steps > 16
        or len(token_list) != num_steps
        or len(parents_list) != num_steps
    ):
        return None

    first_score = score_list[0]
    if not first_score.is_cuda or first_score.dtype != torch.float32:
        return None
    bs = first_score.shape[0]
    tok_dtype = token_list[0].dtype
    if tok_dtype not in (torch.int64, torch.int32):
        return None

    step_widths: List[int] = []
    sc_strides: List[int] = []
    tk_strides: List[int] = []
    for sc, tk in zip(score_list, token_list):
        if (
            not sc.is_cuda
            or not tk.is_cuda
            or sc.device != first_score.device
            or tk.device != first_score.device
            or sc.dtype != torch.float32
            or tk.dtype != tok_dtype
        ):
            return None
        ok_s, w_s, s0_s = _is_batch_row_contiguous(sc, bs)
        ok_t, w_t, s0_t = _is_batch_row_contiguous(tk, bs)
        if not ok_s or not ok_t or w_s != w_t or w_s <= 0:
            return None
        step_widths.append(w_s)
        sc_strides.append(s0_s)
        tk_strides.append(s0_t)

    parent_widths: List[int] = []
    par_strides: List[int] = []
    for par in parents_list[:-1]:
        if (
            not par.is_cuda
            or par.device != first_score.device
            or par.dtype != torch.int64
            or par.ndim != 2
        ):
            return None
        ok_p, w_p, s0_p = _is_batch_row_contiguous(par, bs)
        if not ok_p or w_p <= 0:
            return None
        parent_widths.append(w_p)
        par_strides.append(s0_p)

    n_cand = sum(step_widths)
    k_sel = num_draft_token - 1
    if not (1 <= k_sel <= n_cand <= _MAX_ORGANIZE_CANDIDATES):
        return None

    device = first_score.device
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    if dev_idx != torch.cuda.current_device():
        return None
    p_total = sum(parent_widths)
    parent_out = torch.empty((bs, p_total), dtype=torch.int64, device=device)
    top_scores_index = torch.empty((bs, k_sel), dtype=torch.int64, device=device)
    draft_tokens = torch.empty((bs, k_sel), dtype=tok_dtype, device=device)
    if bs == 0:
        return parent_out, top_scores_index, draft_tokens

    if n_cand <= 64:
        threads = 64
    elif n_cand <= 256:
        threads = 128
    else:
        threads = 256
    items_per_thread = (n_cand + threads - 1) // threads
    tok_is_i64 = tok_dtype == torch.int64
    tok_elem = 8 if tok_is_i64 else 4

    (
        cuda_driver,
        _,
        cutlass,
        cute,
        make_ptr,
        from_dlpack,
        has_tvm_ffi,
        _,
        _,
        Float32,
        Int32,
        Int64,
        _,
        _,
        _,
        _,
    ) = _load_cute_primitives()
    TokDtype = Int64 if tok_is_i64 else Int32

    step_widths_t = tuple(step_widths)
    parent_widths_t = tuple(parent_widths)
    cache_key = (
        dev_idx,
        step_widths_t,
        parent_widths_t,
        k_sel,
        threads,
        items_per_thread,
        tok_is_i64,
        has_tvm_ffi,
    )

    par_out_addr = parent_out.data_ptr() if p_total > 0 else top_scores_index.data_ptr()
    top_idx_flat = top_scores_index.view(-1)

    compiled_fn = _compiled_organize_cache.get(cache_key)
    if compiled_fn is None:
        try:
            launch_fn = _build_organize_launcher(
                step_widths=step_widths_t,
                parent_widths=parent_widths_t,
                k_sel=k_sel,
                threads=threads,
                items_per_thread=items_per_thread,
                tok_is_i64=tok_is_i64,
            )
            score_ptrs = tuple(
                make_ptr(
                    Float32, sc.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=4
                )
                for sc in score_list
            )
            token_ptrs = tuple(
                make_ptr(
                    TokDtype,
                    tk.data_ptr(),
                    cutlass.AddressSpace.gmem,
                    assumed_align=tok_elem,
                )
                for tk in token_list
            )
            p_parent_out = make_ptr(
                Int64, par_out_addr, cutlass.AddressSpace.gmem, assumed_align=8
            )
            if len(parents_list) > 1:
                parent_ptrs = tuple(
                    make_ptr(
                        Int64,
                        par.data_ptr(),
                        cutlass.AddressSpace.gmem,
                        assumed_align=8,
                    )
                    for par in parents_list[:-1]
                )
                parent_strides_i64 = tuple(Int64(s) for s in par_strides)
            else:
                parent_ptrs = (p_parent_out,)
                parent_strides_i64 = (Int64(0),)
            score_strides_i64 = tuple(Int64(s) for s in sc_strides)
            token_strides_i64 = tuple(Int64(s) for s in tk_strides)
            top_idx_fake = cute.runtime.make_fake_compact_tensor(
                Int64, (cute.sym_int64(),), assumed_align=8
            )
            p_draft_out = make_ptr(
                TokDtype,
                draft_tokens.data_ptr(),
                cutlass.AddressSpace.gmem,
                assumed_align=tok_elem,
            )
            arch_flag = _resolve_cute_gpu_arch_flag() or ""
            if has_tvm_ffi:
                stream_arg = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
                compile_opts = f"--opt-level 2 --enable-tvm-ffi{arch_flag}"
            else:
                stream_arg = cuda_driver.CUstream(
                    torch.cuda.current_stream(device).cuda_stream
                )
                compile_opts = f"--opt-level 2{arch_flag}"
            compiled_fn = cute.compile(
                launch_fn,
                score_ptrs,
                token_ptrs,
                parent_ptrs,
                score_strides_i64,
                token_strides_i64,
                parent_strides_i64,
                p_parent_out,
                top_idx_fake,
                p_draft_out,
                Int32(bs),
                stream_arg,
                options=compile_opts,
            )
            _compiled_organize_cache[cache_key] = compiled_fn
            _log_eagle_dispatch_once("coop_organize_draft_results")
        except Exception as exc:
            _disable_coop_on_compile_error("coop_organize_draft_results", exc)
            return None

    if has_tvm_ffi:
        score_addrs = tuple(sc.data_ptr() for sc in score_list)
        token_addrs = tuple(tk.data_ptr() for tk in token_list)
        if len(parents_list) > 1:
            parent_addrs = tuple(par.data_ptr() for par in parents_list[:-1])
            par_strides_t = tuple(par_strides)
        else:
            parent_addrs = (par_out_addr,)
            par_strides_t = (0,)
        compiled_fn(
            score_addrs,
            token_addrs,
            parent_addrs,
            tuple(sc_strides),
            tuple(tk_strides),
            par_strides_t,
            par_out_addr,
            top_idx_flat,
            draft_tokens.data_ptr(),
            bs,
        )
    else:
        score_ptrs = tuple(
            make_ptr(Float32, sc.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=4)
            for sc in score_list
        )
        token_ptrs = tuple(
            make_ptr(
                TokDtype,
                tk.data_ptr(),
                cutlass.AddressSpace.gmem,
                assumed_align=tok_elem,
            )
            for tk in token_list
        )
        p_parent_out = make_ptr(
            Int64, par_out_addr, cutlass.AddressSpace.gmem, assumed_align=8
        )
        if len(parents_list) > 1:
            parent_ptrs = tuple(
                make_ptr(
                    Int64, par.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=8
                )
                for par in parents_list[:-1]
            )
            parent_strides_i64 = tuple(Int64(s) for s in par_strides)
        else:
            parent_ptrs = (p_parent_out,)
            parent_strides_i64 = (Int64(0),)
        stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
        compiled_fn(
            score_ptrs,
            token_ptrs,
            parent_ptrs,
            tuple(Int64(s) for s in sc_strides),
            tuple(Int64(s) for s in tk_strides),
            parent_strides_i64,
            p_parent_out,
            from_dlpack(top_idx_flat, assumed_align=8),
            make_ptr(
                TokDtype,
                draft_tokens.data_ptr(),
                cutlass.AddressSpace.gmem,
                assumed_align=tok_elem,
            ),
            Int32(bs),
            stream,
        )
    return parent_out, top_scores_index, draft_tokens


# ---------------------------------------------------------------------------
# 3. Fused EAGLE token-tree & mask builder (build_tree_kernel_efficient)
# ---------------------------------------------------------------------------


def _build_tree_launcher(
    topk: int,
    spec_steps: int,
    num_verify_tokens: int,
    parent_width: int,
    tree_mask_mode: int,
    fill_prefix_mask: bool,
    packed_bytes_per_item: int,
    threads: int,
    bonus_is_i64: bool,
    draft_is_i64: bool,
    out_tok_is_i64: bool,
    seq_is_i64: bool,
):
    (
        cuda_driver,
        coop,
        cutlass,
        cute,
        _,
        _,
        _,
        SmemAllocator,
        _,
        _,
        Int32,
        Int64,
        Uint8,
        Uint16,
        Uint32,
        Uint64,
    ) = _load_cute_primitives()

    v_tokens = num_verify_tokens
    d_tokens = v_tokens - 1
    smem_d = max(d_tokens, 1)
    smem_p = max(parent_width, 1)

    BonusDtype = Int64 if bonus_is_i64 else Int32
    DraftInDtype = Int64 if draft_is_i64 else Int32
    OutTokDtype = Int64 if out_tok_is_i64 else Int32
    SeqDtype = Int64 if seq_is_i64 else Int32
    if packed_bytes_per_item == 4:
        PackedMaskDtype = Uint32
    elif packed_bytes_per_item == 2:
        PackedMaskDtype = Uint16
    else:
        PackedMaskDtype = Uint8

    @cute.kernel
    def _build_tree_kernel(
        bonus_ptr: cute.Pointer,
        plist_ptr: cute.Pointer,
        sel_ptr: cute.Pointer,
        draft_in_ptr: cute.Pointer,
        seq_lens_ptr: cute.Pointer,
        tree_mask_ptr: cute.Pointer,
        positions_t: cute.Tensor,
        ret_idx_ptr: cute.Pointer,
        ret_next_tok_ptr: cute.Pointer,
        ret_next_sib_ptr: cute.Pointer,
        draft_out_ptr: cute.Pointer,
        bonus_s0: Int64,
        plist_s0: Int64,
        plist_s1: Int64,
        sel_s0: Int64,
        sel_s1: Int64,
        draft_s0: Int64,
        draft_s1: Int64,
        seq_s0: Int64,
    ):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        block = coop.this_block()
        smem = SmemAllocator()

        s_sel = smem.allocate_tensor(Int64, cute.make_layout(smem_d), 16)
        s_plist = smem.allocate_tensor(Int64, cute.make_layout(smem_p), 16)
        s_seq_prefix = smem.allocate_tensor(Int64, cute.make_layout(2), 16)
        s_parent_node = smem.allocate_tensor(Int32, cute.make_layout(v_tokens), 16)
        s_sorted_edges = smem.allocate_tensor(Int32, cute.make_layout(v_tokens), 16)
        s_next_tok = smem.allocate_tensor(Int32, cute.make_layout(v_tokens), 16)
        s_next_sib = smem.allocate_tensor(Int32, cute.make_layout(v_tokens), 16)

        bonus_t = cute.make_tensor(bonus_ptr, cute.make_layout(_MAX_TENSOR_EXTENT))
        draft_in_t = cute.make_tensor(
            draft_in_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
        )
        draft_out_t = cute.make_tensor(
            draft_out_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
        )
        seq_lens_t = cute.make_tensor(
            seq_lens_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
        )
        ret_idx_t = cute.make_tensor(ret_idx_ptr, cute.make_layout(_MAX_TENSOR_EXTENT))
        ret_next_tok_t = cute.make_tensor(
            ret_next_tok_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
        )
        ret_next_sib_t = cute.make_tensor(
            ret_next_sib_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
        )

        # 1. Fused [bonus_tokens, draft_tokens] assembly + shared-memory staging
        if tid == 0:
            b_tok = BonusDtype(bonus_t[Int64(bid) * bonus_s0])
            draft_out_t[Int64(bid * v_tokens)] = OutTokDtype(b_tok)
            s_seq_prefix[1] = Int64(SeqDtype(seq_lens_t[Int64(bid) * seq_s0]))
        if cutlass.const_expr(d_tokens > 0):
            sel_t = cute.make_tensor(sel_ptr, cute.make_layout(_MAX_TENSOR_EXTENT))
            if tid < d_tokens:
                s_sel[tid] = Int64(sel_t[Int64(bid) * sel_s0 + Int64(tid) * sel_s1])
                d_tok = DraftInDtype(
                    draft_in_t[Int64(bid) * draft_s0 + Int64(tid) * draft_s1]
                )
                draft_out_t[Int64(bid * v_tokens + tid + 1)] = OutTokDtype(d_tok)

        if cutlass.const_expr(parent_width > 0):
            plist_t = cute.make_tensor(plist_ptr, cute.make_layout(_MAX_TENSOR_EXTENT))
            pk = Int32(tid)
            while pk < Int32(parent_width):
                s_plist[pk] = Int64(
                    plist_t[Int64(bid) * plist_s0 + Int64(pk) * plist_s1]
                )
                pk = pk + Int32(threads)

        if tid < v_tokens:
            s_next_tok[tid] = Int32(-1)
            s_next_sib[tid] = Int32(-1)

        scratch = coop.TempStorage()

        # 2. Cooperative block sum of verified_seq_len[0..bid-1] for FULL_MASK
        if cutlass.const_expr(tree_mask_mode == 0):
            partial_seq = Int64(0)
            j = Int32(tid)
            while j < Int32(bid):
                partial_seq = partial_seq + Int64(
                    SeqDtype(seq_lens_t[Int64(j) * seq_s0])
                )
                j = j + Int32(threads)
            total_prev = coop.sum(block, partial_seq, temp_storage=scratch)
            if tid == 0:
                s_seq_prefix[0] = total_prev

        cute.arch.sync_threads()
        my_seq_len = s_seq_prefix[1]

        # 3. Parallel parent-node resolution in shared memory
        edge_key = coop.ThreadData(1, dtype=Int32)
        ek = Int32(0x7FFFFFFF)
        if tid < v_tokens:
            p_node = Int32(-1)
            if tid > 0:
                if cutlass.const_expr(d_tokens > 0):
                    p_tb_idx = Int64(Uint64(s_sel[tid - 1]) // Uint64(topk))
                    p_node = Int32(0)
                    if p_tb_idx > Int64(0):
                        p_node = Int32(-1)
                        if cutlass.const_expr(parent_width > 0):
                            target_tok_idx = s_plist[Int32(p_tb_idx)]
                            scan_i = Int32(0)
                            while scan_i < Int32(d_tokens):
                                if p_node < Int32(0):
                                    if s_sel[scan_i] == target_tok_idx:
                                        p_node = scan_i + Int32(1)
                                scan_i = scan_i + Int32(1)
                if p_node >= Int32(0):
                    ek = (p_node << Int32(16)) | Int32(tid)
            s_parent_node[tid] = p_node
        edge_key[0] = ek

        # 4. Sort (parent_node, child_node) pairs via LTO-inlined CUB MergeSort
        #    so first-child and next-sibling links resolve in O(1) neighbor checks.
        sorted_edge_td = coop.merge_sort_keys(
            block,
            edge_key,
            valid_items=v_tokens,
            oob_default=0x7FFFFFFF,
            temp_storage=scratch,
        )
        if tid < v_tokens:
            s_sorted_edges[tid] = sorted_edge_td[0]
        cute.arch.sync_threads()

        if tid < v_tokens:
            e_cur = s_sorted_edges[tid]
            if e_cur != Int32(0x7FFFFFFF):
                p_cur = e_cur >> Int32(16)
                c_cur = e_cur & Int32(0xFFFF)
                is_first = Int32(1)
                if tid > 0:
                    e_prev = s_sorted_edges[tid - 1]
                    if (e_prev >> Int32(16)) == p_cur:
                        is_first = Int32(0)
                if is_first == Int32(1):
                    s_next_tok[p_cur] = c_cur
                if tid + 1 < v_tokens:
                    e_next = s_sorted_edges[tid + 1]
                    if e_next != Int32(0x7FFFFFFF):
                        if (e_next >> Int32(16)) == p_cur:
                            s_next_sib[c_cur] = e_next & Int32(0xFFFF)

        # 5. Clear / fill prefix & tree mask cells cooperatively before setting ancestors
        if cutlass.const_expr(tree_mask_mode == 0):
            mask_u8_t = cute.make_tensor(
                tree_mask_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
            )
            seq_tree_base = Int64(v_tokens * v_tokens) * Int64(bid) + s_seq_prefix[
                0
            ] * Int64(v_tokens)
            row_stride = my_seq_len + Int64(v_tokens)
            r_idx = Int32(0)
            while r_idx < Int32(v_tokens):
                row_base = seq_tree_base + row_stride * Int64(r_idx)
                if cutlass.const_expr(fill_prefix_mask):
                    col_p = Int64(tid)
                    while col_p < my_seq_len:
                        mask_u8_t[row_base + col_p] = Uint8(1)
                        col_p = col_p + Int64(threads)
                if tid < v_tokens:
                    val_init = Uint8(0)
                    if tid == 0:
                        val_init = Uint8(1)
                    mask_u8_t[row_base + my_seq_len + Int64(tid)] = val_init
                r_idx = r_idx + Int32(1)
        elif cutlass.const_expr(tree_mask_mode == 1):
            mask_u8_t = cute.make_tensor(
                tree_mask_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
            )
            block_mask_base = Int64(v_tokens * v_tokens) * Int64(bid)
            cell = Uint32(tid)
            while cell < Uint32(v_tokens * v_tokens):
                c_mod = cell % Uint32(v_tokens)
                val_init = Uint8(0)
                if c_mod == Uint32(0):
                    val_init = Uint8(1)
                mask_u8_t[block_mask_base + Int64(cell)] = val_init
                cell = cell + Uint32(threads)

        cute.arch.sync_threads()

        # 6. Parallel O(depth) ancestor walk for positions, retrieve_*, and tree_mask
        if tid < v_tokens:
            base_node_off = Int64(bid * v_tokens + tid)
            ret_idx_t[base_node_off] = base_node_off
            ret_next_tok_t[base_node_off] = Int64(s_next_tok[tid])
            ret_next_sib_t[base_node_off] = Int64(s_next_sib[tid])

            depth_cnt = Int64(0)
            if cutlass.const_expr(tree_mask_mode == 2):
                mask_packed_t = cute.make_tensor(
                    tree_mask_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
                )
                bitmask = Uint32(1)
                if tid > 0:
                    cur = Int32(tid)
                    step = Int32(0)
                    while cur > Int32(0):
                        depth_cnt = depth_cnt + Int64(1)
                        bitmask = bitmask | (Uint32(1) << Uint32(cur))
                        cur = s_parent_node[cur]
                        step = step + Int32(1)
                        if step >= Int32(v_tokens):
                            cur = Int32(0)
                mask_packed_t[base_node_off] = PackedMaskDtype(bitmask)
            elif cutlass.const_expr(tree_mask_mode == 0):
                mask_u8_t = cute.make_tensor(
                    tree_mask_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
                )
                seq_tree_base = Int64(v_tokens * v_tokens) * Int64(bid) + s_seq_prefix[
                    0
                ] * Int64(v_tokens)
                row_tree_start = (
                    seq_tree_base
                    + (my_seq_len + Int64(v_tokens)) * Int64(tid)
                    + my_seq_len
                )
                if tid > 0:
                    cur = Int32(tid)
                    step = Int32(0)
                    while cur > Int32(0):
                        depth_cnt = depth_cnt + Int64(1)
                        mask_u8_t[row_tree_start + Int64(cur)] = Uint8(1)
                        cur = s_parent_node[cur]
                        step = step + Int32(1)
                        if step >= Int32(v_tokens):
                            cur = Int32(0)
            else:
                mask_u8_t = cute.make_tensor(
                    tree_mask_ptr, cute.make_layout(_MAX_TENSOR_EXTENT)
                )
                row_tree_start = Int64(v_tokens * v_tokens * bid + v_tokens * tid)
                if tid > 0:
                    cur = Int32(tid)
                    step = Int32(0)
                    while cur > Int32(0):
                        depth_cnt = depth_cnt + Int64(1)
                        mask_u8_t[row_tree_start + Int64(cur)] = Uint8(1)
                        cur = s_parent_node[cur]
                        step = step + Int32(1)
                        if step >= Int32(v_tokens):
                            cur = Int32(0)

            positions_t[base_node_off] = my_seq_len + depth_cnt

    @cute.jit
    def _launch(
        bonus_ptr: cute.Pointer,
        plist_ptr: cute.Pointer,
        sel_ptr: cute.Pointer,
        draft_in_ptr: cute.Pointer,
        seq_lens_ptr: cute.Pointer,
        tree_mask_ptr: cute.Pointer,
        positions_t: cute.Tensor,
        ret_idx_ptr: cute.Pointer,
        ret_next_tok_ptr: cute.Pointer,
        ret_next_sib_ptr: cute.Pointer,
        draft_out_ptr: cute.Pointer,
        bonus_s0: Int64,
        plist_s0: Int64,
        plist_s1: Int64,
        sel_s0: Int64,
        sel_s1: Int64,
        draft_s0: Int64,
        draft_s1: Int64,
        seq_s0: Int64,
        bs: Int32,
        stream: cuda_driver.CUstream,
    ):
        _build_tree_kernel(
            bonus_ptr,
            plist_ptr,
            sel_ptr,
            draft_in_ptr,
            seq_lens_ptr,
            tree_mask_ptr,
            positions_t,
            ret_idx_ptr,
            ret_next_tok_ptr,
            ret_next_sib_ptr,
            draft_out_ptr,
            bonus_s0,
            plist_s0,
            plist_s1,
            sel_s0,
            sel_s1,
            draft_s0,
            draft_s1,
            seq_s0,
        ).launch(grid=bs, block=threads, stream=stream)

    return (
        _launch,
        BonusDtype,
        DraftInDtype,
        OutTokDtype,
        SeqDtype,
        PackedMaskDtype,
    )


def try_coop_build_tree_kernel_efficient(
    bonus_tokens: torch.Tensor,
    parent_list: torch.Tensor,
    top_scores_index: torch.Tensor,
    draft_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_sum: int,
    topk: int,
    spec_steps: int,
    num_verify_tokens: int,
    tree_mask_mode: TreeMaskMode = TreeMaskMode.FULL_MASK,
    tree_mask_buf: Optional[torch.Tensor] = None,
    fill_prefix_mask: bool = True,
) -> Optional[
    Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
]:
    """Fused ``cuda.coop.cutlass`` replacement for ``build_tree_kernel_efficient``.

    Eliminates ``torch.cat((bonus_tokens, draft_tokens))``, ``tree_mask.fill_``,
    ``torch.full((3, bs, V), -1)``, and the serial ``tid == 0`` / ``O(BS)`` loops
    of ``build_tree_efficient`` in favor of one cooperative CuTe DSL kernel.
    """
    if not is_coop_eagle_tree_available():
        return None
    if not isinstance(parent_list, torch.Tensor):
        return None
    mode_int = int(tree_mask_mode)
    if mode_int not in (0, 1, 2):
        return None
    if topk <= 0 or spec_steps <= 0:
        return None
    if not (1 <= num_verify_tokens <= _MAX_VERIFY_TOKENS):
        return None
    if mode_int == int(TreeMaskMode.QLEN_ONLY_BITPACKING) and num_verify_tokens > 32:
        return None

    if (
        not seq_lens.is_cuda
        or not bonus_tokens.is_cuda
        or not draft_tokens.is_cuda
        or not top_scores_index.is_cuda
        or not parent_list.is_cuda
        or bonus_tokens.device != seq_lens.device
        or draft_tokens.device != seq_lens.device
        or top_scores_index.device != seq_lens.device
        or parent_list.device != seq_lens.device
    ):
        return None
    if (
        bonus_tokens.dtype not in (torch.int32, torch.int64)
        or draft_tokens.dtype not in (torch.int32, torch.int64)
        or seq_lens.dtype not in (torch.int32, torch.int64)
        or top_scores_index.dtype != torch.int64
        or parent_list.dtype != torch.int64
    ):
        return None

    bs = seq_lens.numel()
    if (
        seq_lens.ndim != 1
        or bonus_tokens.ndim != 1
        or bonus_tokens.numel() != bs
        or parent_list.ndim != 2
        or parent_list.shape[0] != bs
        or top_scores_index.ndim != 2
        or top_scores_index.shape != (bs, num_verify_tokens - 1)
        or draft_tokens.ndim != 2
        or draft_tokens.shape != (bs, num_verify_tokens - 1)
    ):
        return None

    expected_parent_width = 0 if spec_steps == 1 else topk * (spec_steps - 1) + 1
    parent_width = parent_list.shape[1]
    if spec_steps > 1 and parent_width != expected_parent_width:
        return None

    device = seq_lens.device
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    if dev_idx != torch.cuda.current_device():
        return None
    out_tok_dtype = torch.promote_types(bonus_tokens.dtype, draft_tokens.dtype)
    if out_tok_dtype not in (torch.int32, torch.int64):
        return None

    packed_bytes_per_item = 1
    if mode_int == int(TreeMaskMode.FULL_MASK) and seq_lens_sum < 0:
        return None
    full_mask_needed = (
        seq_lens_sum * num_verify_tokens + num_verify_tokens * num_verify_tokens * bs
    )
    if tree_mask_buf is not None:
        if (
            not tree_mask_buf.is_cuda
            or tree_mask_buf.device != device
            or not tree_mask_buf.is_contiguous()
        ):
            return None
        elem_bytes = tree_mask_buf.element_size()
        if mode_int == int(TreeMaskMode.QLEN_ONLY_BITPACKING):
            packed_bytes_per_item = (
                4 if num_verify_tokens > 16 else (2 if num_verify_tokens > 8 else 1)
            )
            if (
                elem_bytes not in (1, 2, 4)
                or (tree_mask_buf.data_ptr() % packed_bytes_per_item) != 0
                or tree_mask_buf.numel() * elem_bytes
                < bs * num_verify_tokens * packed_bytes_per_item
            ):
                return None
        elif mode_int == int(TreeMaskMode.QLEN_ONLY):
            if (
                elem_bytes != 1
                or tree_mask_buf.numel() < bs * num_verify_tokens * num_verify_tokens
            ):
                return None
        else:
            if elem_bytes != 1 or tree_mask_buf.numel() < full_mask_needed:
                return None
        tree_mask = tree_mask_buf
    elif mode_int == int(TreeMaskMode.QLEN_ONLY):
        tree_mask = torch.empty(
            (num_verify_tokens * bs * num_verify_tokens,),
            dtype=torch.bool,
            device=device,
        )
    elif mode_int == int(TreeMaskMode.QLEN_ONLY_BITPACKING):
        packed_dtypes = [torch.uint8, torch.uint16, torch.uint32]
        packed_dtype_idx = (
            0
            if num_verify_tokens <= 8
            else int(math.ceil(math.log2((num_verify_tokens + 7) // 8)))
        )
        packed_bytes_per_item = 1 << packed_dtype_idx
        tree_mask = torch.empty(
            (num_verify_tokens * bs,),
            dtype=packed_dtypes[packed_dtype_idx],
            device=device,
        )
    else:
        tree_mask = torch.empty((full_mask_needed,), dtype=torch.bool, device=device)

    retrieve_buf = torch.empty(
        (3, bs, num_verify_tokens), device=device, dtype=torch.long
    )
    retrieve_index, retrieve_next_token, retrieve_next_sibling = retrieve_buf
    positions = torch.empty((bs * num_verify_tokens,), device=device, dtype=torch.long)
    draft_tokens_out = torch.empty(
        (bs * num_verify_tokens,), device=device, dtype=out_tok_dtype
    )

    if bs == 0:
        return (
            tree_mask,
            positions,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            draft_tokens_out,
        )

    min_threads = 128 if (mode_int == 0 and fill_prefix_mask) else 64
    threads = min_threads
    while threads < num_verify_tokens:
        threads *= 2

    bonus_is_i64 = bonus_tokens.dtype == torch.int64
    draft_is_i64 = draft_tokens.dtype == torch.int64
    out_tok_is_i64 = out_tok_dtype == torch.int64
    seq_is_i64 = seq_lens.dtype == torch.int64

    (
        cuda_driver,
        _,
        cutlass,
        cute,
        make_ptr,
        from_dlpack,
        has_tvm_ffi,
        _,
        _,
        _,
        Int32,
        Int64,
        Uint8,
        Uint16,
        Uint32,
        _,
    ) = _load_cute_primitives()

    cache_key = (
        dev_idx,
        topk,
        spec_steps,
        num_verify_tokens,
        parent_width,
        mode_int,
        bool(fill_prefix_mask),
        packed_bytes_per_item,
        threads,
        bonus_is_i64,
        draft_is_i64,
        out_tok_is_i64,
        seq_is_i64,
        has_tvm_ffi,
    )

    fallback_i64_addr = positions.data_ptr()
    bonus_addr = bonus_tokens.data_ptr()
    plist_addr = parent_list.data_ptr() if parent_width > 0 else fallback_i64_addr
    sel_addr = (
        top_scores_index.data_ptr() if num_verify_tokens > 1 else fallback_i64_addr
    )
    draft_in_addr = (
        draft_tokens.data_ptr()
        if num_verify_tokens > 1
        else draft_tokens_out.data_ptr()
    )
    seq_addr = seq_lens.data_ptr()
    # Guaranteed non-empty here because bs > 0 and num_verify_tokens >= 1.
    mask_addr = tree_mask.data_ptr()
    ridx_addr = retrieve_index.data_ptr()
    rntok_addr = retrieve_next_token.data_ptr()
    rnsib_addr = retrieve_next_sibling.data_ptr()
    draft_out_addr = draft_tokens_out.data_ptr()

    bonus_s0_val = bonus_tokens.stride(0)
    plist_s0_val = parent_list.stride(0) if parent_width > 0 else 0
    plist_s1_val = parent_list.stride(1) if parent_width > 0 else 1
    sel_s0_val = top_scores_index.stride(0) if num_verify_tokens > 1 else 0
    sel_s1_val = top_scores_index.stride(1) if num_verify_tokens > 1 else 1
    draft_s0_val = draft_tokens.stride(0) if num_verify_tokens > 1 else 0
    draft_s1_val = draft_tokens.stride(1) if num_verify_tokens > 1 else 1
    seq_s0_val = seq_lens.stride(0)

    compiled_entry = _compiled_build_tree_cache.get(cache_key)
    if compiled_entry is None:
        BonusDtype = Int64 if bonus_is_i64 else Int32
        DraftInDtype = Int64 if draft_is_i64 else Int32
        OutTokDtype = Int64 if out_tok_is_i64 else Int32
        SeqDtype = Int64 if seq_is_i64 else Int32
        if mode_int == 2 and packed_bytes_per_item == 4:
            MaskCuteDtype = Uint32
        elif mode_int == 2 and packed_bytes_per_item == 2:
            MaskCuteDtype = Uint16
        else:
            MaskCuteDtype = Uint8

        bonus_elem = 8 if bonus_is_i64 else 4
        draft_elem = 8 if draft_is_i64 else 4
        out_elem = 8 if out_tok_is_i64 else 4
        seq_elem = 8 if seq_is_i64 else 4
        mask_elem = packed_bytes_per_item if mode_int == 2 else 1

        try:
            launch_fn, *_ = _build_tree_launcher(
                topk=topk,
                spec_steps=spec_steps,
                num_verify_tokens=num_verify_tokens,
                parent_width=parent_width,
                tree_mask_mode=mode_int,
                fill_prefix_mask=bool(fill_prefix_mask),
                packed_bytes_per_item=packed_bytes_per_item,
                threads=threads,
                bonus_is_i64=bonus_is_i64,
                draft_is_i64=draft_is_i64,
                out_tok_is_i64=out_tok_is_i64,
                seq_is_i64=seq_is_i64,
            )
            pos_fake = cute.runtime.make_fake_compact_tensor(
                Int64, (cute.sym_int64(),), assumed_align=8
            )
            arch_flag = _resolve_cute_gpu_arch_flag() or ""
            if has_tvm_ffi:
                stream_arg = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
                compile_opts = f"--opt-level 2 --enable-tvm-ffi{arch_flag}"
            else:
                stream_arg = cuda_driver.CUstream(
                    torch.cuda.current_stream(device).cuda_stream
                )
                compile_opts = f"--opt-level 2{arch_flag}"
            compiled_fn = cute.compile(
                launch_fn,
                make_ptr(
                    BonusDtype,
                    bonus_addr,
                    cutlass.AddressSpace.gmem,
                    assumed_align=bonus_elem,
                ),
                make_ptr(Int64, plist_addr, cutlass.AddressSpace.gmem, assumed_align=8),
                make_ptr(Int64, sel_addr, cutlass.AddressSpace.gmem, assumed_align=8),
                make_ptr(
                    DraftInDtype,
                    draft_in_addr,
                    cutlass.AddressSpace.gmem,
                    assumed_align=draft_elem,
                ),
                make_ptr(
                    SeqDtype,
                    seq_addr,
                    cutlass.AddressSpace.gmem,
                    assumed_align=seq_elem,
                ),
                make_ptr(
                    MaskCuteDtype,
                    mask_addr,
                    cutlass.AddressSpace.gmem,
                    assumed_align=mask_elem,
                ),
                pos_fake,
                make_ptr(Int64, ridx_addr, cutlass.AddressSpace.gmem, assumed_align=8),
                make_ptr(Int64, rntok_addr, cutlass.AddressSpace.gmem, assumed_align=8),
                make_ptr(Int64, rnsib_addr, cutlass.AddressSpace.gmem, assumed_align=8),
                make_ptr(
                    OutTokDtype,
                    draft_out_addr,
                    cutlass.AddressSpace.gmem,
                    assumed_align=out_elem,
                ),
                Int64(bonus_s0_val),
                Int64(plist_s0_val),
                Int64(plist_s1_val),
                Int64(sel_s0_val),
                Int64(sel_s1_val),
                Int64(draft_s0_val),
                Int64(draft_s1_val),
                Int64(seq_s0_val),
                Int32(bs),
                stream_arg,
                options=compile_opts,
            )
            compiled_entry = (
                compiled_fn,
                BonusDtype,
                DraftInDtype,
                OutTokDtype,
                SeqDtype,
                MaskCuteDtype,
                bonus_elem,
                draft_elem,
                out_elem,
                seq_elem,
                mask_elem,
            )
            _compiled_build_tree_cache[cache_key] = compiled_entry
            _log_eagle_dispatch_once("coop_build_tree_kernel_efficient")
        except Exception as exc:
            _disable_coop_on_compile_error("coop_build_tree_kernel_efficient", exc)
            return None

    if has_tvm_ffi:
        compiled_fn = compiled_entry[0]
        compiled_fn(
            bonus_addr,
            plist_addr,
            sel_addr,
            draft_in_addr,
            seq_addr,
            mask_addr,
            positions,
            ridx_addr,
            rntok_addr,
            rnsib_addr,
            draft_out_addr,
            bonus_s0_val,
            plist_s0_val,
            plist_s1_val,
            sel_s0_val,
            sel_s1_val,
            draft_s0_val,
            draft_s1_val,
            seq_s0_val,
            bs,
        )
    else:
        (
            compiled_fn,
            BonusDtype,
            DraftInDtype,
            OutTokDtype,
            SeqDtype,
            MaskCuteDtype,
            bonus_elem,
            draft_elem,
            out_elem,
            seq_elem,
            mask_elem,
        ) = compiled_entry
        stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
        compiled_fn(
            make_ptr(
                BonusDtype,
                bonus_addr,
                cutlass.AddressSpace.gmem,
                assumed_align=bonus_elem,
            ),
            make_ptr(Int64, plist_addr, cutlass.AddressSpace.gmem, assumed_align=8),
            make_ptr(Int64, sel_addr, cutlass.AddressSpace.gmem, assumed_align=8),
            make_ptr(
                DraftInDtype,
                draft_in_addr,
                cutlass.AddressSpace.gmem,
                assumed_align=draft_elem,
            ),
            make_ptr(
                SeqDtype, seq_addr, cutlass.AddressSpace.gmem, assumed_align=seq_elem
            ),
            make_ptr(
                MaskCuteDtype,
                mask_addr,
                cutlass.AddressSpace.gmem,
                assumed_align=mask_elem,
            ),
            from_dlpack(positions, assumed_align=8),
            make_ptr(Int64, ridx_addr, cutlass.AddressSpace.gmem, assumed_align=8),
            make_ptr(Int64, rntok_addr, cutlass.AddressSpace.gmem, assumed_align=8),
            make_ptr(Int64, rnsib_addr, cutlass.AddressSpace.gmem, assumed_align=8),
            make_ptr(
                OutTokDtype,
                draft_out_addr,
                cutlass.AddressSpace.gmem,
                assumed_align=out_elem,
            ),
            Int64(bonus_s0_val),
            Int64(plist_s0_val),
            Int64(plist_s1_val),
            Int64(sel_s0_val),
            Int64(sel_s1_val),
            Int64(draft_s0_val),
            Int64(draft_s1_val),
            Int64(seq_s0_val),
            Int32(bs),
            stream,
        )
    return (
        tree_mask,
        positions,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        draft_tokens_out,
    )


__all__ = [
    "is_coop_eagle_tree_available",
    "try_coop_build_tree_kernel_efficient",
    "try_coop_organize_draft_results",
    "try_coop_select_top_k_tokens_later",
]
