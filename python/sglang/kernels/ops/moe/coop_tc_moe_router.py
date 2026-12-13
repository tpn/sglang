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
"""Fused Tensor Core MoE router GEMM + ``cuda.coop.cutlass`` Top-K gating.

Fuses the two-launch NVIDIA CUDA MoE router sequence (``linear_bf16_fp32`` /
``tiny_gemm_bf16`` writing ``[M, E]`` FP32 router logits to HBM, followed by
``moe_route_warp`` / ``moe_fused_gate`` reading ``[M, E]`` back from HBM) into
a single CUDA-Graph-safe CUTLASS CuTe DSL kernel with LTO-inlined CUB block and
warp primitives (``coop.topk_max_keys``, ``coop.merge_sort_keys``, ``coop.sum``):

* **Blackwell & Vera Rubin Datacenter (SM100 / SM103 / SM107 — B200, B300,
  GB200, GB300, Vera Rubin)**: Swapped-coordinate 2-stage ``cp.async`` +
  ``tcgen05.MmaF16BF16Op`` accumulates ``W[E, H] @ X[M, H]^T`` directly in FP32
  Tensor Memory (``TmemAllocator``), loads logits into thread registers via
  ``tcgen05.Ld32x32bOp``, and feeds ``cuda.coop.cutlass`` without writing
  ``[M, E]`` logits to HBM (with automatic ``sm_103f``/``sm_100f`` family
  compilation when the active NVRTC precedes native ``compute_107a``).
* **SM80+ / Hopper / Blackwell Consumer & Workstation / DGX Spark (SM80, SM90,
  SM120, SM121+)**: Swapped-coordinate 2-stage ``cp.async`` + 4-warp
  ``warp.MmaF16BF16Op((16, 8, 16))`` Tensor Core mainloop staging 128-expert
  double-buffered chunks into the ``cuda.coop.cutlass`` routing epilogue.
* **4-warp parallel ``cuda.coop.cutlass`` consumer epilogue**: All 4 warps route
  up to 4 tokens concurrently using ``coop.merge_sort_keys(coop.this_warp().group_by(...), ...)``
  for DeepSeek grouped top-2 scoring, ``coop.merge_sort_keys(coop.this_warp(), ...)``
  for global Top-K + lowest-expert-ID tie-breaking, and
  ``coop.sum(coop.this_warp(), ...)`` for softmax/sigmoid renormalization.
"""

import functools
import logging
import os
import shutil
from typing import Any, Dict, Optional, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_TILE_T = 8
_CTA_K = 64
_BLOCK_THREADS = 128
_SUPPORTED_EXPERTS = (128, 256, 512)
_SUPPORTED_GROUP_SIZES = (4, 8, 16, 32, 64)
_SPLIT_K_CANDIDATES = (56, 32, 28, 16, 8, 4, 2, 1)

MAX_COOP_TC_ROUTER_TOKENS = 256

_coop_tc_router_disabled = False
_logged_tc_router_dispatch: set[str] = set()
_compiled_router_cache: Dict[Tuple[Any, ...], Any] = {}
_eager_workspace_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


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
def _probe_coop_tc_toolchain() -> bool:
    """Return True iff CUDA 13 (13.1-13.4 NVRTC/nvJitLink), CuTe DSL >=4.9, and
    ``cuda.coop.cutlass`` are available on an SM80+ NVIDIA GPU."""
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
            "cuda.coop.cutlass MoE router toolchain unavailable, using stock path: %s",
            exc,
        )
        return False


def is_coop_tc_moe_router_available() -> bool:
    """Whether the fused Tensor Core + ``cuda.coop.cutlass`` MoE router is active."""
    if _coop_tc_router_disabled:
        return False
    if not envs.SGLANG_OPT_MOE_COOP_TC_ROUTER.get():
        return False
    return _probe_coop_tc_toolchain()


def _disable_on_compile_error(exc: BaseException) -> None:
    global _coop_tc_router_disabled
    if not _coop_tc_router_disabled:
        logger.warning(
            "Disabling cuda.coop.cutlass Tensor Core MoE router after compile error: %s",
            exc,
        )
    _coop_tc_router_disabled = True


@functools.lru_cache(maxsize=8)
def _device_arch_info(device_index: int) -> Tuple[int, int, int]:
    major, minor = torch.cuda.get_device_capability(device_index)
    props = torch.cuda.get_device_properties(device_index)
    return major, minor, int(props.multi_processor_count)


def uses_tcgen05_tmem(device: Optional[torch.device] = None) -> bool:
    """Return True when the device supports ``tcgen05`` + ``TMEM`` (SM100/SM103/SM107)."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    idx = (
        torch.cuda.current_device()
        if device is None or device.index is None
        else device.index
    )
    major, minor, _ = _device_arch_info(idx)
    return (major, minor) in {(10, 0), (10, 3), (10, 7)}


def select_split_k(
    num_tokens: int,
    num_experts: int,
    hidden_size: int,
    num_sms: int,
) -> int:
    """Choose a deterministic K-split factor that evenly divides ``hidden_size // 64``."""
    num_m_tiles = (num_tokens + _TILE_T - 1) // _TILE_T
    num_k_tiles = hidden_size // _CTA_K
    if num_k_tiles < 4 or num_m_tiles >= num_sms:
        return 1
    max_ctas = min(max(num_sms, 48), 112 if hidden_size >= 4096 else 64)
    if num_experts >= 512:
        max_ctas = min(max_ctas, 64)
    for sk in _SPLIT_K_CANDIDATES:
        if sk == 1:
            return 1
        if num_k_tiles % sk != 0:
            continue
        if (num_k_tiles // sk) < 2:
            continue
        if num_m_tiles * sk <= max_ctas:
            return sk
    return 1


def coop_tc_moe_router_covered(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    topk: int,
    scoring_func: str = "sigmoid",
    num_fused_shared_experts: int = 0,
    num_expert_group: int = 1,
    topk_group: int = 1,
    max_tokens: int = MAX_COOP_TC_ROUTER_TOKENS,
) -> bool:
    """Check whether inputs satisfy the fused Tensor Core + ``coop`` router contract."""
    if not is_coop_tc_moe_router_available():
        return False
    if (
        not hidden_states.is_cuda
        or not weight.is_cuda
        or hidden_states.device != weight.device
        or hidden_states.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or hidden_states.ndim != 2
        or weight.ndim != 2
    ):
        return False
    dev_idx = (
        torch.cuda.current_device()
        if hidden_states.device.index is None
        else int(hidden_states.device.index)
    )
    if dev_idx != torch.cuda.current_device():
        return False
    num_tokens, hidden_size = hidden_states.shape
    num_experts, w_hidden = weight.shape
    if (
        num_tokens < 1
        or num_tokens > max_tokens
        or w_hidden != hidden_size
        or hidden_size < _CTA_K
        or (hidden_size % _CTA_K) != 0
        or num_experts not in _SUPPORTED_EXPERTS
    ):
        return False
    if (
        hidden_states.stride(1) != 1
        or (hidden_states.stride(0) % 8) != 0
        or (hidden_states.data_ptr() % 16) != 0
        or not weight.is_contiguous()
        or (weight.data_ptr() % 16) != 0
    ):
        return False
    if bias is not None:
        if (
            not bias.is_cuda
            or bias.device != hidden_states.device
            or bias.ndim != 1
            or bias.shape[0] != num_experts
            or not bias.is_contiguous()
            or bias.dtype not in (torch.float32, torch.bfloat16)
        ):
            return False
    if scoring_func not in ("sigmoid", "softmax"):
        return False
    k_routed = topk - num_fused_shared_experts
    if k_routed < 1 or num_fused_shared_experts < 0 or topk > 32:
        return False
    if num_expert_group > 1:
        if scoring_func != "sigmoid":
            return False
        if (num_experts % num_expert_group) != 0 or (32 % num_expert_group) != 0:
            return False
        experts_per_group = num_experts // num_expert_group
        if experts_per_group not in _SUPPORTED_GROUP_SIZES:
            return False
        if topk_group < 1 or topk_group > num_expert_group:
            return False
        if topk_group * experts_per_group < k_routed:
            return False
    return True


def _get_splitk_workspace(
    device: torch.device,
    num_m_tiles: int,
    split_k: int,
    num_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(partials_f32, counters_i32)`` safe for eager and CUDA-Graph capture.

    Capture streams always receive isolated graph-pool allocations so captured
    replay never aliases eager execution or other captured graphs; eager streams
    are cached per ``(dev_idx, stream_handle)``.
    """
    min_elems = num_m_tiles * split_k * _TILE_T * num_experts
    if torch.cuda.is_current_stream_capturing():
        partials = torch.empty((min_elems,), dtype=torch.float32, device=device)
        counters = torch.zeros((num_m_tiles,), dtype=torch.int32, device=device)
        return partials, counters

    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    need_partials = max(min_elems, 64 * _TILE_T * 512)
    need_counters = max(num_m_tiles, 64)
    key = (dev_idx, stream_id)
    cached = _eager_workspace_cache.get(key)
    if (
        cached is not None
        and cached[0].numel() >= min_elems
        and cached[1].numel() >= num_m_tiles
    ):
        return cached

    partials = torch.empty((need_partials,), dtype=torch.float32, device=device)
    counters = torch.zeros((need_counters,), dtype=torch.int32, device=device)
    _eager_workspace_cache[key] = (partials, counters)
    return partials, counters


# Lazily populated on first kernel compilation by _load_cute_router_primitives() so
# importing this module remains free of CUDA 13 / CuTe DSL dependencies on fallback hosts.
BFloat16: Any = None
Float32: Any = None
Int32: Any = None
Int64: Any = None
SmemAllocator: Any = None
TmemAllocator: Any = None
TmemStore: Any = None
Uint32: Any = None
Uint64: Any = None
atomic_add_global_u32: Any = None
bits_u32_to_f32: Any = None
canonicalize_biased_to_order_u32: Any = None
coop: Any = None
cpasync: Any = None
cuda_driver: Any = None
cute: Any = None
cutlass: Any = None
div_full_f32: Any = None
f32_to_bits_u32: Any = None
fast_exp_f32: Any = None
fast_sigmoid_f32: Any = None
from_dlpack: Any = None
has_tvm_ffi: Any = None
ld_global_cg_f32: Any = None
make_ptr: Any = None
membar_gl: Any = None
order_u32_to_fp32: Any = None
pipeline: Any = None
sm100_utils: Any = None
st_global_cg_f32: Any = None
st_global_cg_u32: Any = None
tcgen05: Any = None
warp: Any = None


@functools.lru_cache(maxsize=1)
def _load_cute_router_primitives():
    """Lazily load CuTe DSL, ``cuda.coop.cutlass``, and PTX helpers."""
    import cuda.bindings.driver as cuda_driver
    import cuda.coop.cutlass as coop
    import cutlass
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint64, cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import cpasync, tcgen05, warp
    from cutlass.cute.runtime import from_dlpack, make_ptr
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass.memory import SmemAllocator, TmemAllocator

    try:
        import tvm_ffi  # noqa: F401

        has_tvm_ffi = True
    except Exception:
        has_tvm_ffi = False

    @cute.struct
    class TmemStore:
        barrier: Int64
        tmem_addr: Int32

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

    @dsl_user_op
    def bits_u32_to_f32(u: Uint32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.bitcast(
                Float32.mlir_type,
                Uint32(u).ir_value(loc=loc, ip=ip),
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def fast_exp2_f32(x: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                T.f32(),
                [Float32(x).ir_value(loc=loc, ip=ip)],
                "ex2.approx.ftz.f32 $0, $1;",
                "=f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )

    @dsl_user_op
    def div_full_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                T.f32(),
                [
                    Float32(a).ir_value(loc=loc, ip=ip),
                    Float32(b).ir_value(loc=loc, ip=ip),
                ],
                "div.full.f32 $0, $1, $2;",
                "=f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )

    @dsl_user_op
    def membar_gl(*, loc=None, ip=None) -> None:
        llvm.inline_asm(
            None,
            [],
            "membar.gl;",
            "",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    @dsl_user_op
    def atomic_add_global_u32(
        base_ptr: cute.Pointer,
        idx: Int32,
        val: Uint32,
        *,
        loc=None,
        ip=None,
    ) -> Uint32:
        addr = (base_ptr + idx).toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
        return Uint32(
            llvm.inline_asm(
                T.i32(),
                [addr, Uint32(val).ir_value(loc=loc, ip=ip)],
                "atom.global.add.u32 $0, [$1], $2;",
                "=r,l,r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )

    @dsl_user_op
    def st_global_cg_u32(
        base_ptr: cute.Pointer,
        idx: Int32,
        val: Uint32,
        *,
        loc=None,
        ip=None,
    ) -> None:
        addr = (base_ptr + idx).toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
        llvm.inline_asm(
            None,
            [addr, Uint32(val).ir_value(loc=loc, ip=ip)],
            "st.global.cg.u32 [$0], $1;",
            "l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    @dsl_user_op
    def st_global_cg_f32(
        base_ptr: cute.Pointer,
        idx: Int64,
        val: Float32,
        *,
        loc=None,
        ip=None,
    ) -> None:
        addr = (base_ptr + idx).toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
        llvm.inline_asm(
            None,
            [addr, Float32(val).ir_value(loc=loc, ip=ip)],
            "st.global.cg.f32 [$0], $1;",
            "l,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    @dsl_user_op
    def ld_global_cg_f32(
        base_ptr: cute.Pointer,
        idx: Int64,
        *,
        loc=None,
        ip=None,
    ) -> Float32:
        addr = (base_ptr + idx).toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
        return Float32(
            llvm.inline_asm(
                T.f32(),
                [addr],
                "ld.global.cg.f32 $0, [$1];",
                "=f,l",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )

    @cute.jit
    def fast_exp_f32(x: Float32) -> Float32:
        return fast_exp2_f32(x * Float32(1.4426950408889634))

    @cute.jit
    def fast_sigmoid_f32(x: Float32) -> Float32:
        return div_full_f32(Float32(1.0), Float32(1.0) + fast_exp_f32(-x))

    @cute.jit
    def canonicalize_biased_to_order_u32(x: Float32) -> Uint32:
        """Canonicalize NaN -> -1e30f and -0.0f -> +0.0f, then map to monotonic Uint32."""
        bits = f32_to_bits_u32(x)
        abs_bits = bits & Uint32(0x7FFFFFFF)
        clean_bits = bits
        if abs_bits > Uint32(0x7F800000):
            clean_bits = f32_to_bits_u32(Float32(-1e30))
        elif abs_bits == Uint32(0):
            clean_bits = Uint32(0)
        res = clean_bits | Uint32(0x80000000)
        if (clean_bits & Uint32(0x80000000)) != Uint32(0):
            res = clean_bits ^ Uint32(0xFFFFFFFF)
        return res

    @cute.jit
    def order_u32_to_fp32(ord_u: Uint32) -> Float32:
        bits = ord_u ^ Uint32(0xFFFFFFFF)
        if (ord_u & Uint32(0x80000000)) != Uint32(0):
            bits = ord_u & Uint32(0x7FFFFFFF)
        return bits_u32_to_f32(bits)

    globals().update(
        {
            "BFloat16": BFloat16,
            "Float32": Float32,
            "Int32": Int32,
            "Int64": Int64,
            "SmemAllocator": SmemAllocator,
            "TmemAllocator": TmemAllocator,
            "TmemStore": TmemStore,
            "Uint32": Uint32,
            "Uint64": Uint64,
            "atomic_add_global_u32": atomic_add_global_u32,
            "bits_u32_to_f32": bits_u32_to_f32,
            "canonicalize_biased_to_order_u32": canonicalize_biased_to_order_u32,
            "coop": coop,
            "cpasync": cpasync,
            "cuda_driver": cuda_driver,
            "cute": cute,
            "cutlass": cutlass,
            "div_full_f32": div_full_f32,
            "f32_to_bits_u32": f32_to_bits_u32,
            "fast_exp_f32": fast_exp_f32,
            "fast_sigmoid_f32": fast_sigmoid_f32,
            "from_dlpack": from_dlpack,
            "has_tvm_ffi": has_tvm_ffi,
            "ld_global_cg_f32": ld_global_cg_f32,
            "make_ptr": make_ptr,
            "membar_gl": membar_gl,
            "order_u32_to_fp32": order_u32_to_fp32,
            "pipeline": pipeline,
            "sm100_utils": sm100_utils,
            "st_global_cg_f32": st_global_cg_f32,
            "st_global_cg_u32": st_global_cg_u32,
            "tcgen05": tcgen05,
            "warp": warp,
        }
    )
    return has_tvm_ffi


def _get_compiled_router(
    use_tcgen05: bool,
    num_experts: int,
    hidden_size: int,
    split_k: int,
    k_routed: int,
    num_shared: int,
    is_softmax: bool,
    has_bias: bool,
    bias_is_bf16: bool,
    num_groups: int,
    topk_groups: int,
    renormalize: bool,
    apply_scale: bool,
    has_renorm_eps: bool,
    has_non_padded: bool,
    x_stride0_div8: bool,
):
    key = (
        use_tcgen05,
        num_experts,
        hidden_size,
        split_k,
        k_routed,
        num_shared,
        is_softmax,
        has_bias,
        bias_is_bf16,
        num_groups,
        topk_groups,
        renormalize,
        apply_scale,
        has_renorm_eps,
        has_non_padded,
        x_stride0_div8,
    )
    cached = _compiled_router_cache.get(key)
    if cached is not None:
        return cached

    use_tvm = _load_cute_router_primitives()
    items_per_thread = num_experts // _BLOCK_THREADS
    l_per_lane = num_experts // 32
    k_total = k_routed + num_shared
    num_k_tiles = hidden_size // _CTA_K
    kt_per_split = num_k_tiles // split_k
    lanes_per_group = 32 // num_groups if num_groups > 1 else 32
    BiasElem = BFloat16 if bias_is_bf16 else Float32

    @cute.jit
    def _run_coop_routing_epilogue(
        tid: Int32,
        tok_base: Int32,
        valid_t: Int32,
        sC: cute.Tensor,
        s_val_w: cute.Tensor,
        s_top_e: cute.Tensor,
        s_top_w: cute.Tensor,
        bias_ptr: cute.Pointer,
        non_padded_ptr: cute.Pointer,
        out_w_t: cute.Tensor,
        out_i_t: cute.Tensor,
        routed_scale: Float32,
        shared_weight: Float32,
        renorm_eps: Float32,
    ):
        utid = Uint32(tid)
        warp_id = cute.arch.make_warp_uniform(Int32(utid >> Uint32(5)))
        lane_id = Int32(utid & Uint32(31))
        e_base = lane_id * l_per_lane
        bias_t = cute.make_tensor(bias_ptr, cute.make_layout(num_experts))
        non_padded_t = cute.make_tensor(non_padded_ptr, cute.make_layout(1))

        non_padded_limit = Int32(1 << 30)
        if cutlass.const_expr(has_non_padded):
            non_padded_limit = non_padded_t[0]

        bias_regs = coop.ThreadData(l_per_lane, dtype=Float32)
        for j in cutlass.range_constexpr(l_per_lane):
            b_v = Float32(0.0)
            if cutlass.const_expr(has_bias):
                b_v = Float32(bias_t[e_base + j])
            bias_regs[j] = b_v

        # 4 warps route 4 tokens concurrently per pass (1 pass for valid_t<=4, 2 for <=8)
        num_passes = Int32(2) if valid_t > Int32(4) else Int32(1)
        for t_pass in range(num_passes):
            t = t_pass * Int32(4) + warp_id
            if t < valid_t:
                tok_idx = tok_base + t
                if tok_idx >= non_padded_limit:
                    if lane_id < k_total:
                        out_w_t[tok_idx, lane_id] = Float32(0.0)
                        out_i_t[tok_idx, lane_id] = Int32(-1)
                else:
                    w_grp = coop.this_warp()
                    ord_w = coop.ThreadData(l_per_lane, dtype=Uint32)
                    val_w = coop.ThreadData(l_per_lane, dtype=Float32)
                    for j in cutlass.range_constexpr(l_per_lane):
                        e_idx = e_base + j
                        raw_x = sC[e_idx, t]
                        b_val = bias_regs[j]
                        val = raw_x
                        biased = raw_x
                        if cutlass.const_expr(is_softmax):
                            if cutlass.const_expr(has_bias):
                                val = raw_x + b_val
                            biased = val
                        else:
                            val = fast_sigmoid_f32(raw_x)
                            biased = (
                                val + b_val if cutlass.const_expr(has_bias) else val
                            )
                        ord_u = canonicalize_biased_to_order_u32(biased)
                        ord_w[j] = ord_u
                        val_w[j] = val
                        s_val_w[warp_id, e_idx] = val

                    keep_grp = True
                    if cutlass.const_expr(num_groups > 1):
                        top1_u = Uint32(0)
                        top2_u = Uint32(0)
                        for j in cutlass.range_constexpr(l_per_lane):
                            ou = ord_w[j]
                            if ou >= top1_u:
                                top2_u = top1_u
                                top1_u = ou
                            elif ou > top2_u:
                                top2_u = ou
                        if cutlass.const_expr(lanes_per_group > 1):
                            subgrp = (
                                coop.this_warp()
                                if cutlass.const_expr(lanes_per_group == 32)
                                else coop.this_warp().group_by(lanes_per_group)
                            )
                            td_g2 = coop.ThreadData(2, dtype=Uint32)
                            td_g2[0] = top1_u
                            td_g2[1] = top2_u
                            sorted_g2 = coop.merge_sort_keys(
                                subgrp, td_g2, descending=True
                            )
                            top1_u = sorted_g2[0]
                            top2_u = sorted_g2[1]

                        g_score_l0 = order_u32_to_fp32(top1_u) + order_u32_to_fp32(
                            top2_u
                        )
                        my_grp = Int32(Uint32(lane_id) // Uint32(lanes_per_group))
                        my_gs = cute.arch.shuffle_sync(
                            g_score_l0, my_grp * Int32(lanes_per_group)
                        )
                        g_rank = Int32(0)
                        for g_other in cutlass.range_constexpr(num_groups):
                            other_gs = cute.arch.shuffle_sync(
                                g_score_l0, Int32(g_other * lanes_per_group)
                            )
                            if (other_gs > my_gs) or (
                                other_gs == my_gs and Int32(g_other) < my_grp
                            ):
                                g_rank = g_rank + Int32(1)
                        keep_grp = g_rank < Int32(topk_groups)

                    key64_w = coop.ThreadData(l_per_lane, dtype=Uint64)
                    for j in cutlass.range_constexpr(l_per_lane):
                        e_u = Uint32(e_base + j)
                        packed = Uint64(0)
                        if keep_grp:
                            packed = (Uint64(ord_w[j]) << Uint64(32)) | Uint64(
                                Uint32(0xFFFFFFFF) - e_u
                            )
                        key64_w[j] = packed

                    sorted64_w = coop.merge_sort_keys(w_grp, key64_w, descending=True)
                    cute.arch.sync_warp()

                    for j in cutlass.range_constexpr(l_per_lane):
                        rank_pos = lane_id * l_per_lane + j
                        if rank_pos < k_routed:
                            e_sel_u = Uint32(0xFFFFFFFF) - Uint32(
                                sorted64_w[j] & Uint64(0xFFFFFFFF)
                            )
                            e_sel = Int32(e_sel_u)
                            s_top_e[warp_id, rank_pos] = e_sel
                            s_top_w[warp_id, rank_pos] = s_val_w[warp_id, e_sel]
                    cute.arch.sync_warp()

                    e_out = Int32(0)
                    w_out = Float32(0.0)
                    if lane_id < k_routed:
                        e_out = s_top_e[warp_id, lane_id]
                        w_out = s_top_w[warp_id, lane_id]

                    if cutlass.const_expr(is_softmax):
                        mx_w = cute.arch.shuffle_sync(w_out, Int32(0))
                        if lane_id < k_routed:
                            w_out = fast_exp_f32(w_out - mx_w)
                        if cutlass.const_expr(renormalize):
                            w_sum = coop.sum(w_grp, w_out)
                            denom_w = cute.arch.shuffle_sync(w_sum, Int32(0))
                            if cutlass.const_expr(has_renorm_eps):
                                denom_w = denom_w + renorm_eps
                            elif denom_w <= Float32(0.0):
                                denom_w = Float32(1.0)
                            if lane_id < k_routed:
                                w_out = div_full_f32(w_out, denom_w)
                        else:
                            part_exp = Float32(0.0)
                            for j in cutlass.range_constexpr(l_per_lane):
                                part_exp = part_exp + fast_exp_f32(val_w[j] - mx_w)
                            full_sum = coop.sum(w_grp, part_exp)
                            denom_all = cute.arch.shuffle_sync(full_sum, Int32(0))
                            if lane_id < k_routed:
                                w_out = div_full_f32(w_out, denom_all)
                    elif cutlass.const_expr(renormalize):
                        w_sum = coop.sum(w_grp, w_out)
                        denom_w = cute.arch.shuffle_sync(w_sum, Int32(0))
                        if cutlass.const_expr(has_renorm_eps):
                            denom_w = denom_w + renorm_eps
                        elif denom_w <= Float32(0.0):
                            denom_w = Float32(1.0)
                        if lane_id < k_routed:
                            w_out = div_full_f32(w_out, denom_w)

                    if cutlass.const_expr(apply_scale):
                        if lane_id < k_routed:
                            w_out = w_out * routed_scale

                    if lane_id < k_routed:
                        out_w_t[tok_idx, lane_id] = w_out
                        out_i_t[tok_idx, lane_id] = e_out
                    if cutlass.const_expr(num_shared > 0):
                        if lane_id >= k_routed and lane_id < k_total:
                            out_w_t[tok_idx, lane_id] = shared_weight
                            out_i_t[tok_idx, lane_id] = Int32(
                                num_experts + (lane_id - k_routed)
                            )
                    cute.arch.sync_warp()

    if use_tcgen05:

        @cute.kernel
        def _tcgen05_router_kernel(
            w_t: cute.Tensor,
            x_t: cute.Tensor,
            out_w_t: cute.Tensor,
            out_i_t: cute.Tensor,
            bias_ptr: cute.Pointer,
            non_padded_ptr: cute.Pointer,
            partials_ptr: cute.Pointer,
            counters_ptr: cute.Pointer,
            num_tokens: Int32,
            routed_scale: Float32,
            shared_weight: Float32,
            renorm_eps: Float32,
            mma: cute.TiledMma,
            a_layout: cute.ComposedLayout,
            b_layout: cute.ComposedLayout,
            atom_g2s: cute.CopyAtom,
        ):
            bid_m, sk, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            utid = Uint32(tid)
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tok_base = bid_m * _TILE_T
            rem_t = num_tokens - tok_base
            valid_t = _TILE_T if rem_t > _TILE_T else rem_t

            smem = SmemAllocator()
            st = smem.allocate(TmemStore)
            sA = smem.allocate_tensor(BFloat16, a_layout.outer, 128, a_layout.inner)
            sB = smem.allocate_tensor(BFloat16, b_layout.outer, 128, b_layout.inner)
            sC = smem.allocate_tensor(
                Float32,
                cute.make_layout((num_experts, _TILE_T), stride=(_TILE_T + 4, 1)),
                16,
            )
            s_val_w = smem.allocate_tensor(
                Float32,
                cute.make_layout((4, num_experts), stride=(num_experts + 4, 1)),
                16,
            )
            s_top_e = smem.allocate_tensor(
                Int32, cute.make_layout((4, 32), stride=(36, 1)), 16
            )
            s_top_w = smem.allocate_tensor(
                Float32, cute.make_layout((4, 32), stride=(36, 1)), 16
            )
            s_is_last = smem.allocate_tensor(Int32, cute.make_layout(1), 16)

            if utid < Uint32((_TILE_T * _CTA_K) // 8):
                row_z = Int32(utid >> Uint32(3))
                col8_z = Int32(utid & Uint32(7))
                k_blk_z = col8_z >> Int32(1)
                half_z = col8_z & Int32(1)
                for stg in cutlass.range_constexpr(2):
                    dst_z = cute.local_tile(
                        sB[(row_z, None), 0, k_blk_z, stg], (8,), (half_z,)
                    )
                    dst_z.fill(BFloat16(0.0))
            cute.arch.sync_threads()

            a_frag = mma.make_fragment_A(sA)
            b_frag = mma.make_fragment_B(sB)
            acc_dummy = mma.make_fragment_C(mma.partition_shape_C((128, _TILE_T)))

            tmem = TmemAllocator(
                st.tmem_addr.ptr,
                barrier_for_retrieve=pipeline.NamedBarrier(1, _BLOCK_THREADS),
            )
            tmem.allocate(32)
            if warp_idx == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(st.barrier.ptr, 1)
            cute.arch.mbarrier_init_fence()
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            acc = cute.make_tensor(tmem_ptr, acc_dummy.layout)
            tmem.relinquish_alloc_permit()

            load_copy = tcgen05.make_tmem_copy(
                cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), Float32),
                acc[(None, None), 0, 0],
            )
            src_tmem = load_copy.get_slice(tid).partition_S(acc[(None, None), 0, 0])
            coords = mma.get_slice(0).partition_C(
                cute.make_identity_tensor((128, _TILE_T))
            )
            reg_coords = load_copy.get_slice(tid).partition_D(
                coords[(None, None), 0, 0]
            )

            kt_start = sk * kt_per_split
            phase = Int32(0)
            for eb in cutlass.range_constexpr(num_experts // 128):
                # Prefetch stage 0
                gW0 = cute.local_tile(w_t, (128, _CTA_K), (eb, kt_start))
                gW0_m = mma.get_slice(0).partition_A(gW0)
                for step in cutlass.range_constexpr(8):
                    v_idx = utid + Uint32(step * _BLOCK_THREADS)
                    row = Int32(v_idx >> Uint32(3))
                    col8 = Int32(v_idx & Uint32(7))
                    k_blk = col8 >> Int32(1)
                    half = col8 & Int32(1)
                    cute.copy(
                        atom_g2s,
                        cute.local_tile(gW0_m[(row, None), 0, k_blk], (8,), (half,)),
                        cute.local_tile(sA[(row, None), 0, k_blk, 0], (8,), (half,)),
                    )
                if utid < Uint32((_TILE_T * _CTA_K) // 8):
                    row_b0 = Int32(utid >> Uint32(3))
                    col8_b0 = Int32(utid & Uint32(7))
                    k_blk_b0 = col8_b0 >> Int32(1)
                    half_b0 = col8_b0 & Int32(1)
                    if tok_base + row_b0 < num_tokens:
                        cute.copy(
                            atom_g2s,
                            cute.local_tile(
                                x_t[tok_base + row_b0, None],
                                (8,),
                                (kt_start * 8 + col8_b0,),
                            ),
                            cute.local_tile(
                                sB[(row_b0, None), 0, k_blk_b0, 0], (8,), (half_b0,)
                            ),
                        )
                cute.arch.cp_async_commit_group()

                for kt_off in range(kt_per_split):
                    cur_stg = kt_off & Int32(1)
                    nxt_stg = cur_stg ^ Int32(1)
                    if kt_off + 1 < kt_per_split:
                        kt_nxt = kt_start + kt_off + 1
                        gWn = cute.local_tile(w_t, (128, _CTA_K), (eb, kt_nxt))
                        gWn_m = mma.get_slice(0).partition_A(gWn)
                        for step in cutlass.range_constexpr(8):
                            v_idx = utid + Uint32(step * _BLOCK_THREADS)
                            row = Int32(v_idx >> Uint32(3))
                            col8 = Int32(v_idx & Uint32(7))
                            k_blk = col8 >> Int32(1)
                            half = col8 & Int32(1)
                            cute.copy(
                                atom_g2s,
                                cute.local_tile(
                                    gWn_m[(row, None), 0, k_blk], (8,), (half,)
                                ),
                                cute.local_tile(
                                    sA[(row, None), 0, k_blk, nxt_stg], (8,), (half,)
                                ),
                            )
                        if utid < Uint32((_TILE_T * _CTA_K) // 8):
                            row_bn = Int32(utid >> Uint32(3))
                            col8_bn = Int32(utid & Uint32(7))
                            k_blk_bn = col8_bn >> Int32(1)
                            half_bn = col8_bn & Int32(1)
                            if tok_base + row_bn < num_tokens:
                                cute.copy(
                                    atom_g2s,
                                    cute.local_tile(
                                        x_t[tok_base + row_bn, None],
                                        (8,),
                                        (kt_nxt * 8 + col8_bn,),
                                    ),
                                    cute.local_tile(
                                        sB[(row_bn, None), 0, k_blk_bn, nxt_stg],
                                        (8,),
                                        (half_bn,),
                                    ),
                                )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)

                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_threads()

                    if warp_idx == 0:
                        for ki in cutlass.range_constexpr(_CTA_K // 16):
                            mma.set(
                                tcgen05.Field.ACCUMULATE,
                                (kt_off > 0) or (ki > 0),
                            )
                            cute.gemm(
                                mma,
                                acc,
                                a_frag[None, None, ki, cur_stg],
                                b_frag[None, None, ki, cur_stg],
                                acc,
                            )
                        with cute.arch.elect_one():
                            tcgen05.commit(st.barrier.ptr)
                    cute.arch.mbarrier_wait(st.barrier.ptr, phase)
                    phase ^= 1
                    cute.arch.sync_threads()

                regs = cute.make_rmem_tensor(reg_coords.shape, Float32)
                cute.copy(load_copy, src_tmem, regs)
                cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(split_k == 1):
                    for item_t in cutlass.range_constexpr(_TILE_T):
                        m_loc, n_loc = reg_coords[item_t]
                        sC[eb * 128 + m_loc, n_loc] = regs[item_t]
                else:
                    base_part = Int64(bid_m * split_k + sk) * Int64(
                        _TILE_T * num_experts
                    )
                    for item_t in cutlass.range_constexpr(_TILE_T):
                        m_loc, n_loc = reg_coords[item_t]
                        if n_loc < valid_t:
                            st_global_cg_f32(
                                partials_ptr,
                                base_part
                                + Int64(n_loc * num_experts + eb * 128 + m_loc),
                                regs[item_t],
                            )
                cute.arch.sync_threads()

            tmem.free(tmem_ptr)

            run_epi = True
            if cutlass.const_expr(split_k > 1):
                membar_gl()
                cute.arch.sync_threads()
                if tid == 0:
                    old = atomic_add_global_u32(counters_ptr, bid_m, Uint32(1))
                    if old == Uint32(split_k - 1):
                        st_global_cg_u32(counters_ptr, bid_m, Uint32(0))
                        s_is_last[0] = Int32(1)
                    else:
                        s_is_last[0] = Int32(0)
                cute.arch.sync_threads()
                run_epi = s_is_last[0] != Int32(0)
                if run_epi:
                    membar_gl()
                    tile_base = Int64(bid_m * split_k) * Int64(_TILE_T * num_experts)
                    for t in range(valid_t):
                        for item in cutlass.range_constexpr(items_per_thread):
                            e_idx = item * 128 + tid
                            acc_sum = Float32(0.0)
                            for s_idx in cutlass.range_constexpr(split_k):
                                off = (
                                    tile_base
                                    + Int64(s_idx * _TILE_T * num_experts)
                                    + Int64(t * num_experts + e_idx)
                                )
                                acc_sum = acc_sum + ld_global_cg_f32(partials_ptr, off)
                            sC[e_idx, t] = acc_sum
                    cute.arch.sync_threads()

            if run_epi:
                _run_coop_routing_epilogue(
                    tid,
                    tok_base,
                    valid_t,
                    sC,
                    s_val_w,
                    s_top_e,
                    s_top_w,
                    bias_ptr,
                    non_padded_ptr,
                    out_w_t,
                    out_i_t,
                    routed_scale,
                    shared_weight,
                    renorm_eps,
                )

        @cute.jit
        def _launch(
            w_t: cute.Tensor,
            x_t: cute.Tensor,
            out_w_t: cute.Tensor,
            out_i_t: cute.Tensor,
            bias_ptr: cute.Pointer,
            non_padded_ptr: cute.Pointer,
            partials_ptr: cute.Pointer,
            counters_ptr: cute.Pointer,
            num_m_tiles: Int32,
            num_tokens: Int32,
            routed_scale: Float32,
            shared_weight: Float32,
            renorm_eps: Float32,
            stream: cuda_driver.CUstream,
        ):
            mma = cute.make_tiled_mma(
                tcgen05.MmaF16BF16Op(
                    BFloat16,
                    Float32,
                    (128, _TILE_T, 16),
                    tcgen05.CtaGroup.ONE,
                    tcgen05.OperandSource.SMEM,
                    cute.nvgpu.OperandMajorMode.K,
                    cute.nvgpu.OperandMajorMode.K,
                )
            )
            a_layout = sm100_utils.make_smem_layout_a(
                mma, (128, _TILE_T, _CTA_K), BFloat16, 2
            )
            b_layout = sm100_utils.make_smem_layout_b(
                mma, (128, _TILE_T, _CTA_K), BFloat16, 2
            )
            atom_g2s = cute.make_copy_atom(
                cpasync.CopyG2SOp(), BFloat16, num_bits_per_copy=128
            )
            _tcgen05_router_kernel(
                w_t,
                x_t,
                out_w_t,
                out_i_t,
                bias_ptr,
                non_padded_ptr,
                partials_ptr,
                counters_ptr,
                num_tokens,
                routed_scale,
                shared_weight,
                renorm_eps,
                mma,
                a_layout,
                b_layout,
                atom_g2s,
            ).launch(
                grid=(num_m_tiles, split_k, 1),
                block=_BLOCK_THREADS,
                stream=stream,
            )

    else:
        w_chunk_rows = 128
        num_outer_chunks = num_experts // w_chunk_rows
        ebs_per_chunk = w_chunk_rows // 64
        vecs_per_thread_chunk = (w_chunk_rows * _CTA_K) // (_BLOCK_THREADS * 8)

        @cute.kernel
        def _warp_mma_router_kernel(
            w_t: cute.Tensor,
            x_t: cute.Tensor,
            out_w_t: cute.Tensor,
            out_i_t: cute.Tensor,
            bias_ptr: cute.Pointer,
            non_padded_ptr: cute.Pointer,
            partials_ptr: cute.Pointer,
            counters_ptr: cute.Pointer,
            num_tokens: Int32,
            routed_scale: Float32,
            shared_weight: Float32,
            renorm_eps: Float32,
            mma: cute.TiledMma,
            atom_g2s: cute.CopyAtom,
        ):
            bid_m, sk, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            utid = Uint32(tid)
            tok_base = bid_m * _TILE_T
            rem_t = num_tokens - tok_base
            valid_t = _TILE_T if rem_t > _TILE_T else rem_t

            smem = SmemAllocator()
            # 2-stage double-buffered SMEM staging all w_chunk_rows (128 or 256) at once!
            sW = smem.allocate_tensor(
                BFloat16,
                cute.make_layout(
                    (w_chunk_rows, _CTA_K, 2),
                    stride=(_CTA_K + 8, 1, w_chunk_rows * (_CTA_K + 8)),
                ),
                16,
            )
            sX = smem.allocate_tensor(
                BFloat16,
                cute.make_layout(
                    (_TILE_T, _CTA_K, 2),
                    stride=(_CTA_K + 8, 1, _TILE_T * (_CTA_K + 8)),
                ),
                16,
            )
            sC = smem.allocate_tensor(
                Float32,
                cute.make_layout((num_experts, _TILE_T), stride=(_TILE_T + 4, 1)),
                16,
            )
            s_val_w = smem.allocate_tensor(
                Float32,
                cute.make_layout((4, num_experts), stride=(num_experts + 4, 1)),
                16,
            )
            s_top_e = smem.allocate_tensor(
                Int32, cute.make_layout((4, 32), stride=(36, 1)), 16
            )
            s_top_w = smem.allocate_tensor(
                Float32, cute.make_layout((4, 32), stride=(36, 1)), 16
            )
            s_is_last = smem.allocate_tensor(Int32, cute.make_layout(1), 16)

            if utid < Uint32((_TILE_T * _CTA_K) // 8):
                row_z = Int32(utid >> Uint32(3))
                col8_z = Int32(utid & Uint32(7))
                for stg in cutlass.range_constexpr(2):
                    dst_z = cute.local_tile(sX[row_z, None, stg], (8,), (col8_z,))
                    dst_z.fill(BFloat16(0.0))
            cute.arch.sync_threads()

            thr_mma = mma.get_slice(tid)
            sW0_sub0 = cute.local_tile(sW[None, None, 0], (64, _CTA_K), (0, 0))
            sX0 = sX[None, None, 0]
            fragA = mma.make_fragment_A(thr_mma.partition_A(sW0_sub0))
            fragB = mma.make_fragment_B(thr_mma.partition_B(sX0))

            kt_start = sk * kt_per_split
            for oc in cutlass.range_constexpr(num_outer_chunks):
                accs = [
                    mma.make_fragment_C(thr_mma.partition_shape_C((64, _TILE_T)))
                    for _ in range(ebs_per_chunk)
                ]
                for eb in cutlass.range_constexpr(ebs_per_chunk):
                    accs[eb].fill(Float32(0.0))

                # Prefetch stage 0
                gW0 = cute.local_tile(w_t, (w_chunk_rows, _CTA_K), (oc, kt_start))
                for step in cutlass.range_constexpr(vecs_per_thread_chunk):
                    v_idx = utid + Uint32(step * _BLOCK_THREADS)
                    row_w = Int32(v_idx >> Uint32(3))
                    col8_w = Int32(v_idx & Uint32(7))
                    cute.copy(
                        atom_g2s,
                        cute.local_tile(gW0[row_w, None], (8,), (col8_w,)),
                        cute.local_tile(sW[row_w, None, 0], (8,), (col8_w,)),
                    )
                if utid < Uint32((_TILE_T * _CTA_K) // 8):
                    row_x0 = Int32(utid >> Uint32(3))
                    col8_x0 = Int32(utid & Uint32(7))
                    if tok_base + row_x0 < num_tokens:
                        cute.copy(
                            atom_g2s,
                            cute.local_tile(
                                x_t[tok_base + row_x0, None],
                                (8,),
                                (kt_start * 8 + col8_x0,),
                            ),
                            cute.local_tile(sX[row_x0, None, 0], (8,), (col8_x0,)),
                        )
                cute.arch.cp_async_commit_group()

                for kt_off in range(kt_per_split):
                    cur_stg = kt_off & Int32(1)
                    nxt_stg = cur_stg ^ Int32(1)
                    if kt_off + 1 < kt_per_split:
                        kt_nxt = kt_start + kt_off + 1
                        gWn = cute.local_tile(w_t, (w_chunk_rows, _CTA_K), (oc, kt_nxt))
                        for step in cutlass.range_constexpr(vecs_per_thread_chunk):
                            v_idx = utid + Uint32(step * _BLOCK_THREADS)
                            row_w = Int32(v_idx >> Uint32(3))
                            col8_w = Int32(v_idx & Uint32(7))
                            cute.copy(
                                atom_g2s,
                                cute.local_tile(gWn[row_w, None], (8,), (col8_w,)),
                                cute.local_tile(
                                    sW[row_w, None, nxt_stg], (8,), (col8_w,)
                                ),
                            )
                        if utid < Uint32((_TILE_T * _CTA_K) // 8):
                            row_xn = Int32(utid >> Uint32(3))
                            col8_xn = Int32(utid & Uint32(7))
                            if tok_base + row_xn < num_tokens:
                                cute.copy(
                                    atom_g2s,
                                    cute.local_tile(
                                        x_t[tok_base + row_xn, None],
                                        (8,),
                                        (kt_nxt * 8 + col8_xn,),
                                    ),
                                    cute.local_tile(
                                        sX[row_xn, None, nxt_stg], (8,), (col8_xn,)
                                    ),
                                )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)

                    cute.arch.sync_threads()

                    tCsX = thr_mma.partition_B(sX[None, None, cur_stg])
                    cute.autovec_copy(tCsX, fragB)
                    for eb in cutlass.range_constexpr(ebs_per_chunk):
                        sW_sub = cute.local_tile(
                            sW[None, None, cur_stg], (64, _CTA_K), (eb, 0)
                        )
                        cute.autovec_copy(thr_mma.partition_A(sW_sub), fragA)
                        cute.gemm(mma, accs[eb], fragA, fragB, accs[eb])

                    cute.arch.sync_threads()

                for eb in cutlass.range_constexpr(ebs_per_chunk):
                    sC_tile = cute.local_tile(
                        sC, (64, _TILE_T), (oc * ebs_per_chunk + eb, 0)
                    )
                    cute.autovec_copy(accs[eb], thr_mma.partition_C(sC_tile))
                cute.arch.sync_threads()

            run_epi = True
            if cutlass.const_expr(split_k > 1):
                base_part = Int64(bid_m * split_k + sk) * Int64(_TILE_T * num_experts)
                for t in range(valid_t):
                    for item in cutlass.range_constexpr(items_per_thread):
                        e_idx = item * 128 + tid
                        st_global_cg_f32(
                            partials_ptr,
                            base_part + Int64(t * num_experts + e_idx),
                            sC[e_idx, t],
                        )
                membar_gl()
                cute.arch.sync_threads()
                if tid == 0:
                    old = atomic_add_global_u32(counters_ptr, bid_m, Uint32(1))
                    if old == Uint32(split_k - 1):
                        st_global_cg_u32(counters_ptr, bid_m, Uint32(0))
                        s_is_last[0] = Int32(1)
                    else:
                        s_is_last[0] = Int32(0)
                cute.arch.sync_threads()
                run_epi = s_is_last[0] != Int32(0)
                if run_epi:
                    membar_gl()
                    tile_base = Int64(bid_m * split_k) * Int64(_TILE_T * num_experts)
                    for t in range(valid_t):
                        for item in cutlass.range_constexpr(items_per_thread):
                            e_idx = item * 128 + tid
                            acc_sum = Float32(0.0)
                            for s_idx in cutlass.range_constexpr(split_k):
                                off = (
                                    tile_base
                                    + Int64(s_idx * _TILE_T * num_experts)
                                    + Int64(t * num_experts + e_idx)
                                )
                                acc_sum = acc_sum + ld_global_cg_f32(partials_ptr, off)
                            sC[e_idx, t] = acc_sum
                    cute.arch.sync_threads()

            if run_epi:
                _run_coop_routing_epilogue(
                    tid,
                    tok_base,
                    valid_t,
                    sC,
                    s_val_w,
                    s_top_e,
                    s_top_w,
                    bias_ptr,
                    non_padded_ptr,
                    out_w_t,
                    out_i_t,
                    routed_scale,
                    shared_weight,
                    renorm_eps,
                )

        @cute.jit
        def _launch(
            w_t: cute.Tensor,
            x_t: cute.Tensor,
            out_w_t: cute.Tensor,
            out_i_t: cute.Tensor,
            bias_ptr: cute.Pointer,
            non_padded_ptr: cute.Pointer,
            partials_ptr: cute.Pointer,
            counters_ptr: cute.Pointer,
            num_m_tiles: Int32,
            num_tokens: Int32,
            routed_scale: Float32,
            shared_weight: Float32,
            renorm_eps: Float32,
            stream: cuda_driver.CUstream,
        ):
            op = warp.MmaF16BF16Op(BFloat16, Float32, (16, _TILE_T, 16))
            mma = cute.make_tiled_mma(op, cute.make_layout((4, 1, 1)))
            atom_g2s = cute.make_copy_atom(
                cpasync.CopyG2SOp(), BFloat16, num_bits_per_copy=128
            )
            _warp_mma_router_kernel(
                w_t,
                x_t,
                out_w_t,
                out_i_t,
                bias_ptr,
                non_padded_ptr,
                partials_ptr,
                counters_ptr,
                num_tokens,
                routed_scale,
                shared_weight,
                renorm_eps,
                mma,
                atom_g2s,
            ).launch(
                grid=(num_m_tiles, split_k, 1),
                block=_BLOCK_THREADS,
                stream=stream,
            )

    sym_m = cute.sym_int()
    w_fake = cute.runtime.make_fake_compact_tensor(
        BFloat16, (num_experts, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    if x_stride0_div8:
        x_fake = cute.runtime.make_fake_tensor(
            BFloat16,
            (sym_m, hidden_size),
            (cute.sym_int64(divisibility=8), 1),
            assumed_align=16,
        )
    else:
        x_fake = cute.runtime.make_fake_compact_tensor(
            BFloat16, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
        )
    out_w_fake = cute.runtime.make_fake_compact_tensor(
        Float32, (sym_m, k_total), stride_order=(1, 0), assumed_align=4
    )
    out_i_fake = cute.runtime.make_fake_compact_tensor(
        Int32, (sym_m, k_total), stride_order=(1, 0), assumed_align=4
    )

    arch_flag = _resolve_cute_gpu_arch_flag() or ""
    if use_tvm:
        compiled = cute.compile(
            _launch,
            w_fake,
            x_fake,
            out_w_fake,
            out_i_fake,
            make_ptr(BiasElem, 0, cutlass.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 0, cutlass.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 0, cutlass.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 0, cutlass.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(1),
            Float32(1.0),
            Float32(1.0),
            Float32(0.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=f"--opt-level 2 --enable-tvm-ffi{arch_flag}",
        )
    else:
        compiled = cute.compile(
            _launch,
            w_fake,
            x_fake,
            out_w_fake,
            out_i_fake,
            make_ptr(BiasElem, 0, cutlass.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 0, cutlass.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 0, cutlass.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 0, cutlass.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(1),
            Float32(1.0),
            Float32(1.0),
            Float32(0.0),
            cuda_driver.CUstream(0),
            options=f"--opt-level 2{arch_flag}",
        )

    entry = (compiled, use_tvm, BiasElem)
    _compiled_router_cache[key] = entry
    return entry


def coop_tc_moe_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    topk: int,
    *,
    scoring_func: str = "sigmoid",
    num_fused_shared_experts: int = 0,
    renormalize: bool = True,
    routed_scaling_factor: Optional[float] = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
    num_expert_group: int = 1,
    topk_group: int = 1,
    num_token_non_padded: Optional[torch.Tensor] = None,
    renormalize_epsilon: float = 0.0,
    split_k_override: Optional[int] = None,
    force_warp_mma: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Execute the fused Tensor Core MoE router GEMM + ``cuda.coop.cutlass`` Top-K."""
    num_tokens, hidden_size = hidden_states.shape
    num_experts = weight.shape[0]
    dev = hidden_states.device
    dev_idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    major, minor, num_sms = _device_arch_info(dev_idx)
    use_tc05 = (not force_warp_mma) and ((major, minor) in {(10, 0), (10, 3), (10, 7)})

    num_m_tiles = (num_tokens + _TILE_T - 1) // _TILE_T
    if split_k_override is not None:
        split_k = int(split_k_override)
    else:
        split_k = select_split_k(num_tokens, num_experts, hidden_size, num_sms)

    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    apply_scale = bool(apply_routed_scaling_factor_on_output) and (scale != 1.0)
    shared_w = (
        1.0
        if bool(apply_routed_scaling_factor_on_output) or scale == 0.0
        else (1.0 / scale)
    )
    renorm_eps = float(renormalize_epsilon)
    has_bias = bias is not None
    bias_is_bf16 = bool(has_bias and bias.dtype == torch.bfloat16)
    has_non_padded = num_token_non_padded is not None
    grouped = num_expert_group > 1
    x_stride0_div8 = not hidden_states.is_contiguous()

    compiled, use_tvm, BiasElem = _get_compiled_router(
        use_tcgen05=use_tc05,
        num_experts=num_experts,
        hidden_size=hidden_size,
        split_k=split_k,
        k_routed=topk - num_fused_shared_experts,
        num_shared=num_fused_shared_experts,
        is_softmax=(scoring_func == "softmax"),
        has_bias=has_bias,
        bias_is_bf16=bias_is_bf16,
        num_groups=num_expert_group if grouped else 1,
        topk_groups=topk_group if grouped else 1,
        renormalize=bool(renormalize),
        apply_scale=apply_scale,
        has_renorm_eps=(renorm_eps > 0.0),
        has_non_padded=has_non_padded,
        x_stride0_div8=x_stride0_div8,
    )

    backend_tag = "tcgen05" if use_tc05 else "warp_mma"
    if backend_tag not in _logged_tc_router_dispatch:
        _logged_tc_router_dispatch.add(backend_tag)
        logger.info(
            "Using cuda.coop.cutlass fused Tensor Core MoE router (%s).", backend_tag
        )

    out_w = torch.empty((num_tokens, topk), dtype=torch.float32, device=dev)
    out_i = torch.empty((num_tokens, topk), dtype=torch.int32, device=dev)

    if split_k > 1:
        partials, counters = _get_splitk_workspace(
            dev, num_m_tiles, split_k, num_experts
        )
        partials_ptr_val = partials.data_ptr()
        counters_ptr_val = counters.data_ptr()
    else:
        partials_ptr_val = out_w.data_ptr()
        counters_ptr_val = out_i.data_ptr()

    bias_ptr_val = bias.data_ptr() if has_bias else out_w.data_ptr()
    non_padded_ptr_val = (
        num_token_non_padded.data_ptr() if has_non_padded else out_i.data_ptr()
    )

    p_bias = make_ptr(
        BiasElem, bias_ptr_val, cutlass.AddressSpace.gmem, assumed_align=4
    )
    p_non_pad = make_ptr(
        Int32, non_padded_ptr_val, cutlass.AddressSpace.gmem, assumed_align=4
    )
    p_partials = make_ptr(
        Float32, partials_ptr_val, cutlass.AddressSpace.gmem, assumed_align=16
    )
    p_counters = make_ptr(
        Int32, counters_ptr_val, cutlass.AddressSpace.gmem, assumed_align=4
    )

    if use_tvm:
        compiled(
            weight,
            hidden_states,
            out_w,
            out_i,
            p_bias,
            p_non_pad,
            p_partials,
            p_counters,
            num_m_tiles,
            num_tokens,
            scale,
            shared_w,
            renorm_eps,
        )
    else:
        stream_handle = torch.cuda.current_stream(dev).cuda_stream
        w_dl = from_dlpack(weight, assumed_align=16)
        x_dl = from_dlpack(hidden_states, assumed_align=16).mark_layout_dynamic(
            leading_dim=1
        )
        ow_dl = from_dlpack(out_w, assumed_align=4).mark_layout_dynamic(leading_dim=1)
        oi_dl = from_dlpack(out_i, assumed_align=4).mark_layout_dynamic(leading_dim=1)
        compiled(
            w_dl,
            x_dl,
            ow_dl,
            oi_dl,
            p_bias,
            p_non_pad,
            p_partials,
            p_counters,
            Int32(num_m_tiles),
            Int32(num_tokens),
            Float32(scale),
            Float32(shared_w),
            Float32(renorm_eps),
            cuda_driver.CUstream(int(stream_handle)),
        )

    return out_w, out_i


def try_coop_tc_moe_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    topk: int,
    *,
    scoring_func: str = "sigmoid",
    num_fused_shared_experts: int = 0,
    renormalize: bool = True,
    routed_scaling_factor: Optional[float] = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
    num_expert_group: int = 1,
    topk_group: int = 1,
    num_token_non_padded: Optional[torch.Tensor] = None,
    renormalize_epsilon: float = 0.0,
    max_tokens: int = MAX_COOP_TC_ROUTER_TOKENS,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Try running the fused Tensor Core + ``coop`` MoE router; return ``None`` on fallback."""
    if not coop_tc_moe_router_covered(
        hidden_states=hidden_states,
        weight=weight,
        bias=bias,
        topk=topk,
        scoring_func=scoring_func,
        num_fused_shared_experts=num_fused_shared_experts,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        max_tokens=max_tokens,
    ):
        return None
    if num_token_non_padded is not None and (
        not num_token_non_padded.is_cuda
        or num_token_non_padded.device != hidden_states.device
        or num_token_non_padded.dtype != torch.int32
        or num_token_non_padded.numel() != 1
    ):
        return None
    try:
        return coop_tc_moe_router(
            hidden_states=hidden_states,
            weight=weight,
            bias=bias,
            topk=topk,
            scoring_func=scoring_func,
            num_fused_shared_experts=num_fused_shared_experts,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
            apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            num_token_non_padded=num_token_non_padded,
            renormalize_epsilon=renormalize_epsilon,
        )
    except Exception as exc:
        _disable_on_compile_error(exc)
        return None


@functools.lru_cache(maxsize=64)
def _has_nvcc_jit_router(num_experts: int, hidden_size: int) -> bool:
    """Return True when SGLang's CUDA C++ JIT ``tiny_gemm_bf16`` + ``moe_route_warp``
    can compile and serve ``[M, hidden_size] @ [num_experts, hidden_size]^T``."""
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    has_nvcc = bool(
        shutil.which("nvcc")
        or (cuda_home and os.path.isfile(os.path.join(cuda_home, "bin", "nvcc")))
        or os.path.isfile("/usr/local/cuda/bin/nvcc")
    )
    if not has_nvcc:
        return False
    try:
        from sglang.kernels.ops.gemm.tiny_gemm import tiny_router_gemm_max_tokens

        return (
            tiny_router_gemm_max_tokens(
                num_experts=num_experts,
                hidden_size=hidden_size,
                weight_dtype=torch.bfloat16,
            )
            > 0
        )
    except Exception:
        return False


def auto_coop_tc_router_max_tokens(
    *,
    num_experts: int,
    hidden_size: int,
    scoring_func: str,
    device: Optional[torch.device] = None,
) -> int:
    """Max token rows where automatic model-layer fusion beats SGLang's 2-launch
    CUDA Graph router baseline across SM100/SM103/SM107/SM120/SM121 (0 = defer)."""
    tc05 = uses_tcgen05_tmem(device)
    if scoring_func == "softmax":
        # Qwen3-MoE (E=128): tcgen05 + TMEM (SM100/103/107) wins up to M=32;
        # portable WarpMMA (SM80+/90/120/121) wins in low-M decode (M<=4) before
        # cuBLAS + topk_softmax overtakes 1-CTA WarpMMA at M>=8. E>=256 softmax
        # (e.g. Qwen3.5 E=512) wins in decode M=1..2.
        if num_experts <= 128:
            return 32 if tc05 else 4
        return 2
    if scoring_func == "sigmoid":
        if num_experts <= 128:
            return 32 if tc05 else 4
        # For E>=256 sigmoid (DeepSeek-V3/R1), defer to SGLang's dedicated C++ JIT
        # SIMT tiny_gemm_bf16 + moe_route_warp inside CUDA Graph when nvcc JIT is
        # available, and fuse low-M decode (M<=2) when nvcc JIT is absent.
        return 0 if _has_nvcc_jit_router(num_experts, hidden_size) else 2
    return 0


def try_coop_tc_moe_topk_output(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    topk_op: Any,
    *,
    max_tokens: Optional[int] = None,
):
    """Fuse ``gate(hidden_states)`` + ``topk(hidden_states, logits)`` into one launch."""
    if not is_coop_tc_moe_router_available():
        return None
    cfg = getattr(topk_op, "topk_config", None)
    if cfg is None:
        return None
    if hidden_states.ndim != 2 or weight.ndim != 2:
        return None

    effective_max_tokens = (
        auto_coop_tc_router_max_tokens(
            num_experts=int(weight.shape[0]),
            hidden_size=int(weight.shape[1]),
            scoring_func=str(cfg.scoring_func),
            device=hidden_states.device,
        )
        if max_tokens is None
        else int(max_tokens)
    )
    if effective_max_tokens <= 0 or hidden_states.shape[0] > effective_max_tokens:
        return None

    from sglang.srt.layers.moe.topk import (
        _SGLANG_EXPERIMENTAL_LORA_OPTI,
        TopKOutputFormat,
        _resolve_dp_real_rows,
        build_precomputed_topk_output,
        can_postprocess_precomputed_topk,
    )
    from sglang.srt.runtime_context import get_exec

    if cfg.output_format is not TopKOutputFormat.STANDARD:
        return None
    if (
        cfg.custom_routing_function is not None
        or cfg.torch_native
        or cfg.sqrtsoftplus_log1p
        or cfg.fused_gate_packed_ids
        or _SGLANG_EXPERIMENTAL_LORA_OPTI
    ):
        return None
    if getattr(topk_op, "waterfill_balancer", None) is not None or getattr(
        topk_op, "enable_waterfill", False
    ):
        return None
    if not can_postprocess_precomputed_topk(cfg):
        return None
    exec_ctx = get_exec()
    if (
        exec_ctx.deterministic.enable_deterministic_inference
        or exec_ctx.moe.ep_dispatch_algorithm == "fake"
    ):
        return None
    if _resolve_dp_real_rows() is not None:
        return None
    if (
        cfg.runner_backend is not None
        and cfg.runner_backend.is_flashinfer_trtllm_routed()
        and cfg.scoring_func == "softmax"
        and not cfg.renormalize
    ):
        return None

    if cfg.use_grouped_topk:
        if bias is None or cfg.scoring_func != "sigmoid":
            return None
        num_expert_group = int(cfg.num_expert_group or 1)
        topk_group = int(cfg.topk_group or 1)
    else:
        if cfg.scoring_func not in ("sigmoid", "softmax"):
            return None
        num_expert_group = 1
        topk_group = 1

    num_token_non_padded, dispatch_info = topk_op.routing_inputs()
    kernel_non_padded = num_token_non_padded if dispatch_info is None else None
    routed = try_coop_tc_moe_router(
        hidden_states=hidden_states,
        weight=weight,
        bias=bias,
        topk=cfg.top_k,
        scoring_func=cfg.scoring_func,
        num_fused_shared_experts=0,
        renormalize=cfg.renormalize,
        routed_scaling_factor=cfg.routed_scaling_factor,
        apply_routed_scaling_factor_on_output=bool(
            cfg.apply_routed_scaling_factor_on_output
        ),
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        num_token_non_padded=kernel_non_padded,
    )
    if routed is None:
        return None

    topk_weights, topk_ids = routed
    post_non_padded = None if dispatch_info is None else num_token_non_padded
    return build_precomputed_topk_output(
        topk_weights,
        topk_ids,
        cfg,
        topk_op.layer_id,
        num_token_non_padded=post_non_padded,
        expert_location_dispatch_info=dispatch_info,
    )
