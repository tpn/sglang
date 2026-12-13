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
"""Unit tests for ``cuda.coop.cutlass`` EAGLE/MTP tree drafting & construction."""

from __future__ import annotations

import sys
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.speculative import coop_eagle_tree
from sglang.kernels.ops.speculative.coop_eagle_tree import (
    is_coop_eagle_tree_available,
    try_coop_build_tree_kernel_efficient,
    try_coop_organize_draft_results,
    try_coop_select_top_k_tokens_later,
)
from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.kernels.registry import registry
from sglang.kernels.spec import KernelBackend
from sglang.srt.environ import envs
from sglang.srt.speculative.eagle_utils import (
    build_tree_kernel_efficient,
    organize_draft_results,
)
from sglang.srt.speculative.spec_utils import (
    _select_top_k_tokens_first,
    _select_top_k_tokens_later,
    select_top_k_tokens,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _require_coop():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if not is_coop_eagle_tree_available():
        pytest.skip(
            "cuda.coop.cutlass + CUDA 13.1-13.4 + nvidia-cutlass-dsl>=4.9 not active"
        )


def _stock_organize_draft_results(
    score_list, token_list, parents_list, num_draft_token
):
    with envs.SGLANG_OPT_SPEC_COOP_EAGLE_TREE.override(False):
        return organize_draft_results(
            score_list, token_list, parents_list, num_draft_token
        )


def _stock_build_tree_kernel_efficient(*args, **kwargs):
    with envs.SGLANG_OPT_SPEC_COOP_EAGLE_TREE.override(False):
        return build_tree_kernel_efficient(*args, **kwargs)


def _make_simulated_draft_lists(
    bs: int,
    topk: int,
    steps: int,
    tok_dtype: torch.dtype,
    device: torch.device,
    seed: int,
    zero_tail_rows: int = 0,
):
    """Run step-0 + (steps-1) draft selection steps to create realistic EAGLE inputs."""
    g = torch.Generator(device=device).manual_seed(seed)
    p0 = torch.rand((bs, topk), dtype=torch.float32, device=device, generator=g)
    if zero_tail_rows > 0 and bs > zero_tail_rows:
        p0[-zero_tail_rows:] = 0.0
    p0 = torch.sort(p0, dim=-1, descending=True).values
    idx0 = torch.randint(
        0, 65536, (bs, topk), dtype=tok_dtype, device=device, generator=g
    )

    _, _, scores, tree_info = _select_top_k_tokens_first(p0, idx0, None, topk)
    score_list = [tree_info[0]]
    token_list = [tree_info[1]]
    parents_list = [tree_info[2]]

    for step in range(1, steps):
        tp = torch.rand(
            (bs * topk, topk), dtype=torch.float32, device=device, generator=g
        )
        if zero_tail_rows > 0 and bs > zero_tail_rows:
            tp[-(zero_tail_rows * topk) :] = 0.0
        tp = torch.sort(tp, dim=-1, descending=True).values
        ti = torch.randint(
            0, 65536, (bs * topk, topk), dtype=tok_dtype, device=device, generator=g
        )
        _, _, scores, tree_info = _select_top_k_tokens_later(
            step, tp, ti, None, scores, topk
        )
        score_list.append(tree_info[0])
        token_list.append(tree_info[1])
        parents_list.append(tree_info[2])

    return score_list, token_list, parents_list


def test_kernel_registry_and_capability_gating_fallback():
    for fn_name in (
        "try_coop_select_top_k_tokens_later",
        "try_coop_organize_draft_results",
        "try_coop_build_tree_kernel_efficient",
    ):
        spec = registry.get_backend(f"speculative.{fn_name}", KernelBackend.CUTE_DSL)
        assert callable(spec.load())

    if not torch.cuda.is_available():
        assert not is_coop_eagle_tree_available()
        return

    device = torch.device("cuda")
    bs, topk, steps, num_draft_token = 4, 4, 3, 8
    score_list, token_list, parents_list = _make_simulated_draft_lists(
        bs, topk, steps, torch.int64, device, seed=11
    )
    bonus = torch.randint(0, 1000, (bs,), dtype=torch.int32, device=device)
    seq_lens = torch.tensor([7, 13, 5, 19], dtype=torch.int64, device=device)

    # 1. Explicit env-flag disablement must decline coop and execute stock fallback.
    with envs.SGLANG_OPT_SPEC_COOP_EAGLE_TREE.override(False):
        assert not is_coop_eagle_tree_available()
        assert (
            try_coop_organize_draft_results(
                score_list, token_list, parents_list, num_draft_token
            )
            is None
        )
        ref_p, ref_idx, ref_tok = organize_draft_results(
            score_list, token_list, parents_list, num_draft_token
        )
        assert (
            try_coop_build_tree_kernel_efficient(
                bonus,
                ref_p,
                ref_idx,
                ref_tok,
                seq_lens,
                int(seq_lens.sum().item()),
                topk,
                steps,
                num_draft_token,
            )
            is None
        )
        ref_tree = build_tree_kernel_efficient(
            bonus,
            ref_p,
            ref_idx,
            ref_tok,
            seq_lens,
            int(seq_lens.sum().item()),
            topk,
            steps,
            num_draft_token,
        )
        assert ref_tree[0].is_cuda

    # 2. Simulated toolchain unavailability (e.g. CUDA 12 / missing package) falls back cleanly.
    coop_eagle_tree._probe_coop_toolchain.cache_clear()
    try:
        with mock.patch.dict(sys.modules, {"cuda.coop.cutlass": None}):
            coop_eagle_tree._probe_coop_toolchain.cache_clear()
            assert not is_coop_eagle_tree_available()
            assert (
                try_coop_organize_draft_results(
                    score_list, token_list, parents_list, num_draft_token
                )
                is None
            )
            fb_p, fb_idx, fb_tok = organize_draft_results(
                score_list, token_list, parents_list, num_draft_token
            )
            torch.testing.assert_close(fb_p, ref_p, rtol=0, atol=0)
            torch.testing.assert_close(fb_idx, ref_idx, rtol=0, atol=0)
            torch.testing.assert_close(fb_tok, ref_tok, rtol=0, atol=0)
    finally:
        coop_eagle_tree._probe_coop_toolchain.cache_clear()

    # 3. Unsupported shapes/devices decline gracefully without error.
    cpu_scores = [s.cpu() for s in score_list]
    cpu_tokens = [t.cpu() for t in token_list]
    cpu_parents = [p.cpu() for p in parents_list]
    assert (
        try_coop_organize_draft_results(
            cpu_scores, cpu_tokens, cpu_parents, num_draft_token
        )
        is None
    )


@pytest.mark.parametrize("bs", [0, 1, 3, 32, 128, 256])
@pytest.mark.parametrize("topk", [1, 4, 8, 10])
@pytest.mark.parametrize("tok_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "hidden_cfg",
    [None, (128, torch.bfloat16), (129, torch.float16), (256, torch.float32)],
)
def test_coop_select_top_k_tokens_later_parity(bs, topk, tok_dtype, hidden_cfg):
    _require_coop()
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(1000 + bs * 17 + topk)

    scores = torch.rand((bs, topk), dtype=torch.float32, device=device, generator=g)
    topk_p = torch.rand(
        (bs * topk, topk), dtype=torch.float32, device=device, generator=g
    )
    topk_index = torch.randint(
        0, 50000, (bs * topk, topk), dtype=tok_dtype, device=device, generator=g
    )
    if hidden_cfg is None:
        hidden = None
    else:
        h_dim, h_dtype = hidden_cfg
        # Use a padded backing tensor to exercise non-trivial row strides.
        backing = torch.randn(
            (bs * topk, h_dim + 8), dtype=h_dtype, device=device, generator=g
        )
        hidden = backing[:, :h_dim]

    step_idx = 2
    actual = try_coop_select_top_k_tokens_later(
        step_idx, topk_p, topk_index, hidden, scores, topk
    )
    assert actual is not None
    expected = _select_top_k_tokens_later(
        step_idx, topk_p, topk_index, hidden, scores, topk
    )

    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    if hidden is None:
        assert actual[1] is None
    else:
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)
    for a_info, e_info in zip(actual[3], expected[3]):
        torch.testing.assert_close(a_info, e_info, rtol=0, atol=0)


def _stable_topk_indices(values_2d: torch.Tensor, k: int) -> torch.Tensor:
    """Deterministic lowest-index tie-breaking Top-K reference (NaNs highest, -0.0 == +0.0)."""
    # Map float32 to total-order int64 keys matching IEEE magnitude with NaNs above +inf.
    clean = torch.where(values_2d == 0.0, torch.zeros_like(values_2d), values_2d)
    bits = clean.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    is_nan = torch.isnan(values_2d)
    is_neg = (bits & 0x80000000) != 0
    order = torch.where(
        is_nan,
        torch.full_like(bits, 0xFFFFFFFF),
        torch.where(is_neg, bits ^ 0xFFFFFFFF, bits ^ 0x80000000),
    )
    return torch.argsort(order, dim=-1, descending=True, stable=True)[:, :k]


def test_coop_select_and_organize_tie_breaking_special_floats():
    """Verify deterministic lowest-index tie-breaking on all-zero rows, ties, -0.0/+0.0, and NaNs."""
    _require_coop()
    device = torch.device("cuda")
    bs, topk = 6, 4

    scores = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],  # padded CUDA-graph row
            [0.5, 0.5, 0.5, 0.5],  # exact ties
            [-0.0, 0.0, -0.0, 0.0],  # signed zeros
            [1.0, float("nan"), 2.0, float("inf")],  # NaN & +inf
            [0.25, 0.5, 0.25, 0.5],
            [float("-inf"), -1.0, -1.0, float("-inf")],
        ],
        dtype=torch.float32,
        device=device,
    )
    topk_p = torch.zeros((bs * topk, topk), dtype=torch.float32, device=device)
    topk_p[4:8] = torch.tensor(
        [[0.5, 0.5, 0.25, 0.25]] * 4, dtype=torch.float32, device=device
    )
    topk_p[8:12] = torch.tensor(
        [[-0.0, 0.0, -0.0, 0.0]] * 4, dtype=torch.float32, device=device
    )
    topk_p[12:16] = torch.tensor(
        [[1.0, 1.0, float("nan"), 1.0]] * 4, dtype=torch.float32, device=device
    )
    topk_p[16:20] = torch.tensor(
        [[0.5, 0.25, 0.5, 0.25]] * 4, dtype=torch.float32, device=device
    )
    topk_p[20:24] = torch.tensor(
        [[1.0, 1.0, 1.0, 1.0]] * 4, dtype=torch.float32, device=device
    )
    topk_index = torch.arange(bs * topk * topk, dtype=torch.int64, device=device).view(
        bs * topk, topk
    )

    actual = try_coop_select_top_k_tokens_later(
        1, topk_p, topk_index, None, scores, topk
    )
    assert actual is not None
    expected = _select_top_k_tokens_later(1, topk_p, topk_index, None, scores, topk)

    # Selected values and expanded score tensors match torch.topk bit-for-bit (including NaNs).
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(
        actual[3][0], expected[3][0], rtol=0, atol=0, equal_nan=True
    )
    torch.testing.assert_close(actual[3][1], expected[3][1], rtol=0, atol=0)

    # Unlike torch.topk (which is unstable on ties), coop guarantees lowest-index tie-breaking.
    ref_cs_idx = _stable_topk_indices(actual[3][0].flatten(1), topk)
    ref_input_ids = torch.gather(
        topk_index.view(bs, topk * topk), 1, ref_cs_idx
    ).flatten()
    torch.testing.assert_close(actual[0], ref_input_ids, rtol=0, atol=0)
    torch.testing.assert_close(actual[3][2], ref_cs_idx + topk, rtol=0, atol=0)

    # Also test organize_draft_results on the resulting special-float lists.
    score_list = [scores.unsqueeze(1), actual[3][0]]
    token_list = [
        torch.arange(bs * topk, dtype=torch.int64, device=device).view(bs, topk),
        actual[3][1],
    ]
    parents_list = [
        torch.arange(-1, topk, dtype=torch.long, device=device).expand(bs, -1),
        actual[3][2],
    ]
    org_actual = try_coop_organize_draft_results(
        score_list, token_list, parents_list, num_draft_token=9
    )
    assert org_actual is not None
    cat_scores = torch.cat(score_list, dim=1).flatten(1)
    cat_tokens = torch.cat(token_list, dim=1)
    ref_org_idx = torch.sort(_stable_topk_indices(cat_scores, 8), dim=-1).values
    ref_org_tok = torch.gather(cat_tokens, 1, ref_org_idx)
    ref_org_par = parents_list[0].contiguous()
    torch.testing.assert_close(org_actual[0], ref_org_par, rtol=0, atol=0)
    torch.testing.assert_close(org_actual[1], ref_org_idx, rtol=0, atol=0)
    torch.testing.assert_close(org_actual[2], ref_org_tok, rtol=0, atol=0)


@pytest.mark.parametrize("bs", [0, 1, 5, 32, 256])
@pytest.mark.parametrize(
    "spec_cfg",
    [
        (4, 1, 4),  # single-step (empty parent_out)
        (4, 4, 8),  # standard EAGLE-2 unit-test shape
        (8, 5, 64),  # standard EAGLE-2/3 64-token tree
        (10, 6, 60),  # EAGLE-3 60-token wide tree
    ],
)
@pytest.mark.parametrize("tok_dtype", [torch.int32, torch.int64])
def test_coop_organize_draft_results_parity(bs, spec_cfg, tok_dtype):
    _require_coop()
    topk, steps, num_draft_token = spec_cfg
    device = torch.device("cuda")
    score_list, token_list, parents_list = _make_simulated_draft_lists(
        bs,
        topk,
        steps,
        tok_dtype,
        device,
        seed=2000 + bs * 13 + topk * 7 + steps,
        zero_tail_rows=2 if bs >= 5 else 0,
    )
    # Confirm step-0 parent tensor uses broadcast stride(0) == 0 when bs > 1.
    if bs > 1:
        assert parents_list[0].stride(0) == 0

    actual = try_coop_organize_draft_results(
        score_list, token_list, parents_list, num_draft_token
    )
    assert actual is not None
    expected = _stock_organize_draft_results(
        score_list, token_list, parents_list, num_draft_token
    )
    for a_t, e_t in zip(actual, expected):
        assert a_t.dtype == e_t.dtype
        assert a_t.shape == e_t.shape
        torch.testing.assert_close(a_t, e_t, rtol=0, atol=0)


@pytest.mark.parametrize("bs", [0, 1, 3, 32, 128, 256])
@pytest.mark.parametrize(
    "mode_and_cfg",
    [
        (TreeMaskMode.FULL_MASK, True, 8, 5, 64),
        (TreeMaskMode.FULL_MASK, False, 8, 5, 64),
        (TreeMaskMode.QLEN_ONLY, True, 10, 6, 60),
        (TreeMaskMode.QLEN_ONLY, True, 4, 1, 4),
        (TreeMaskMode.QLEN_ONLY_BITPACKING, True, 4, 3, 8),  # uint8 bitmask
        (TreeMaskMode.QLEN_ONLY_BITPACKING, True, 4, 4, 16),  # uint16 bitmask
        (TreeMaskMode.QLEN_ONLY_BITPACKING, True, 8, 4, 32),  # uint32 bitmask
    ],
)
@pytest.mark.parametrize("strided_views", [False, True])
def test_coop_build_tree_kernel_efficient_parity(bs, mode_and_cfg, strided_views):
    _require_coop()
    mode, fill_prefix_mask, topk, steps, num_verify_tokens = mode_and_cfg
    if strided_views and bs not in (1, 3, 32):
        pytest.skip("Strided view coverage needs representative non-empty sizes only")

    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(3000 + bs * 19 + int(mode) * 101)
    score_list, token_list, parents_list = _make_simulated_draft_lists(
        bs, topk, steps, torch.int64, device, seed=4000 + bs + num_verify_tokens
    )
    parent_list, top_scores_index, draft_tokens = _stock_organize_draft_results(
        score_list, token_list, parents_list, num_verify_tokens
    )
    bonus_tokens = torch.randint(
        0, 32000, (bs,), dtype=torch.int32, device=device, generator=g
    )
    seq_lens = (
        torch.randint(1, 512, (bs,), dtype=torch.int64, device=device, generator=g)
        if bs > 0
        else torch.empty((0,), dtype=torch.int64, device=device)
    )
    seq_lens_sum = int(seq_lens.sum().item()) if bs > 0 else 0

    if strided_views and bs > 0:
        # Embed inputs in strided [::2] / [::2, ::2] views to test stride handling.
        b_back = torch.full((bs * 2,), -99, dtype=torch.int32, device=device)
        b_back[::2] = bonus_tokens
        bonus_in = b_back[::2]

        s_back = torch.full((bs * 2,), 99999, dtype=torch.int64, device=device)
        s_back[::2] = seq_lens
        seq_in = s_back[::2]

        d_w = num_verify_tokens - 1
        d_back = torch.full((bs * 2, d_w * 2), -77, dtype=torch.int64, device=device)
        d_back[::2, ::2] = draft_tokens
        draft_in = d_back[::2, ::2]

        t_back = torch.full((bs * 2, d_w * 2), -55, dtype=torch.int64, device=device)
        t_back[::2, ::2] = top_scores_index
        top_idx_in = t_back[::2, ::2]

        if parent_list.shape[1] > 0:
            p_w = parent_list.shape[1]
            p_back = torch.full(
                (bs * 2, p_w * 2), -33, dtype=torch.int64, device=device
            )
            p_back[::2, ::2] = parent_list
            parent_in = p_back[::2, ::2]
        else:
            parent_in = parent_list
    else:
        bonus_in = bonus_tokens
        seq_in = seq_lens
        draft_in = draft_tokens
        top_idx_in = top_scores_index
        parent_in = parent_list

    # For fill_prefix_mask=False, pass a preallocated zeroed buffer with trailing sentinel cells.
    sentinel_extra = 23
    coop_buf = None
    ref_buf = None
    if not fill_prefix_mask:
        mask_len = seq_lens_sum * num_verify_tokens + bs * num_verify_tokens**2
        coop_buf = torch.zeros(
            (mask_len + sentinel_extra,), dtype=torch.bool, device=device
        )
        coop_buf[-sentinel_extra:] = True
        ref_buf = coop_buf[:mask_len].clone()

    actual = try_coop_build_tree_kernel_efficient(
        bonus_tokens=bonus_in,
        parent_list=parent_in,
        top_scores_index=top_idx_in,
        draft_tokens=draft_in,
        seq_lens=seq_in,
        seq_lens_sum=seq_lens_sum,
        topk=topk,
        spec_steps=steps,
        num_verify_tokens=num_verify_tokens,
        tree_mask_mode=mode,
        tree_mask_buf=coop_buf,
        fill_prefix_mask=fill_prefix_mask,
    )
    assert actual is not None

    expected = _stock_build_tree_kernel_efficient(
        bonus_tokens=bonus_tokens,
        parent_list=parent_list,
        top_scores_index=top_scores_index,
        draft_tokens=draft_tokens,
        seq_lens=seq_lens,
        seq_lens_sum=seq_lens_sum,
        topk=topk,
        spec_steps=steps,
        num_verify_tokens=num_verify_tokens,
        tree_mask_mode=mode,
        tree_mask_buf=ref_buf,
        fill_prefix_mask=fill_prefix_mask,
    )

    if coop_buf is not None:
        assert coop_buf[-sentinel_extra:].all()
        torch.testing.assert_close(
            actual[0][: ref_buf.numel()], expected[0], rtol=0, atol=0
        )
    else:
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)

    for idx in range(1, 6):
        assert actual[idx].dtype == expected[idx].dtype
        assert actual[idx].shape == expected[idx].shape
        torch.testing.assert_close(actual[idx], expected[idx], rtol=0, atol=0)

    # End-to-end greedy tree verification check on non-empty trees.
    if bs > 0 and not strided_views and bs <= 32:
        from sglang.kernels.ops.speculative.tree import verify_tree_greedy

        candidates = actual[5].view(bs, num_verify_tokens).to(torch.int64)
        # Synthesize target predictions that accept several tree branches.
        target_predict = candidates.roll(-1, dims=1).clone()
        predicts_a = torch.full(
            (bs * num_verify_tokens,), -1, dtype=torch.int32, device=device
        )
        accept_idx_a = torch.full((bs, steps + 1), -1, dtype=torch.int32, device=device)
        accept_num_a = torch.zeros((bs,), dtype=torch.int32, device=device)

        predicts_e = predicts_a.clone()
        accept_idx_e = accept_idx_a.clone()
        accept_num_e = accept_num_a.clone()

        verify_tree_greedy(
            predicts=predicts_a,
            accept_index=accept_idx_a,
            accept_token_num=accept_num_a,
            candidates=candidates,
            retrive_index=actual[2],
            retrive_next_token=actual[3],
            retrive_next_sibling=actual[4],
            target_predict=target_predict,
        )
        verify_tree_greedy(
            predicts=predicts_e,
            accept_index=accept_idx_e,
            accept_token_num=accept_num_e,
            candidates=expected[5].view(bs, num_verify_tokens).to(torch.int64),
            retrive_index=expected[2],
            retrive_next_token=expected[3],
            retrive_next_sibling=expected[4],
            target_predict=target_predict,
        )
        torch.testing.assert_close(predicts_a, predicts_e, rtol=0, atol=0)
        torch.testing.assert_close(accept_idx_a, accept_idx_e, rtol=0, atol=0)
        torch.testing.assert_close(accept_num_a, accept_num_e, rtol=0, atol=0)


@pytest.mark.parametrize("bs", [1, 8, 64])
@pytest.mark.parametrize(
    "mask_mode",
    [
        TreeMaskMode.FULL_MASK,
        TreeMaskMode.QLEN_ONLY,
        TreeMaskMode.QLEN_ONLY_BITPACKING,
    ],
)
def test_end_to_end_cudagraph_capture_and_replay(bs, mask_mode):
    """Capture full multi-step EAGLE drafting + tree build inside a CUDA Graph and verify replays."""
    _require_coop()
    device = torch.device("cuda")
    topk = 8 if mask_mode != TreeMaskMode.QLEN_ONLY_BITPACKING else 4
    steps = 5 if mask_mode != TreeMaskMode.QLEN_ONLY_BITPACKING else 4
    num_verify_tokens = 64 if mask_mode != TreeMaskMode.QLEN_ONLY_BITPACKING else 16
    hidden_dim = 512
    max_kv_len = 2048

    # Static input buffers mutated across CUDA Graph replays.
    p0_buf = torch.zeros((bs, topk), dtype=torch.float32, device=device)
    idx0_buf = torch.zeros((bs, topk), dtype=torch.int64, device=device)
    h0_buf = torch.zeros((bs, hidden_dim), dtype=torch.bfloat16, device=device)
    step_tp_bufs = [
        torch.zeros((bs * topk, topk), dtype=torch.float32, device=device)
        for _ in range(steps - 1)
    ]
    step_ti_bufs = [
        torch.zeros((bs * topk, topk), dtype=torch.int64, device=device)
        for _ in range(steps - 1)
    ]
    bonus_buf = torch.zeros((bs,), dtype=torch.int32, device=device)
    seq_lens_buf = torch.full((bs,), 128, dtype=torch.int64, device=device)

    if mask_mode == TreeMaskMode.FULL_MASK:
        mask_cap = bs * num_verify_tokens * (max_kv_len + num_verify_tokens)
        tree_mask_buf = torch.zeros((mask_cap,), dtype=torch.bool, device=device)
    elif mask_mode == TreeMaskMode.QLEN_ONLY:
        mask_cap = bs * num_verify_tokens * num_verify_tokens
        tree_mask_buf = torch.zeros((mask_cap,), dtype=torch.bool, device=device)
    else:
        tree_mask_buf = torch.zeros(
            (bs * num_verify_tokens,), dtype=torch.uint16, device=device
        )

    def _run_pipeline(use_coop: bool):
        with envs.SGLANG_OPT_SPEC_COOP_EAGLE_TREE.override(use_coop):
            _, h, scores, tree_info = select_top_k_tokens(
                0, p0_buf, idx0_buf, h0_buf, None, topk
            )
            s_list = [tree_info[0]]
            t_list = [tree_info[1]]
            p_list = [tree_info[2]]
            for s in range(1, steps):
                _, h, scores, tree_info = select_top_k_tokens(
                    s, step_tp_bufs[s - 1], step_ti_bufs[s - 1], h, scores, topk
                )
                s_list.append(tree_info[0])
                t_list.append(tree_info[1])
                p_list.append(tree_info[2])
            parent_list, top_scores_index, draft_tokens = organize_draft_results(
                s_list, t_list, p_list, num_verify_tokens
            )
            tree_out = build_tree_kernel_efficient(
                bonus_tokens=bonus_buf,
                parent_list=parent_list,
                top_scores_index=top_scores_index,
                draft_tokens=draft_tokens,
                seq_lens=seq_lens_buf,
                seq_lens_sum=0,
                topk=topk,
                spec_steps=steps,
                num_verify_tokens=num_verify_tokens,
                tree_mask_mode=mask_mode,
                tree_mask_buf=tree_mask_buf,
                fill_prefix_mask=True,
            )
            return h, parent_list, top_scores_index, draft_tokens, tree_out

    def _populate_inputs(seed: int, zero_last_row: bool):
        g = torch.Generator(device=device).manual_seed(seed)
        p0 = torch.sort(
            torch.rand((bs, topk), dtype=torch.float32, device=device, generator=g),
            dim=-1,
            descending=True,
        ).values
        if zero_last_row and bs > 1:
            p0[-1].zero_()
        p0_buf.copy_(p0)
        idx0_buf.copy_(
            torch.randint(
                0, 32000, (bs, topk), dtype=torch.int64, device=device, generator=g
            )
        )
        h0_buf.copy_(
            torch.randn(
                (bs, hidden_dim), dtype=torch.bfloat16, device=device, generator=g
            )
        )
        for s in range(steps - 1):
            tp = torch.sort(
                torch.rand(
                    (bs * topk, topk), dtype=torch.float32, device=device, generator=g
                ),
                dim=-1,
                descending=True,
            ).values
            if zero_last_row and bs > 1:
                tp[-topk:].zero_()
            step_tp_bufs[s].copy_(tp)
            step_ti_bufs[s].copy_(
                torch.randint(
                    0,
                    32000,
                    (bs * topk, topk),
                    dtype=torch.int64,
                    device=device,
                    generator=g,
                )
            )
        bonus_buf.copy_(
            torch.randint(
                0, 32000, (bs,), dtype=torch.int32, device=device, generator=g
            )
        )
        seq_lens_buf.copy_(
            torch.randint(
                16, max_kv_len, (bs,), dtype=torch.int64, device=device, generator=g
            )
        )

    # Warmup outside capture so CuTe DSL + coop LTO kernels compile and cache cleanly.
    _populate_inputs(seed=700, zero_last_row=False)
    _ = _run_pipeline(use_coop=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_outputs = _run_pipeline(use_coop=True)

    for replay_idx in range(4):
        zero_last = replay_idx % 2 == 1
        _populate_inputs(seed=800 + replay_idx * 37, zero_last_row=zero_last)
        tree_mask_buf.zero_()
        graph.replay()
        torch.cuda.synchronize()

        h_cap, p_cap, idx_cap, tok_cap, tree_cap = (
            captured_outputs[0].clone(),
            captured_outputs[1].clone(),
            captured_outputs[2].clone(),
            captured_outputs[3].clone(),
            tuple(t.clone() for t in captured_outputs[4]),
        )

        # 1. Captured graph replay must match eager coop execution bit-for-bit across ALL rows.
        tree_mask_buf.zero_()
        h_eager, p_eager, idx_eager, tok_eager, tree_eager = _run_pipeline(
            use_coop=True
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(h_cap, h_eager, rtol=0, atol=0)
        torch.testing.assert_close(p_cap, p_eager, rtol=0, atol=0)
        torch.testing.assert_close(idx_cap, idx_eager, rtol=0, atol=0)
        torch.testing.assert_close(tok_cap, tok_eager, rtol=0, atol=0)
        for k in range(6):
            torch.testing.assert_close(tree_cap[k], tree_eager[k], rtol=0, atol=0)

        # 2. Active (non-zeroed) rows must match stock SGLang bit-for-bit (zeroed padded rows
        #    have all-zero scores where torch.topk's tie-breaking is unstable while coop's is stable).
        tree_mask_buf.zero_()
        h_ref, p_ref, idx_ref, tok_ref, tree_ref = _run_pipeline(use_coop=False)
        torch.cuda.synchronize()

        active_bs = bs - 1 if (zero_last and bs > 1) else bs
        torch.testing.assert_close(
            h_cap[: active_bs * topk], h_ref[: active_bs * topk], rtol=0, atol=0
        )
        torch.testing.assert_close(p_cap[:active_bs], p_ref[:active_bs], rtol=0, atol=0)
        torch.testing.assert_close(
            idx_cap[:active_bs], idx_ref[:active_bs], rtol=0, atol=0
        )
        torch.testing.assert_close(
            tok_cap[:active_bs], tok_ref[:active_bs], rtol=0, atol=0
        )

        active_mask_elems = (
            int(seq_lens_buf[:active_bs].sum().item()) * num_verify_tokens
            + active_bs * num_verify_tokens * num_verify_tokens
            if mask_mode == TreeMaskMode.FULL_MASK
            else (
                active_bs * num_verify_tokens * num_verify_tokens
                if mask_mode == TreeMaskMode.QLEN_ONLY
                else active_bs * num_verify_tokens
            )
        )
        torch.testing.assert_close(
            tree_cap[0][:active_mask_elems],
            tree_ref[0][:active_mask_elems],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            tree_cap[1][: active_bs * num_verify_tokens],
            tree_ref[1][: active_bs * num_verify_tokens],
            rtol=0,
            atol=0,
        )
        for k in (2, 3, 4):
            torch.testing.assert_close(
                tree_cap[k][:active_bs], tree_ref[k][:active_bs], rtol=0, atol=0
            )
        torch.testing.assert_close(
            tree_cap[5][: active_bs * num_verify_tokens],
            tree_ref[5][: active_bs * num_verify_tokens],
            rtol=0,
            atol=0,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_coop_eagle_tree_available(),
    reason="CUDA 13 + cuda.coop.cutlass EAGLE tree kernels unavailable",
)
def test_full_mask_buffer_bounds_and_device_guards(monkeypatch: pytest.MonkeyPatch):
    """Verify undersized FULL_MASK buffers and mismatched/non-current devices
    decline cleanly without corrupting `positions` or launching on the wrong stream.
    """
    device = torch.device("cuda")
    bs, topk, spec_steps, num_verify_tokens = 2, 4, 2, 7
    seq_lens = torch.tensor([16, 24], dtype=torch.int32, device=device)
    seq_lens_sum = int(seq_lens.sum().item())
    bonus_tokens = torch.tensor([11, 22], dtype=torch.int32, device=device)
    parent_list = torch.zeros((bs, topk + 1), dtype=torch.int64, device=device)
    top_scores_index = torch.arange(
        num_verify_tokens - 1, dtype=torch.int64, device=device
    ).repeat(bs, 1)
    draft_tokens = torch.arange(
        100, 100 + num_verify_tokens - 1, dtype=torch.int32, device=device
    ).repeat(bs, 1)

    needed = (
        seq_lens_sum * num_verify_tokens + num_verify_tokens * num_verify_tokens * bs
    )
    # 0-element and undersized FULL_MASK buffers must return None cleanly.
    for bad_len in (0, 1, needed - 1):
        bad_buf = torch.zeros((bad_len,), dtype=torch.bool, device=device)
        assert (
            try_coop_build_tree_kernel_efficient(
                bonus_tokens=bonus_tokens,
                parent_list=parent_list,
                top_scores_index=top_scores_index,
                draft_tokens=draft_tokens,
                seq_lens=seq_lens,
                seq_lens_sum=seq_lens_sum,
                topk=topk,
                spec_steps=spec_steps,
                num_verify_tokens=num_verify_tokens,
                tree_mask_mode=TreeMaskMode.FULL_MASK,
                tree_mask_buf=bad_buf,
                fill_prefix_mask=True,
            )
            is None
        )

    # Exact-size FULL_MASK buffer succeeds.
    exact_buf = torch.zeros((needed,), dtype=torch.bool, device=device)
    res = try_coop_build_tree_kernel_efficient(
        bonus_tokens=bonus_tokens,
        parent_list=parent_list,
        top_scores_index=top_scores_index,
        draft_tokens=draft_tokens,
        seq_lens=seq_lens,
        seq_lens_sum=seq_lens_sum,
        topk=topk,
        spec_steps=spec_steps,
        num_verify_tokens=num_verify_tokens,
        tree_mask_mode=TreeMaskMode.FULL_MASK,
        tree_mask_buf=exact_buf,
        fill_prefix_mask=True,
    )
    assert res is not None
    assert res[0].data_ptr() == exact_buf.data_ptr()
    assert res[1].tolist()[:num_verify_tokens] == [16, 17, 17, 17, 17, 18, 18]

    # Non-current active CUDA device must decline across all three ops so TVM-FFI
    # env-stream launches never target the wrong device stream/context.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 99)
    scores = torch.randn((bs, topk), dtype=torch.float32, device=device)
    topk_p = torch.rand((bs * topk, topk), dtype=torch.float32, device=device)
    topk_idx = torch.zeros((bs * topk, topk), dtype=torch.int64, device=device)
    assert (
        try_coop_select_top_k_tokens_later(1, topk_p, topk_idx, None, scores, topk)
        is None
    )
    assert (
        try_coop_organize_draft_results(
            [scores, scores],
            [
                torch.zeros((bs, topk), dtype=torch.int32, device=device),
                torch.zeros((bs, topk), dtype=torch.int32, device=device),
            ],
            [
                torch.zeros((bs, topk + 1), dtype=torch.int64, device=device),
                torch.zeros((bs, topk), dtype=torch.int64, device=device),
            ],
            num_verify_tokens,
        )
        is None
    )
    assert (
        try_coop_build_tree_kernel_efficient(
            bonus_tokens=bonus_tokens,
            parent_list=parent_list,
            top_scores_index=top_scores_index,
            draft_tokens=draft_tokens,
            seq_lens=seq_lens,
            seq_lens_sum=seq_lens_sum,
            topk=topk,
            spec_steps=spec_steps,
            num_verify_tokens=num_verify_tokens,
            tree_mask_mode=TreeMaskMode.FULL_MASK,
            tree_mask_buf=exact_buf,
            fill_prefix_mask=True,
        )
        is None
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
