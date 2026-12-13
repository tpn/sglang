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
"""Unit tests for fused Tensor Core + ``cuda.coop.cutlass`` MoE router."""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.moe import coop_tc_moe_router as router_mod
from sglang.kernels.ops.moe.coop_tc_moe_router import (
    coop_tc_moe_router,
    coop_tc_moe_router_covered,
    is_coop_tc_moe_router_available,
    try_coop_tc_moe_router,
    uses_tcgen05_tmem,
)
from sglang.kernels.registry import registry
from sglang.kernels.spec import KernelBackend
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.fixture(autouse=True)
def _enable_coop_tc_router_for_tests():
    with envs.SGLANG_OPT_MOE_COOP_TC_ROUTER.override(True):
        yield


def _require_coop_tc():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if not is_coop_tc_moe_router_available():
        pytest.skip(
            "cuda.coop.cutlass + CUDA 13.1-13.4 + nvidia-cutlass-dsl>=4.9 not active"
        )


def _reference_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    topk: int,
    *,
    scoring_func: str = "sigmoid",
    num_fused_shared_experts: int = 0,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
    num_expert_group: int = 1,
    topk_group: int = 1,
    num_token_non_padded: torch.Tensor | None = None,
    renormalize_epsilon: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic PyTorch FP32 reference matching ``route_warp.cuh`` contracts."""
    logits = torch.mm(hidden_states.float(), weight.float().T)
    m, num_experts = logits.shape
    k_routed = topk - num_fused_shared_experts
    bias_f = bias.float() if bias is not None else None

    if scoring_func == "softmax":
        val = logits + bias_f.unsqueeze(0) if bias_f is not None else logits.clone()
        biased = val.clone()
    else:
        val = torch.sigmoid(logits)
        biased = val + bias_f.unsqueeze(0) if bias_f is not None else val.clone()

    biased = torch.where(torch.isnan(biased), torch.full_like(biased, -1e30), biased)

    if num_expert_group > 1:
        epg = num_experts // num_expert_group
        grouped = biased.view(m, num_expert_group, epg)
        top2 = torch.topk(grouped, k=2, dim=-1, largest=True, sorted=True).values
        g_scores = top2[:, :, 0] + top2[:, :, 1]
        # Stable descending sort so lowest group index wins exact ties.
        g_order = torch.argsort(-g_scores, dim=-1, stable=True)
        keep_g = torch.zeros(
            (m, num_expert_group), dtype=torch.bool, device=logits.device
        )
        keep_g.scatter_(1, g_order[:, :topk_group], True)
        keep_e = keep_g.unsqueeze(-1).expand(m, num_expert_group, epg).reshape(m, -1)
        biased = torch.where(keep_e, biased, torch.full_like(biased, -float("inf")))

    # Stable descending sort ensures lowest expert ID wins exact ties.
    sel_order = torch.argsort(-biased, dim=-1, stable=True)[:, :k_routed]
    sel_ids = sel_order.to(torch.int32)
    sel_vals = val.gather(1, sel_order)

    if scoring_func == "softmax":
        mx = sel_vals[:, :1]
        w_exp = torch.exp(sel_vals - mx)
        if renormalize:
            denom = w_exp.sum(dim=-1, keepdim=True)
            if renormalize_epsilon > 0.0:
                denom = denom + renormalize_epsilon
            else:
                denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
        else:
            denom = torch.exp(val - mx).sum(dim=-1, keepdim=True)
        out_w = w_exp / denom
    else:
        out_w = sel_vals
        if renormalize:
            r_sum = out_w.sum(dim=-1, keepdim=True)
            if renormalize_epsilon > 0.0:
                denom = r_sum + renormalize_epsilon
            else:
                denom = torch.where(r_sum > 0.0, r_sum, torch.ones_like(r_sum))
            out_w = out_w / denom

    if apply_routed_scaling_factor_on_output:
        out_w = out_w * routed_scaling_factor

    if num_fused_shared_experts > 0:
        shared_w_val = (
            1.0
            if apply_routed_scaling_factor_on_output or routed_scaling_factor == 0.0
            else (1.0 / routed_scaling_factor)
        )
        sh_w = torch.full(
            (m, num_fused_shared_experts),
            shared_w_val,
            dtype=torch.float32,
            device=logits.device,
        )
        sh_i = (
            torch.arange(
                num_experts,
                num_experts + num_fused_shared_experts,
                dtype=torch.int32,
                device=logits.device,
            )
            .unsqueeze(0)
            .expand(m, -1)
        )
        out_w = torch.cat([out_w, sh_w], dim=-1)
        sel_ids = torch.cat([sel_ids, sh_i], dim=-1)

    if num_token_non_padded is not None:
        limit = int(num_token_non_padded.item())
        if limit < m:
            out_w[limit:] = 0.0
            sel_ids[limit:] = -1

    return out_w.to(torch.float32), sel_ids.to(torch.int32)


def _assert_router_match(
    got_w: torch.Tensor,
    got_i: torch.Tensor,
    ref_w: torch.Tensor,
    ref_i: torch.Tensor,
    *,
    min_id_match: float = 0.99,
    atol_w: float = 2e-3,
):
    assert got_w.shape == ref_w.shape and got_w.dtype == torch.float32
    assert got_i.shape == ref_i.shape and got_i.dtype == torch.int32
    exact_rows = (got_i == ref_i).all(dim=-1)
    match_rate = (got_i == ref_i).float().mean().item()
    assert match_rate >= min_id_match, (
        f"Expert ID agreement {match_rate:.4f} < {min_id_match:.4f}"
    )
    if exact_rows.any():
        torch.testing.assert_close(
            got_w[exact_rows], ref_w[exact_rows], atol=atol_w, rtol=2e-3
        )


def test_registry_entry():
    specs = registry.get("moe.coop_tc_moe_router")
    assert any(s.backend == KernelBackend.CUTE_DSL for s in specs)


@pytest.mark.parametrize("num_tokens", [1, 2, 3, 5, 8, 9, 16, 31, 64, 128, 256])
@pytest.mark.parametrize("hidden_size", [512, 7168])
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])
def test_deepseek_grouped_sigmoid_routing(
    num_tokens: int,
    hidden_size: int,
    bias_dtype: torch.dtype,
):
    _require_coop_tc()
    g = torch.Generator(device="cuda").manual_seed(1000 + num_tokens * 17 + hidden_size)
    x = (
        torch.randn(
            (num_tokens, hidden_size), device="cuda", dtype=torch.bfloat16, generator=g
        )
        * 0.25
    )
    w = (
        torch.randn(
            (256, hidden_size), device="cuda", dtype=torch.bfloat16, generator=g
        )
        * 0.25
    )
    bias = (
        torch.randn((256,), device="cuda", dtype=torch.float32, generator=g) * 0.08
    ).to(bias_dtype)

    ref_w, ref_i = _reference_router(
        x,
        w,
        bias,
        8,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=True,
        num_expert_group=8,
        topk_group=4,
    )
    got_w, got_i = coop_tc_moe_router(
        x,
        w,
        bias,
        8,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=True,
        num_expert_group=8,
        topk_group=4,
    )
    _assert_router_match(got_w, got_i, ref_w, ref_i, min_id_match=0.995)


@pytest.mark.parametrize(
    "num_experts,topk,num_groups,topk_group,scoring_func,renormalize",
    [
        (128, 8, 1, 1, "softmax", True),
        (128, 8, 1, 1, "softmax", False),
        (256, 8, 1, 1, "softmax", True),
        (512, 10, 1, 1, "softmax", True),
        (512, 10, 1, 1, "softmax", False),
        (128, 8, 8, 4, "sigmoid", True),
        (256, 8, 1, 1, "sigmoid", True),
        (256, 8, 1, 1, "sigmoid", False),
        (512, 8, 8, 4, "sigmoid", True),
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 7, 16, 128])
def test_router_variants_and_experts(
    num_experts: int,
    topk: int,
    num_groups: int,
    topk_group: int,
    scoring_func: str,
    renormalize: bool,
    num_tokens: int,
):
    _require_coop_tc()
    hidden_size = 1024
    g = torch.Generator(device="cuda").manual_seed(
        2000 + num_experts + topk * 31 + num_tokens
    )
    x = (
        torch.randn(
            (num_tokens, hidden_size), device="cuda", dtype=torch.bfloat16, generator=g
        )
        * 0.3
    )
    w = (
        torch.randn(
            (num_experts, hidden_size), device="cuda", dtype=torch.bfloat16, generator=g
        )
        * 0.3
    )
    bias = (
        torch.randn((num_experts,), device="cuda", dtype=torch.float32, generator=g)
        * 0.1
        if scoring_func == "sigmoid"
        else None
    )

    ref_w, ref_i = _reference_router(
        x,
        w,
        bias,
        topk,
        scoring_func=scoring_func,
        renormalize=renormalize,
        routed_scaling_factor=1.75,
        apply_routed_scaling_factor_on_output=True,
        num_expert_group=num_groups,
        topk_group=topk_group,
    )
    got_w, got_i = coop_tc_moe_router(
        x,
        w,
        bias,
        topk,
        scoring_func=scoring_func,
        renormalize=renormalize,
        routed_scaling_factor=1.75,
        apply_routed_scaling_factor_on_output=True,
        num_expert_group=num_groups,
        topk_group=topk_group,
    )
    _assert_router_match(got_w, got_i, ref_w, ref_i, min_id_match=0.995)


def test_shared_experts_padding_ties_and_nan_contracts():
    _require_coop_tc()
    # 1. Exact ties -> strictly lowest expert IDs [0, 1, ..., 7] and shared slot 256.
    x_zero = torch.zeros((6, 512), device="cuda", dtype=torch.bfloat16)
    w_zero = torch.zeros((256, 512), device="cuda", dtype=torch.bfloat16)
    bias = torch.zeros((256,), device="cuda", dtype=torch.float32)
    bias[0] = float("nan")  # NaN must rank LAST, never first!
    bias[1] = -0.0
    bias[2] = +0.0
    non_padded = torch.tensor([4], device="cuda", dtype=torch.int32)

    got_w, got_i = coop_tc_moe_router(
        x_zero,
        w_zero,
        bias,
        9,
        scoring_func="sigmoid",
        num_fused_shared_experts=1,
        renormalize=True,
        routed_scaling_factor=2.0,
        apply_routed_scaling_factor_on_output=False,
        num_expert_group=1,
        topk_group=1,
        num_token_non_padded=non_padded,
    )
    # Active rows 0..3: expert 0 had NaN so lowest non-NaN ties [1..8] win, then shared 256.
    expected_ids = torch.tensor(
        [1, 2, 3, 4, 5, 6, 7, 8, 256], device="cuda", dtype=torch.int32
    )
    for r in range(4):
        assert torch.equal(got_i[r], expected_ids)
        torch.testing.assert_close(
            got_w[r, :8], torch.full((8,), 0.125, device="cuda"), atol=1e-6, rtol=1e-6
        )
        torch.testing.assert_close(
            got_w[r, 8], torch.tensor(0.5, device="cuda"), atol=1e-6, rtol=1e-6
        )
    # Padded rows 4..5: weights=0, ids=-1.
    assert (got_i[4:] == -1).all()
    assert (got_w[4:] == 0.0).all()


def test_strided_input_and_splitk_determinism():
    _require_coop_tc()
    g = torch.Generator(device="cuda").manual_seed(777)
    big = torch.randn((12, 1024 + 64), device="cuda", dtype=torch.bfloat16, generator=g)
    x_slice = big[:, :1024]  # non-contiguous row slice with stride(0) % 8 == 0
    assert not x_slice.is_contiguous()
    w = torch.randn((256, 1024), device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
    bias = torch.randn((256,), device="cuda", dtype=torch.float32, generator=g) * 0.05

    w1, i1 = coop_tc_moe_router(
        x_slice,
        w,
        bias,
        8,
        scoring_func="sigmoid",
        num_expert_group=8,
        topk_group=4,
        split_k_override=8,
    )
    w2, i2 = coop_tc_moe_router(
        x_slice,
        w,
        bias,
        8,
        scoring_func="sigmoid",
        num_expert_group=8,
        topk_group=4,
        split_k_override=8,
    )
    # Fixed-order split-K reduction must be bit-for-bit deterministic across runs.
    assert torch.equal(i1, i2)
    assert torch.equal(w1, w2)

    ref_w, ref_i = _reference_router(
        x_slice.contiguous(),
        w,
        bias,
        8,
        scoring_func="sigmoid",
        num_expert_group=8,
        topk_group=4,
    )
    _assert_router_match(w1, i1, ref_w, ref_i, min_id_match=0.995)


def test_tcgen05_vs_warp_mma_parity_when_sm100_family():
    _require_coop_tc()
    if not uses_tcgen05_tmem():
        pytest.skip("tcgen05 TMEM parity test only runs on SM100/SM103/SM107")
    g = torch.Generator(device="cuda").manual_seed(9001)
    x = torch.randn((19, 7168), device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
    w = torch.randn((256, 7168), device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
    bias = torch.randn((256,), device="cuda", dtype=torch.float32, generator=g) * 0.05

    tc_w, tc_i = coop_tc_moe_router(
        x,
        w,
        bias,
        8,
        scoring_func="sigmoid",
        num_expert_group=8,
        topk_group=4,
        force_warp_mma=False,
    )
    wm_w, wm_i = coop_tc_moe_router(
        x,
        w,
        bias,
        8,
        scoring_func="sigmoid",
        num_expert_group=8,
        topk_group=4,
        force_warp_mma=True,
    )
    _assert_router_match(tc_w, tc_i, wm_w, wm_i, min_id_match=0.995, atol_w=1e-4)


@pytest.mark.parametrize("num_tokens", [1, 8, 32, 128])
def test_cuda_graph_capture_and_multi_replay(num_tokens: int):
    _require_coop_tc()
    g_rng = torch.Generator(device="cuda").manual_seed(4200 + num_tokens)
    x_buf = (
        torch.randn(
            (num_tokens, 2048), device="cuda", dtype=torch.bfloat16, generator=g_rng
        )
        * 0.25
    )
    w = (
        torch.randn((256, 2048), device="cuda", dtype=torch.bfloat16, generator=g_rng)
        * 0.25
    )
    bias = (
        torch.randn((256,), device="cuda", dtype=torch.float32, generator=g_rng) * 0.05
    )

    # Warmup compile + workspace outside capture.
    _ = coop_tc_moe_router(
        x_buf,
        w,
        bias,
        8,
        scoring_func="sigmoid",
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=True,
        num_expert_group=8,
        topk_group=4,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cap_w, cap_i = coop_tc_moe_router(
            x_buf,
            w,
            bias,
            8,
            scoring_func="sigmoid",
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=True,
            num_expert_group=8,
            topk_group=4,
        )

    for step in range(4):
        new_x = (
            torch.randn(
                (num_tokens, 2048),
                device="cuda",
                dtype=torch.bfloat16,
                generator=g_rng,
            )
            * 0.25
        )
        x_buf.copy_(new_x)
        graph.replay()
        torch.cuda.synchronize()
        eager_w, eager_i = coop_tc_moe_router(
            new_x,
            w,
            bias,
            8,
            scoring_func="sigmoid",
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=True,
            num_expert_group=8,
            topk_group=4,
        )
        assert torch.equal(cap_i, eager_i), f"Replay {step} ID mismatch"
        torch.testing.assert_close(cap_w, eager_w, atol=0.0, rtol=0.0)


def test_env_and_coverage_fallbacks():
    assert envs.SGLANG_OPT_MOE_COOP_TC_ROUTER.default is False
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    x = torch.randn((4, 512), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((256, 512), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((256,), device="cuda", dtype=torch.float32)

    with envs.SGLANG_OPT_MOE_COOP_TC_ROUTER.override(False):
        assert not is_coop_tc_moe_router_available()
        assert try_coop_tc_moe_router(x, w, b, 8) is None

    # Unsupported dtype (FP32 weight), non-64-multiple hidden size, or unsupported E
    assert not coop_tc_moe_router_covered(x, w.float(), b, 8)
    assert not coop_tc_moe_router_covered(
        torch.randn((4, 500), device="cuda", dtype=torch.bfloat16),
        torch.randn((256, 500), device="cuda", dtype=torch.bfloat16),
        b,
        8,
    )
    assert not coop_tc_moe_router_covered(
        x, torch.randn((384, 512), device="cuda", dtype=torch.bfloat16), None, 8
    )
    assert not router_mod._coop_tc_router_disabled


def test_auto_router_max_tokens_policy(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(router_mod, "uses_tcgen05_tmem", lambda _dev=None: True)
    assert (
        router_mod.auto_coop_tc_router_max_tokens(
            num_experts=128, hidden_size=4096, scoring_func="softmax"
        )
        == 32
    )
    assert (
        router_mod.auto_coop_tc_router_max_tokens(
            num_experts=128, hidden_size=2048, scoring_func="sigmoid"
        )
        == 32
    )

    monkeypatch.setattr(router_mod, "uses_tcgen05_tmem", lambda _dev=None: False)
    assert (
        router_mod.auto_coop_tc_router_max_tokens(
            num_experts=128, hidden_size=4096, scoring_func="softmax"
        )
        == 4
    )
    assert (
        router_mod.auto_coop_tc_router_max_tokens(
            num_experts=512, hidden_size=4096, scoring_func="softmax"
        )
        == 2
    )
    assert (
        router_mod.auto_coop_tc_router_max_tokens(
            num_experts=128, hidden_size=2048, scoring_func="sigmoid"
        )
        == 4
    )
    assert router_mod.auto_coop_tc_router_max_tokens(
        num_experts=256, hidden_size=7168, scoring_func="sigmoid"
    ) in (0, 2)
    assert (
        router_mod.auto_coop_tc_router_max_tokens(
            num_experts=256, hidden_size=7168, scoring_func="unknown"
        )
        == 0
    )


def test_splitk_workspace_capture_isolation_and_multistream():
    _require_coop_tc()
    dev = torch.device("cuda")
    eager_p0, eager_c0 = router_mod._get_splitk_workspace(dev, 4, 8, 256)
    s_side = torch.cuda.Stream()
    with torch.cuda.stream(s_side):
        side_p, side_c = router_mod._get_splitk_workspace(dev, 4, 8, 256)
    assert side_p.data_ptr() != eager_p0.data_ptr()
    assert side_c.data_ptr() != eager_c0.data_ptr()

    # Capture AFTER eager warmup must still allocate isolated capture-pool buffers.
    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1):
        cap_p1, cap_c1 = router_mod._get_splitk_workspace(dev, 4, 8, 256)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        cap_p2, cap_c2 = router_mod._get_splitk_workspace(dev, 4, 8, 256)
    assert cap_p1.data_ptr() != eager_p0.data_ptr()
    assert cap_c1.data_ptr() != eager_c0.data_ptr()
    assert cap_p2.data_ptr() != eager_p0.data_ptr()
    assert cap_c2.data_ptr() != eager_c0.data_ptr()
