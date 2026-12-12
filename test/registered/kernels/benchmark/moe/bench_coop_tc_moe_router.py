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
"""Benchmark fused Tensor Core + ``cuda.coop.cutlass`` MoE router across BS 1..256.

Compares SGLang's 2-launch CUDA MoE router baseline (``tiny_gemm_bf16`` /
``linear_bf16_fp32`` + ``moe_route_warp`` / ``moe_fused_gate``) against the
1-launch fused ``coop_tc_moe_router`` (``tcgen05`` TMEM on SM100/SM103,
``warp.MmaF16BF16Op`` on SM80+/SM120/SM121+) under both CUDA Graph replay and
eager multi-layer execution.
"""

from __future__ import annotations

import argparse
import json
from typing import Callable, Dict, List, Optional, Tuple

import torch

from sglang.kernels.ops.moe.coop_tc_moe_router import (
    coop_tc_moe_router,
    is_coop_tc_moe_router_available,
    select_split_k,
    uses_tcgen05_tmem,
)


def _build_stock_baseline_fn(
    num_tokens: int,
    num_experts: int,
    hidden_size: int,
    topk: int,
    scoring_func: str,
    num_groups: int,
    topk_group: int,
    has_bias: bool,
) -> Tuple[
    str,
    Callable[
        [torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        Tuple[torch.Tensor, torch.Tensor],
    ],
]:
    """Construct SGLang's exact 2-launch CUDA router baseline (with graceful fallback
    when optional C++/JIT wheels are absent on a minimal test host)."""
    gemm_fn = None
    gemm_label = "torch.mm(fp32)"
    try:
        from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
        from sglang.kernels.ops.gemm.tiny_bf16 import (
            tiny_gemm_bf16,
            tiny_router_gemm_max_tokens,
        )

        max_tiny = tiny_router_gemm_max_tokens(
            num_experts=num_experts,
            hidden_size=hidden_size,
            weight_dtype=torch.bfloat16,
        )
        if num_tokens <= max_tiny:

            def _tiny(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                return tiny_gemm_bf16(x, w, out_dtype=torch.float32)

            # Probe once to verify sgl_kernel / JIT symbol availability.
            _x0 = torch.zeros(
                (num_tokens, hidden_size), device="cuda", dtype=torch.bfloat16
            )
            _w0 = torch.zeros(
                (num_experts, hidden_size), device="cuda", dtype=torch.bfloat16
            )
            _ = _tiny(_x0, _w0)
            gemm_fn = _tiny
            gemm_label = "tiny_gemm_bf16"
        else:
            _x0 = torch.zeros(
                (num_tokens, hidden_size), device="cuda", dtype=torch.bfloat16
            )
            _w0 = torch.zeros(
                (num_experts, hidden_size), device="cuda", dtype=torch.bfloat16
            )
            _ = linear_bf16_fp32(_x0, _w0)
            gemm_fn = linear_bf16_fp32
            gemm_label = "linear_bf16_fp32"
    except Exception:

        def _mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.mm(x, w.t(), out_dtype=torch.float32)

        gemm_fn = _mm
        gemm_label = "torch.mm(fp32)"

    route_fn = None
    route_label = None
    if scoring_func == "sigmoid" and num_groups > 1:
        try:
            from sglang.kernels.ops.moe.moe_route_warp import covered, moe_route_warp

            if covered(
                torch.float32,
                num_experts,
                topk,
                "sigmoid",
                0,
                num_groups,
                topk_group,
            ):
                _s0 = torch.zeros(
                    (num_tokens, num_experts), device="cuda", dtype=torch.float32
                )
                _b0 = (
                    torch.zeros((num_experts,), device="cuda", dtype=torch.float32)
                    if has_bias
                    else None
                )
                _ = moe_route_warp(
                    _s0,
                    _b0,
                    topk,
                    scoring_func="sigmoid",
                    renormalize=True,
                    routed_scaling_factor=2.5,
                    apply_routed_scaling_factor_on_output=True,
                    num_expert_group=num_groups,
                    topk_group=topk_group,
                )

                def _rw(logits: torch.Tensor, b: Optional[torch.Tensor]):
                    return moe_route_warp(
                        logits,
                        b,
                        topk,
                        scoring_func="sigmoid",
                        renormalize=True,
                        routed_scaling_factor=2.5,
                        apply_routed_scaling_factor_on_output=True,
                        num_expert_group=num_groups,
                        topk_group=topk_group,
                    )

                route_fn = _rw
                route_label = "moe_route_warp"
        except Exception:
            route_fn = None

    if route_fn is None:
        try:
            from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

            _s0 = torch.zeros(
                (num_tokens, num_experts), device="cuda", dtype=torch.float32
            )
            _b0 = (
                torch.zeros((num_experts,), device="cuda", dtype=torch.float32)
                if has_bias
                else None
            )
            _ = moe_fused_gate(
                _s0,
                _b0,
                topk,
                scoring_func=scoring_func,
                renormalize=True,
                routed_scaling_factor=2.5 if scoring_func == "sigmoid" else 1.0,
                apply_routed_scaling_factor_on_output=(scoring_func == "sigmoid"),
                num_expert_group=num_groups,
                topk_group=topk_group,
            )

            def _mfg(logits: torch.Tensor, b: Optional[torch.Tensor]):
                return moe_fused_gate(
                    logits,
                    b,
                    topk,
                    scoring_func=scoring_func,
                    renormalize=True,
                    routed_scaling_factor=2.5 if scoring_func == "sigmoid" else 1.0,
                    apply_routed_scaling_factor_on_output=(scoring_func == "sigmoid"),
                    num_expert_group=num_groups,
                    topk_group=topk_group,
                )

            route_fn = _mfg
            route_label = "moe_fused_gate(triton)"
        except Exception:

            def _torch_route(logits: torch.Tensor, b: Optional[torch.Tensor]):
                if scoring_func == "softmax":
                    vals, ids = torch.topk(logits, k=topk, dim=-1)
                    return torch.softmax(vals, dim=-1), ids.to(torch.int32)
                act = torch.sigmoid(logits)
                biased = act + b.unsqueeze(0) if b is not None else act
                if num_groups > 1:
                    epg = num_experts // num_groups
                    gv = biased.view(-1, num_groups, epg)
                    gs = torch.topk(gv, k=2, dim=-1).values.sum(dim=-1)
                    gi = torch.topk(gs, k=topk_group, dim=-1).indices
                    mask = torch.zeros_like(gs, dtype=torch.bool).scatter_(1, gi, True)
                    biased = biased.masked_fill(
                        ~mask.unsqueeze(-1).expand_as(gv).reshape_as(biased),
                        -float("inf"),
                    )
                _, ids = torch.topk(biased, k=topk, dim=-1)
                w = act.gather(1, ids)
                w = (w / w.sum(dim=-1, keepdim=True)) * 2.5
                return w, ids.to(torch.int32)

            route_fn = _torch_route
            route_label = "torch_topk_fallback"

    def _run_baseline(
        x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = gemm_fn(x, w)
        return route_fn(logits, b)

    return f"{gemm_label}+{route_label}", _run_baseline


def _measure_cuda_graph_us(
    fn: Callable[[], None],
    warmup: int = 25,
    iters: int = 200,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    ev_start.record()
    for _ in range(iters):
        g.replay()
    ev_end.record()
    torch.cuda.synchronize()
    return (ev_start.elapsed_time(ev_end) * 1000.0) / iters


def _measure_eager_us(
    fn: Callable[[], None],
    warmup: int = 20,
    iters: int = 100,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    ev_start.record()
    for _ in range(iters):
        fn()
    ev_end.record()
    torch.cuda.synchronize()
    return (ev_start.elapsed_time(ev_end) * 1000.0) / iters


def run_benchmark(
    batch_sizes: List[int],
    compare_warp_on_sm100: bool = True,
) -> Dict[str, object]:
    assert is_coop_tc_moe_router_available(), "cuda.coop.cutlass MoE router unavailable"
    dev_name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    is_tc05 = uses_tcgen05_tmem()
    tc_mode = "tcgen05_tmem" if is_tc05 else "warp_mma_f16bf16"

    configs = [
        {
            "name": "DeepSeek-V3/R1 (E=256, H=7168, G=8, TG=4, topk=8, 61L)",
            "num_experts": 256,
            "hidden_size": 7168,
            "topk": 8,
            "scoring_func": "sigmoid",
            "num_groups": 8,
            "topk_group": 4,
            "has_bias": True,
            "num_layers": 61,
        },
        {
            "name": "Qwen3-235B-A22B (E=128, H=4096, softmax, topk=8, 94L)",
            "num_experts": 128,
            "hidden_size": 4096,
            "topk": 8,
            "scoring_func": "softmax",
            "num_groups": 1,
            "topk_group": 1,
            "has_bias": False,
            "num_layers": 94,
        },
        {
            "name": "Qwen3.5-MoE (E=512, H=4096, softmax, topk=10, 64L)",
            "num_experts": 512,
            "hidden_size": 4096,
            "topk": 10,
            "scoring_func": "softmax",
            "num_groups": 1,
            "topk_group": 1,
            "has_bias": False,
            "num_layers": 64,
        },
    ]

    print(
        f"GPU: {dev_name} (SM {major}.{minor}, {num_sms} SMs) | "
        f"Tensor Core backend: {tc_mode}"
    )

    all_results: Dict[str, object] = {
        "gpu": dev_name,
        "sm": f"{major}.{minor}",
        "num_sms": num_sms,
        "tc_backend": tc_mode,
        "configs": [],
    }

    for cfg in configs:
        e = int(cfg["num_experts"])
        h = int(cfg["hidden_size"])
        topk = int(cfg["topk"])
        scoring = str(cfg["scoring_func"])
        ng = int(cfg["num_groups"])
        tg = int(cfg["topk_group"])
        has_bias = bool(cfg["has_bias"])
        n_layers = int(cfg["num_layers"])

        print(f"\n=== {cfg['name']} ===")
        header = (
            f"{'M':>4} | {'SK':>2} | {'Baseline (1L Graph)':>19} | "
            f"{'Coop TC (1L Graph)':>18} | {'Graph Speedup':>13} | "
            f"{f'{n_layers}L Step Saved':>15} | {'Eager Speedup':>13}"
        )
        if is_tc05 and compare_warp_on_sm100:
            header += f" | {'WarpMMA Graph':>13}"
        print(header)
        print("-" * len(header))

        g = torch.Generator(device="cuda").manual_seed(1234)
        w = torch.randn((e, h), device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
        bias = (
            torch.randn((e,), device="cuda", dtype=torch.float32, generator=g) * 0.05
            if has_bias
            else None
        )

        rows = []
        for m in batch_sizes:
            x = (
                torch.randn((m, h), device="cuda", dtype=torch.bfloat16, generator=g)
                * 0.2
            )
            sk = select_split_k(m, e, h, num_sms)
            base_label, base_fn = _build_stock_baseline_fn(
                m, e, h, topk, scoring, ng, tg, has_bias
            )

            def _run_base():
                base_fn(x, w, bias)

            def _run_coop():
                coop_tc_moe_router(
                    x,
                    w,
                    bias,
                    topk,
                    scoring_func=scoring,
                    renormalize=True,
                    routed_scaling_factor=2.5 if scoring == "sigmoid" else 1.0,
                    apply_routed_scaling_factor_on_output=(scoring == "sigmoid"),
                    num_expert_group=ng,
                    topk_group=tg,
                )

            base_graph_us = _measure_cuda_graph_us(_run_base)
            coop_graph_us = _measure_cuda_graph_us(_run_coop)
            base_eager_us = _measure_eager_us(_run_base)
            coop_eager_us = _measure_eager_us(_run_coop)

            graph_speedup = base_graph_us / coop_graph_us
            eager_speedup = base_eager_us / coop_eager_us
            saved_step_us = (base_graph_us - coop_graph_us) * n_layers

            warp_graph_us = None
            if is_tc05 and compare_warp_on_sm100:

                def _run_warp():
                    coop_tc_moe_router(
                        x,
                        w,
                        bias,
                        topk,
                        scoring_func=scoring,
                        renormalize=True,
                        routed_scaling_factor=2.5 if scoring == "sigmoid" else 1.0,
                        apply_routed_scaling_factor_on_output=(scoring == "sigmoid"),
                        num_expert_group=ng,
                        topk_group=tg,
                        force_warp_mma=True,
                    )

                warp_graph_us = _measure_cuda_graph_us(_run_warp)

            line = (
                f"{m:4d} | {sk:2d} | {base_graph_us:16.2f} us | "
                f"{coop_graph_us:15.2f} us | {graph_speedup:12.2f}x | "
                f"{saved_step_us:12.1f} us | {eager_speedup:12.2f}x"
            )
            if warp_graph_us is not None:
                line += f" | {warp_graph_us:10.2f} us"
            print(line)

            rows.append(
                {
                    "m": m,
                    "split_k": sk,
                    "baseline": base_label,
                    "base_graph_us": round(base_graph_us, 3),
                    "coop_graph_us": round(coop_graph_us, 3),
                    "graph_speedup": round(graph_speedup, 3),
                    "base_eager_us": round(base_eager_us, 3),
                    "coop_eager_us": round(coop_eager_us, 3),
                    "eager_speedup": round(eager_speedup, 3),
                    "step_saved_us": round(saved_step_us, 1),
                    "warp_mma_graph_us": (
                        round(warp_graph_us, 3) if warp_graph_us is not None else None
                    ),
                }
            )

        all_results["configs"].append({**cfg, "rows": rows})

    return all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default="1,2,4,8,16,32,64,128,256",
        help="Comma-separated token counts M to benchmark.",
    )
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()
    batch_sizes = [int(s) for s in args.batch_sizes.split(",") if s.strip()]
    res = run_benchmark(batch_sizes=batch_sizes)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
