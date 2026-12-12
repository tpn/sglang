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
"""Benchmark ``cuda.coop.cutlass`` fused EAGLE/MTP tree drafting & construction.

Measures individual kernel latencies, eager multi-step latency, and
CUDA-Graph-captured end-to-end speculative tree step latency across batch
sizes 1..256 against SGLang's stock PyTorch + C++ implementation.
"""

from __future__ import annotations

import argparse
from typing import Callable, Dict, List

import torch

from sglang.kernels.jit.benchmark.utils import DEFAULT_DEVICE, get_benchmark_range
from sglang.kernels.ops.speculative.coop_eagle_tree import is_coop_eagle_tree_available
from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.environ import envs
from sglang.srt.speculative.eagle_utils import (
    build_tree_kernel_efficient,
    organize_draft_results,
)
from sglang.srt.speculative.spec_utils import (
    _select_top_k_tokens_first,
    select_top_k_tokens,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=45, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)

BATCH_SIZE_RANGE = get_benchmark_range(
    full_range=[1, 2, 4, 8, 16, 32, 64, 128, 256],
    ci_range=[1, 8, 64, 256],
)


def _measure_cudagraph_us(
    fn: Callable[[], object],
    warmup: int = 100,
    iters: int = 500,
    inner_replays: int = 10,
) -> float:
    """Capture ``fn`` in a ``torch.cuda.CUDAGraph`` and return median latency in us."""
    for _ in range(15):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()

    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        for _ in range(inner_replays):
            graph.replay()
        ends[i].record()
    torch.cuda.synchronize()

    samples_us = sorted(
        (s.elapsed_time(e) * 1000.0) / inner_replays for s, e in zip(starts, ends)
    )
    return samples_us[len(samples_us) // 2]


def _measure_eager_us(
    fn: Callable[[], object],
    warmup: int = 30,
    iters: int = 200,
) -> float:
    """Measure eager dispatch + GPU execution latency in microseconds."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    samples_us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
    return samples_us[len(samples_us) // 2]


def _count_cuda_launches(fn: Callable[[], object]) -> int:
    """Count GPU kernel + memset launches emitted by one execution of ``fn``."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        fn()
        torch.cuda.synchronize()

    count = 0
    for evt in prof.events():
        if evt.device_type == torch.autograd.DeviceType.CUDA and evt.name not in (
            "cudaDeviceSynchronize",
        ):
            count += 1
    return count


def _make_step_inputs(
    bs: int,
    topk: int,
    steps: int,
    num_verify_tokens: int,
    hidden_dim: int,
    seq_len: int,
    max_bs: int,
    max_kv_len: int,
    mask_mode: TreeMaskMode,
) -> Dict[str, object]:
    device = torch.device(DEFAULT_DEVICE)
    g = torch.Generator(device=device).manual_seed(42 + bs)

    p0 = torch.sort(
        torch.rand((bs, topk), dtype=torch.float32, device=device, generator=g),
        dim=-1,
        descending=True,
    ).values
    idx0 = torch.randint(
        0, 65536, (bs, topk), dtype=torch.int64, device=device, generator=g
    )
    h0 = torch.randn((bs, hidden_dim), dtype=torch.bfloat16, device=device, generator=g)
    step_tp = [
        torch.sort(
            torch.rand(
                (bs * topk, topk), dtype=torch.float32, device=device, generator=g
            ),
            dim=-1,
            descending=True,
        ).values
        for _ in range(steps - 1)
    ]
    step_ti = [
        torch.randint(
            0, 65536, (bs * topk, topk), dtype=torch.int64, device=device, generator=g
        )
        for _ in range(steps - 1)
    ]
    bonus = torch.randint(
        0, 65536, (bs,), dtype=torch.int32, device=device, generator=g
    )
    seq_lens = torch.full((bs,), seq_len, dtype=torch.int64, device=device)

    if mask_mode == TreeMaskMode.FULL_MASK:
        # Mirrors VerifyMask preallocation for captured max_bs and max_kv_len.
        mask_cap = max_bs * num_verify_tokens * (max_kv_len + num_verify_tokens)
        tree_mask_buf = torch.zeros((mask_cap,), dtype=torch.bool, device=device)
    elif mask_mode == TreeMaskMode.QLEN_ONLY:
        mask_cap = max_bs * num_verify_tokens * num_verify_tokens
        tree_mask_buf = torch.zeros((mask_cap,), dtype=torch.bool, device=device)
    else:
        tree_mask_buf = torch.zeros(
            (max_bs * num_verify_tokens,), dtype=torch.uint32, device=device
        )

    # Pre-materialize intermediate inputs for isolated per-kernel microbenchmarks.
    with envs.SGLANG_OPT_SPEC_COOP_EAGLE_TREE.override(False):
        _, h_step0, scores0, info0 = _select_top_k_tokens_first(p0, idx0, h0, topk)
        s_list = [info0[0]]
        t_list = [info0[1]]
        p_list = [info0[2]]
        h_cur, sc_cur = h_step0, scores0
        for s in range(1, steps):
            _, h_cur, sc_cur, info_s = select_top_k_tokens(
                s, step_tp[s - 1], step_ti[s - 1], h_cur, sc_cur, topk
            )
            s_list.append(info_s[0])
            t_list.append(info_s[1])
            p_list.append(info_s[2])
        org_parents, org_top_idx, org_draft_tok = organize_draft_results(
            s_list, t_list, p_list, num_verify_tokens
        )

    return {
        "p0": p0,
        "idx0": idx0,
        "h0": h0,
        "h_step0": h_step0,
        "scores0": scores0,
        "step_tp": step_tp,
        "step_ti": step_ti,
        "bonus": bonus,
        "seq_lens": seq_lens,
        "tree_mask_buf": tree_mask_buf,
        "s_list": s_list,
        "t_list": t_list,
        "p_list": p_list,
        "org_parents": org_parents,
        "org_top_idx": org_top_idx,
        "org_draft_tok": org_draft_tok,
    }


def run_suite(
    topk: int = 8,
    steps: int = 5,
    num_verify_tokens: int = 64,
    hidden_dim: int = 4096,
    seq_len: int = 2048,
    max_kv_len: int = 4096,
    mask_mode: TreeMaskMode = TreeMaskMode.QLEN_ONLY,
    fill_prefix_mask: bool = True,
    batch_sizes: List[int] | None = None,
) -> List[Dict[str, float]]:
    if not is_coop_eagle_tree_available():
        raise RuntimeError(
            "cuda.coop.cutlass EAGLE fast path is not active in this environment"
        )

    bs_list = batch_sizes or BATCH_SIZE_RANGE
    max_bs = max(bs_list)
    gpu_name = torch.cuda.get_device_name(0)
    print(
        f"\n=== EAGLE/MTP Tree Speculative Decoding Benchmark on {gpu_name} ===\n"
        f"Config: topk={topk}, steps={steps}, num_verify_tokens={num_verify_tokens}, "
        f"hidden_dim={hidden_dim} (bf16), seq_len={seq_len}, "
        f"mask_mode={mask_mode.name}, fill_prefix_mask={fill_prefix_mask}"
    )

    rows: List[Dict[str, float]] = []
    header = (
        f"{'BS':>4} | {'SelLater Stock':>14} {'Coop':>9} {'Spdup':>7} | "
        f"{'Organize Stock':>14} {'Coop':>9} {'Spdup':>7} | "
        f"{'BuildTree Stock':>15} {'Coop':>9} {'Spdup':>7} | "
        f"{'GraphStep Stock':>15} {'Coop':>9} {'Spdup':>7} | "
        f"{'EagerStep Stock':>15} {'Coop':>9} {'Spdup':>7}"
    )
    print(header)
    print("-" * len(header))

    for bs in bs_list:
        data = _make_step_inputs(
            bs=bs,
            topk=topk,
            steps=steps,
            num_verify_tokens=num_verify_tokens,
            hidden_dim=hidden_dim,
            seq_len=seq_len,
            max_bs=max_bs,
            max_kv_len=max_kv_len,
            mask_mode=mask_mode,
        )

        def _select_fn():
            return select_top_k_tokens(
                1,
                data["step_tp"][0],
                data["step_ti"][0],
                data["h_step0"],
                data["scores0"],
                topk,
            )

        def _organize_fn():
            return organize_draft_results(
                data["s_list"],
                data["t_list"],
                data["p_list"],
                num_verify_tokens,
            )

        def _build_tree_fn():
            return build_tree_kernel_efficient(
                bonus_tokens=data["bonus"],
                parent_list=data["org_parents"],
                top_scores_index=data["org_top_idx"],
                draft_tokens=data["org_draft_tok"],
                seq_lens=data["seq_lens"],
                seq_lens_sum=bs * seq_len,
                topk=topk,
                spec_steps=steps,
                num_verify_tokens=num_verify_tokens,
                tree_mask_mode=mask_mode,
                tree_mask_buf=data["tree_mask_buf"],
                fill_prefix_mask=fill_prefix_mask,
            )

        def _full_step_fn():
            _, h, sc, info = _select_top_k_tokens_first(
                data["p0"], data["idx0"], data["h0"], topk
            )
            s_l = [info[0]]
            t_l = [info[1]]
            p_l = [info[2]]
            for s in range(1, steps):
                _, h, sc, info = select_top_k_tokens(
                    s,
                    data["step_tp"][s - 1],
                    data["step_ti"][s - 1],
                    h,
                    sc,
                    topk,
                )
                s_l.append(info[0])
                t_l.append(info[1])
                p_l.append(info[2])
            par, top_idx, d_tok = organize_draft_results(
                s_l, t_l, p_l, num_verify_tokens
            )
            return build_tree_kernel_efficient(
                bonus_tokens=data["bonus"],
                parent_list=par,
                top_scores_index=top_idx,
                draft_tokens=d_tok,
                seq_lens=data["seq_lens"],
                seq_lens_sum=bs * seq_len,
                topk=topk,
                spec_steps=steps,
                num_verify_tokens=num_verify_tokens,
                tree_mask_mode=mask_mode,
                tree_mask_buf=data["tree_mask_buf"],
                fill_prefix_mask=fill_prefix_mask,
            )

        with envs.SGLANG_OPT_SPEC_COOP_EAGLE_TREE.override(False):
            sel_stock = _measure_cudagraph_us(_select_fn)
            org_stock = _measure_cudagraph_us(_organize_fn)
            bt_stock = _measure_cudagraph_us(_build_tree_fn)
            step_graph_stock = _measure_cudagraph_us(_full_step_fn)
            step_eager_stock = _measure_eager_us(_full_step_fn)
            if bs == bs_list[0]:
                launches_stock = _count_cuda_launches(_full_step_fn)
            else:
                launches_stock = rows[0]["launches_stock"]

        with envs.SGLANG_OPT_SPEC_COOP_EAGLE_TREE.override(True):
            sel_coop = _measure_cudagraph_us(_select_fn)
            org_coop = _measure_cudagraph_us(_organize_fn)
            bt_coop = _measure_cudagraph_us(_build_tree_fn)
            step_graph_coop = _measure_cudagraph_us(_full_step_fn)
            step_eager_coop = _measure_eager_us(_full_step_fn)
            if bs == bs_list[0]:
                launches_coop = _count_cuda_launches(_full_step_fn)
            else:
                launches_coop = rows[0]["launches_coop"]

        row = {
            "bs": bs,
            "sel_stock_us": sel_stock,
            "sel_coop_us": sel_coop,
            "sel_speedup": sel_stock / sel_coop,
            "org_stock_us": org_stock,
            "org_coop_us": org_coop,
            "org_speedup": org_stock / org_coop,
            "bt_stock_us": bt_stock,
            "bt_coop_us": bt_coop,
            "bt_speedup": bt_stock / bt_coop,
            "step_graph_stock_us": step_graph_stock,
            "step_graph_coop_us": step_graph_coop,
            "step_graph_speedup": step_graph_stock / step_graph_coop,
            "step_eager_stock_us": step_eager_stock,
            "step_eager_coop_us": step_eager_coop,
            "step_eager_speedup": step_eager_stock / step_eager_coop,
            "launches_stock": launches_stock,
            "launches_coop": launches_coop,
        }
        rows.append(row)
        print(
            f"{bs:>4d} | "
            f"{sel_stock:>11.2f} us {sel_coop:>6.2f} us {row['sel_speedup']:>6.2f}x | "
            f"{org_stock:>11.2f} us {org_coop:>6.2f} us {row['org_speedup']:>6.2f}x | "
            f"{bt_stock:>12.2f} us {bt_coop:>6.2f} us {row['bt_speedup']:>6.2f}x | "
            f"{step_graph_stock:>12.2f} us {step_graph_coop:>6.2f} us {row['step_graph_speedup']:>6.2f}x | "
            f"{step_eager_stock:>12.2f} us {step_eager_coop:>6.2f} us {row['step_eager_speedup']:>6.2f}x"
        )
        data.clear()
        torch.cuda.empty_cache()

    print(
        f"GPU launches per {steps}-step tree round: "
        f"Stock={int(rows[0]['launches_stock'])} -> Coop={int(rows[0]['launches_coop'])}"
    )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["qlen_only", "full_mask", "wide", "all"],
        default="all",
    )
    args = parser.parse_args()

    if args.mode in ("qlen_only", "all"):
        run_suite(
            topk=8,
            steps=5,
            num_verify_tokens=64,
            hidden_dim=4096,
            seq_len=2048,
            mask_mode=TreeMaskMode.QLEN_ONLY,
            fill_prefix_mask=False,
        )
    if args.mode in ("full_mask", "all"):
        run_suite(
            topk=8,
            steps=5,
            num_verify_tokens=64,
            hidden_dim=4096,
            seq_len=2048,
            max_kv_len=4096,
            mask_mode=TreeMaskMode.FULL_MASK,
            fill_prefix_mask=True,
        )
    if args.mode in ("wide", "all"):
        run_suite(
            topk=10,
            steps=6,
            num_verify_tokens=60,
            hidden_dim=4096,
            seq_len=2048,
            mask_mode=TreeMaskMode.QLEN_ONLY,
            fill_prefix_mask=False,
        )


if __name__ == "__main__":
    main()
