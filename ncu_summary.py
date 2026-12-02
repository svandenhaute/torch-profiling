"""One line per kernel from an ncu report: the op that launched it, time, measured DRAM traffic,
achieved bandwidth and tensor throughput, arithmetic intensity, and % of peak.

    python ncu_summary.py reports/prefill.ncu-rep

Needs a report collected with the full set (the ncu.sh default); missing metrics show as '-'.
Any metric name in the report can be pulled out the same way with action.metric_by_name(...);
list them with `ncu -i report.ncu-rep --page raw`.
"""
import os
import re
import sys

NCU_PYTHON = os.path.expanduser("~/opt/ncu/opt/nvidia/nsight-compute/2025.4.1/extras/python")
sys.path.append(NCU_PYTHON)
import ncu_report  # noqa: E402

TENSOR_OPS = "sm__ops_path_tensor_src_bf16_dst_fp32_sparsity_off.sum"


def metric(action, name: str) -> float | None:
    m = action.metric_by_name(name)
    return None if m is None else m.as_double()


def nvtx_ops(action) -> list[str]:
    """NVTX ranges open at launch, outermost first: [case, aten op, nested aten ops ...]."""
    state = action.nvtx_state()
    ranges = [r for d in state.domains() for r in state.domain_by_id(d).push_pop_ranges()]
    return [r.split(",")[0] for r in ranges]


def short_kernel_name(action) -> str:
    """Qualified function name without template arguments, return type or parameters."""
    name = action.name(ncu_report.IAction.NameBase_DEMANGLED)
    while "<" in name:
        stripped = re.sub(r"<[^<>]*>", "", name)
        if stripped == name:
            break
        name = stripped
    return name.split("(")[0].split()[-1]


def fmt(v: float | None, width: int = 9, digits: int = 1) -> str:
    return f"{'-':>{width}s}" if v is None else f"{v:{width}.{digits}f}"


def main():
    context = ncu_report.load_report(sys.argv[1])
    print(
        f"{'case':8s} {'op':13s} {'kernel':34s} {'us':>9s} {'DRAM MB':>9s} {'GB/s':>9s} "
        f"{'TFLOP/s':>9s} {'FLOP/B':>9s} {'DRAM %pk':>9s} {'SM %pk':>9s}"
    )
    total_us = 0.0
    for r in range(context.num_ranges()):
        profiled = context.range_by_idx(r)
        for a in range(profiled.num_actions()):
            action = profiled.action_by_idx(a)
            ops = nvtx_ops(action) + ["", ""]
            seconds = metric(action, "gpu__time_duration.sum") * 1e-9
            read, write = metric(action, "dram__bytes_read.sum"), metric(action, "dram__bytes_write.sum")
            dram_bytes = None if read is None or write is None else read + write
            flops = metric(action, TENSOR_OPS)
            print(
                f"{ops[0][:8]:8s} {ops[1][:13]:13s} {short_kernel_name(action)[-34:]:34s} "
                f"{fmt(seconds * 1e6)} "
                f"{fmt(dram_bytes and dram_bytes / 1e6)} "
                f"{fmt(dram_bytes and dram_bytes / seconds / 1e9, digits=0)} "
                f"{fmt(flops and flops / seconds / 1e12)} "
                f"{fmt(flops and dram_bytes and flops / dram_bytes, digits=0)} "
                f"{fmt(metric(action, 'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed'))} "
                f"{fmt(metric(action, 'sm__throughput.avg.pct_of_peak_sustained_elapsed'))}"
            )
            total_us += seconds * 1e6
    print(f"total kernel time: {total_us:.1f} us (under ncu's clock control, see ncu.sh)")
    print(f"TFLOP/s and FLOP/B count tensor-core bf16 ops only ({TENSOR_OPS}); '-' = none")


if __name__ == "__main__":
    main()
