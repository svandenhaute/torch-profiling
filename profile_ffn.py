import argparse
import statistics
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from ffn import MLP, make_batches


def bench(model, cases, iters: int = 50):
    """Median GPU time per call (CUDA events), with FLOP/s and bandwidth for the ideal
    byte count: every weight read once, x read once, y written once."""
    num_matmul_weights = sum(p.numel() for p in model.swiglu.parameters())
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"{'case':8s} {'median ms':>10s} {'TFLOP/s':>8s} {'GB/s*':>7s} {'FLOP/B*':>8s}")
    for name, x in cases.items():
        times = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            model(x)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        seconds = statistics.median(times) / 1e3
        flops = 2 * x.shape[0] * x.shape[1] * num_matmul_weights
        ideal_bytes = weight_bytes + 2 * x.numel() * x.element_size()
        print(
            f"{name:8s} {seconds * 1e3:10.3f} {flops / seconds / 1e12:8.1f} "
            f"{ideal_bytes / seconds / 1e9:7.0f} {flops / ideal_bytes:8.1f}"
        )
    print("* ideal bytes (weights + x + y once); measure the real DRAM traffic with ncu")


def print_tree(event, depth: int = 0):
    """One profiled op and, indented below it, every op it called."""
    label = "  " * depth + event.name
    print(
        f"{label[:48]:48s} {event.cpu_time_total:9.1f} {event.self_cpu_time_total:9.1f}"
        f" {event.device_time_total:9.1f}"
    )
    for child in event.cpu_children:
        print_tree(child, depth + 1)


def torch_profile(model, cases, trace_dir: Path):
    """Trace a single forward per case, after 2 profiler warm-up steps: its call tree,
    the same forward as a table sorted by GPU time, and a CPU+GPU timeline to open in
    https://ui.perfetto.dev."""
    for name, x in cases.items():
        torch.cuda.synchronize()  # warmup work must be finished before tracing starts
        activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
        profiler_schedule = schedule(wait=0, warmup=2, active=1, repeat=1)
        with profile(activities=activities, record_shapes=True, with_flops=True,
                     schedule=profiler_schedule) as prof:
            for _ in range(3):
                with record_function("forward"):
                    model(x)
                torch.cuda.synchronize()  # like a real decode step: wait for the token
                prof.step()
        forward = next(e for e in prof.events() if e.name == "forward" and e.cpu_children)
        print(f"\n=== {name}: call tree of the traced forward (us) ===")
        print(f"{'op':48s} {'CPU total':>9s} {'CPU self':>9s} {'GPU':>9s}")
        print_tree(forward)
        print(f"\n=== {name}: the same forward, grouped by op/kernel name ===")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
        prof.export_chrome_trace(str(trace_dir / f"{name}.json"))
        print(f"timeline: {trace_dir / f'{name}.json'}")


def ncu_target(model, cases):
    """One call per case inside cudaProfilerStart/Stop, which ncu.sh profiles.
    emit_nvtx wraps every aten op in an NVTX range, so ncu shows which op launched
    each kernel."""
    torch.cuda.profiler.start()
    with torch.autograd.profiler.emit_nvtx(record_shapes=True):
        for name, x in cases.items():
            with torch.cuda.nvtx.range(name):
                model(x)
    torch.cuda.profiler.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["bench", "torch", "ncu-target"])
    parser.add_argument("--case", choices=["decode", "prefill", "both"], default="both")
    parser.add_argument("--prefill-length", type=int, default=16384)
    parser.add_argument(
        "--compile",
        nargs="?",
        const="default",
        choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
        help="torch.compile the block with this mode (bare --compile: default)",
    )
    args = parser.parse_args()

    model = MLP().to(device="cuda", dtype=torch.bfloat16).eval()
    if args.compile:
        model = torch.compile(model, mode=args.compile)
    decode, prefill = make_batches(prefill_length=args.prefill_length)
    cases = {"decode": decode, "prefill": prefill}
    if args.case != "both":
        cases = {args.case: cases[args.case]}

    with torch.inference_mode():
        for x in cases.values():  # warm up (cuBLAS heuristics, compilation)
            for _ in range(3):
                model(x)
        if args.mode == "bench":
            bench(model, cases)
        elif args.mode == "torch":
            trace_dir = Path("traces") / f"{args.compile or 'eager'}_1pass"
            trace_dir.mkdir(parents=True, exist_ok=True)
            torch_profile(model, cases, trace_dir)
        else:
            ncu_target(model, cases)


if __name__ == "__main__":
    main()
