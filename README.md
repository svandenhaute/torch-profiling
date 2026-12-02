# FFN block profiling

`ffn.py`: `y = x + SwiGLU(RMSNorm(x))`, Llama 4 Maverick dense-FFN sizes (5120 -> 16384), bf16.
Two inputs: decode `(1, 1, 5120)` and prefill `(1, 16384, 5120)`.

The tiers below go from cheapest/coarsest to most expensive/most detailed.

## Tier 1: wall-clock timing (`bench`)
```
python profile_ffn.py bench [--case decode|prefill|both] [--compile [MODE]] [--prefill-length N]
```
Times the whole block with CUDA events (median of 50 calls, after warm-up). It prints achieved TFLOP/s
and GB/s, using the *ideal* byte count (weights + x + y, each read or written once). This is the
number you are trying to improve; the other tiers explain it.

## Tier 2: torch.profiler (`torch`)
```
python profile_ffn.py torch [--case ...] [--compile [MODE]]
```
Uses CUPTI (CUDA's profiling interface), with low overhead. It prints a table of aten ops and the
kernels they launch (GPU time, call count, FLOPs for matmuls), and writes `trace_<case>.json`, a
CPU+GPU timeline. Open it at https://ui.perfetto.dev. The timeline shows gaps between kernels, launch
overhead and CPU-side time. This matters most for decode, where each kernel takes only microseconds.

## Tier 3: Nsight Systems (`nsys`)
A system-wide timeline (CPU threads, CUDA API calls, kernels, memcpys, NVTX). It overlaps with tier 2
and adds OS/driver-level detail. **Not installed here**; tier 2 covers most of what it shows for a
single block.

## Tier 4: Nsight Compute (`ncu`): hardware counters per kernel
```
./ncu.sh decode                  # -> reports/decode.ncu-rep   (~30 s)
./ncu.sh prefill                 # -> reports/prefill.ncu-rep  (~50 s)
./ncu.sh prefill --compile       # args after the case go to profile_ffn.py
SET=basic ./ncu.sh prefill       # fewer sections, faster
CLOCKS=none ./ncu.sh prefill     # keep boost clocks
```
ncu replays each kernel many times (one pass per group of counters), so the times it reports are
not the real end-to-end times. By default it also locks the GPU to its base clock, so kernel
durations come out longer than in `bench`. Use it for *what* each kernel does, and use tiers 1 and 2 for *how long*.

`profile_ffn.py ncu-target` warms up outside the profiled region, then runs one call per case
inside `cudaProfilerStart/Stop`, with every aten op wrapped in an NVTX range. Each kernel in the
report is therefore labelled with the op that launched it (`aten::linear`, `aten::silu`, ...).

Reading a report:
- **Summary per kernel** (time, measured DRAM MB, GB/s, tensor TFLOP/s, FLOP/B, % of peak DRAM and SM):
  `python ncu_summary.py reports/prefill.ncu-rep`
- **GUI** (roofline chart, memory-hierarchy diagram with traffic through L1/L2/DRAM, warp-stall
  reasons, occupancy, source/SASS view): `~/opt/ncu/opt/nvidia/nsight-compute/2025.4.1/ncu-ui reports/prefill.ncu-rep`
- **CLI**, same sections as text: `ncu -i reports/prefill.ncu-rep --page details`
  (`--section SpeedOfLight`, `--section MemoryWorkloadAnalysis`, `--print-nvtx-rename kernel`, ...)
- **Every raw counter** as CSV: `ncu -i reports/prefill.ncu-rep --page raw --csv`
  (or `--metrics dram__bytes_read.sum,...` to select some)
- **Python**: `ncu_summary.py` shows how to use `ncu_report` (`load_report` -> ranges -> actions ->
  `metric_by_name`) to compute anything else.

Counters used in the summary:

| quantity | counter |
|---|---|
| kernel time | `gpu__time_duration.sum` |
| DRAM traffic | `dram__bytes_read.sum`, `dram__bytes_write.sum` |
| % of peak DRAM bandwidth | `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` |
| % of peak SM throughput (busiest SM unit) | `sm__throughput.avg.pct_of_peak_sustained_elapsed` |
| tensor-core FLOPs (bf16 in, fp32 accumulate) | `sm__ops_path_tensor_src_bf16_dst_fp32_sparsity_off.sum` |

Checked: the tensor counter for one prefill GEMM equals 2·16384·5120·16384 = 2.75e12, so it counts
FLOPs (an FMA counts as 2).

Other useful ncu flags: `-k regex:gemm` (only matching kernels), `-c N` (first N kernels),
`--section <name>` (`ncu --list-sections` lists them), `--import-source yes` (needs `-lineinfo`; only
works for kernels you compile yourself, e.g. Triton from `--compile`).
