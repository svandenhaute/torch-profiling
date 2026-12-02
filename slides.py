"""Profiling, rooflines and kernel fusion, on one SwiGLU feed-forward block (ffn.py).

    llandau play slides.py
    llandau png slides.py preview
"""
from dataclasses import replace

import numpy as np

from llandau import *

# the actuator deck's colours and type scale
THEME = replace(LIGHT, title=38, body=24, small=20, label=20)
GREY = "#666666"
NORM = "#E8590C"  # RMSNorm's weight
UP_PROJ = "#1F6FD1"  # the two up projections, gate and up
DOWN_PROJ = "#2F6F6D"  # the down projection
ACT_FILL, ACT_EDGE = "#ECECEC", "#9A9A9A"  # activations


MODEL_DIM, HIDDEN_DIM = 5120, 16384  # ffn.py: Llama 4 Maverick's dense FFN


class SwiGLUBlock(Deck):
    """The FFN block of ffn.py drawn left to right, x -> RMSNorm -> gate and up projections (SiLU on the gate)
    -> elementwise product -> down projection -> y, all to scale: features down, tokens across. Every weight is a
    filled rectangle as nn.Linear stores it, W = [out, in] (gate and up tall, down flat), and multiplies the
    activation to its right as W x^T, so its width matches that activation's height. Activations x^T = [features, T]
    are grey. RMSNorm's weight [5120] is a column scaling every token's features: a thin vertical bar.
    Steps: decode (T = 1, drawn as a thin column so it shows); prefill (T = 16384, ffn.py's prefill_length): the
    activations' labels go at once, the activations widen and everything moves apart (0.3 s), then the new labels
    fade in."""

    theme = THEME
    SCALE = 0.115 / 1024  # frame units per feature or token
    DECODE, PREFILL = 1, 16384  # tokens: ffn.py's make_batches
    MIN_WIDTH = 0.05  # one token is drawn this wide (to scale it would be 0.0001)
    NORM_WIDTH = 0.05  # RMSNorm's weight: one column
    GAP = 0.45  # between consecutive pieces, for the arrows
    STACK_GAP = 0.35  # between the gate and up projections
    BRANCH = 0.3  # extra room between the norm and the branch
    STROKE = 2.5

    def rect(self, width, height, fill, edge=None, center=ORIGIN):
        return Rectangle(width=width, height=height, fill_color=fill, fill_opacity=1, stroke_width=1 if edge else 0,
                         color=edge or fill).move_to(center)

    def arrow(self, start, end, gap=0.06):
        """An arrow from start to end, gap short of both ends (gap=0 at the start: the leg of an elbow)."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        u = (end - start) / np.linalg.norm(end - start)
        return Arrow(start + gap * u, end - 0.06 * u, buff=0, stroke_width=self.STROKE, tip_length=0.13, color=BLACK,
                     max_tip_length_to_length_ratio=0.5)

    def elbow(self, *points):
        """Straight lines through points, with an arrow on the last leg."""
        lines = VGroup(*(Line(a, b, stroke_width=self.STROKE, color=BLACK) for a, b in zip(points[:-2], points[1:-1])))
        return VGroup(*lines, self.arrow(points[-2], points[-1], gap=0))

    def label(self, name, shape, color, mobject, direction):
        """A name over a grey shape, beside a rectangle."""
        lines = VGroup(typst(name, size=SMALL, color=color), text(shape, size=SMALL - 4, color=GREY))
        lines.arrange(DOWN, buff=0.05)
        return lines.next_to(mobject, direction, buff=0.12)

    def layout(self, tokens):
        """The whole drawing for this many tokens: (the parts that move or grow, in a fixed order; the activations'
        labels, which are swapped rather than moved)."""
        d, h, s = MODEL_DIM, HIDDEN_DIM, self.SCALE
        tw = max(tokens * s, self.MIN_WIDTH)  # an activation's width
        y = R.body.center[1] + 0.1  # the drawing's axis
        half = (h * s + self.STACK_GAP) / 2  # the gate and up projections' centres, above and below it
        silu = text("SiLU", size=SMALL - 2, color=BLACK)
        silu = VGroup(SurroundingRectangle(silu, buff=0.08, color=BLACK, stroke_width=1.5, corner_radius=0.05), silu)

        # widths from left to right (the branch after the norm takes a gap of its own, wider: RMSNorm's label sits
        # above the norm, clear of the branch), to centre the whole row
        pieces = [tw, self.NORM_WIDTH, self.BRANCH, d * s, silu.width, 0.4, tw, h * s, tw]
        x = -(sum(pieces) + self.GAP * (len(pieces) - 1)) / 2

        def advance(width):
            nonlocal x
            centre = x + width / 2
            x += width + self.GAP
            return centre

        inputs = self.rect(tw, d * s, ACT_FILL, ACT_EDGE, [advance(tw), y, 0])
        norm = self.rect(self.NORM_WIDTH, d * s, NORM, center=[advance(self.NORM_WIDTH), y, 0])
        branch = advance(self.BRANCH) + self.BRANCH / 2  # at the right end of its room
        cx = advance(d * s)
        gate = self.rect(d * s, h * s, UP_PROJ, center=[cx, y + half, 0])
        up = self.rect(d * s, h * s, UP_PROJ, center=[cx, y - half, 0])
        silu.move_to([advance(silu.width), gate.get_y(), 0])
        prod = Circle(radius=0.2, color=BLACK, stroke_width=self.STROKE).move_to([advance(0.4), y, 0])
        times = typst("$dot.o$", size=THEME.body).move_to(prod)
        hidden = self.rect(tw, h * s, ACT_FILL, ACT_EDGE, [advance(tw), y, 0])
        down = self.rect(h * s, d * s, DOWN_PROJ, center=[advance(h * s), y, 0])
        outputs = self.rect(tw, d * s, ACT_FILL, ACT_EDGE, [advance(tw), y, 0])

        weight_labels = VGroup(
            self.label("RMSNorm", f"[{d}]", NORM, norm, UP),
            self.label('$W_"gate"$', f"[{h}, {d}]", UP_PROJ, gate, UP),
            self.label('$W_"up"$', f"[{h}, {d}]", UP_PROJ, up, DOWN),
            self.label('$W_"down"$', f"[{d}, {h}]", DOWN_PROJ, down, DOWN),
        )
        px = prod.get_x()
        arrows = VGroup(
            self.arrow(inputs.get_right(), norm.get_left()),
            Line(norm.get_right(), [branch, y, 0], stroke_width=self.STROKE, color=BLACK),
            self.elbow([branch, y, 0], [branch, gate.get_y(), 0], gate.get_left()),
            self.elbow([branch, y, 0], [branch, up.get_y(), 0], up.get_left()),
            self.arrow(gate.get_right(), silu.get_left()),
            self.elbow(silu.get_right(), [px, gate.get_y(), 0], prod.get_top()),
            self.elbow(up.get_right(), [px, up.get_y(), 0], prod.get_bottom()),
            self.arrow(prod.get_right(), hidden.get_left()),
            self.arrow(hidden.get_right(), down.get_left()),
            self.arrow(down.get_right(), outputs.get_left()),
        )
        parts = [inputs, norm, gate, up, silu, prod, times, hidden, down, outputs, *weight_labels, *arrows]

        act_labels = VGroup()
        for rect, name, rows in ((inputs, "$x^top$", d), (hidden, None, h), (outputs, "$y^top$", d)):
            shape = text(f"[{rows}, {tokens}]", size=SMALL - 4, color=GREY)
            lines = VGroup(typst(name, size=SMALL), shape).arrange(DOWN, buff=0.05) if name else VGroup(shape)
            act_labels.add(lines.next_to(rect, DOWN, buff=0.12))
        stage = "decode" if tokens == 1 else "prefill"
        tag = typst(f'#"{stage}:" $T = {tokens}$', size=SMALL, color=BLACK)
        act_labels.add(tag.move_to([R.body.x0 + 0.2, R.body.y1 - 0.2, 0], aligned_edge=UL))
        return parts, act_labels

    def construct(self):
        self.title("SwiGLU feed-forward block")
        d, h = MODEL_DIM, HIDDEN_DIM
        params = 3 * d * h + d
        spec = text(f"Llama 4 Maverick, dense FFN: {params / 1e6:.0f}M weights, {2 * params / 1e6:.0f} MB in bf16",
                    size=0.75 * SMALL, color=GREY)
        self.reveal(spec.move_to(R.title.point(RIGHT), aligned_edge=RIGHT), pause=False)

        parts, labels = self.layout(self.DECODE)
        grown, grown_labels = self.layout(self.PREFILL)
        self.reveal(*parts, labels)
        # the decode labels go at once; the activations widen and everything moves apart; the prefill labels fade in
        self.remove(labels)
        self.play(Succession(AnimationGroup(*(Transform(p, g) for p, g in zip(parts, grown)), run_time=0.3),
                             FadeIn(grown_labels, run_time=0.3)))


class SwiGLUCode(Deck):
    """The three forwards of ffn.py, top-down and simplified for reading: MLP (the block with its residual), SwiGLU,
    RMSNorm (in fp32, back to x's dtype before its weight). No inits: W_gate, W_up, W_down (ffn.py's gate_proj,
    up_proj, down_proj, renamed to match slide 1) are nn.Linear without bias."""

    theme = THEME
    CLASSES = ("""\
class MLP(nn.Module):
    def forward(self, x):
        return x + self.swiglu(self.norm(x))""", """\
class SwiGLU(nn.Module):
    def forward(self, x):
        gate = F.silu(self.W_gate(x))
        up = self.W_up(x)
        return self.W_down(gate * up)""", """\
class RMSNorm(nn.Module):
    def forward(self, x):
        x_fp32 = x.float()
        normalized = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + eps)
        return self.weight * normalized.type_as(x)""")
    # the calls into the two submodules, in bold (whole words: not normalized)
    BOLD = '#show regex("\\b(swiglu|norm)\\b"): set text(weight: "bold")\n'

    def code(self, source):
        return typst('#set text(font: "DejaVu Sans Mono")\n#set par(leading: 0.5em)\n' + self.BOLD
                     + "```python\n" + source + "\n```", size=21)

    def construct(self):
        self.title("SwiGLU in PyTorch")
        blocks = VGroup(*(self.code(c) for c in self.CLASSES))
        blocks.arrange(DOWN, aligned_edge=LEFT, buff=0.42).move_to(R.body.center)
        # top-down: the block first, then the two modules it calls
        for block in blocks:
            self.reveal(block, anim=FadeIn)

class TorchVsNcu(Deck):
    """torch.profiler against Nsight Compute, as a table: what each answers, how it measures, what it shows. One
    step."""

    theme = THEME
    TORCH, NCU = "#1F6FD1", "#76B900"  # PyTorch-ish blue, NVIDIA green
    ROWS = [
        ("question", "where does the time go?", "why is this kernel slow?"),
        ("how", "CUPTI traces every op and kernel, run once",
         "replays each kernel many times, reading hardware counters"),
        ("shows", "op tree, kernel table, CPU + GPU timeline",
         "DRAM bytes, FLOPs, % of peak, roofline, stalls, occupancy"),
    ]

    def construct(self):
        self.title("torch.profiler vs Nsight Compute")
        cells = [f'text(fill: rgb("{self.TORCH}"), weight: "bold")[torch.profiler]',
                 f'text(fill: rgb("{self.NCU}"), weight: "bold")[Nsight Compute (ncu)]']
        cells = ["[]", *(f"[#{c}]" for c in cells)]
        for name, torch, ncu in self.ROWS:
            cells += [f'[#text(fill: rgb("{GREY}"))[{name}]]', f"[{torch}]", f"[{ncu}]"]
        grid = typst("#grid(columns: (auto, 19em, 19em), column-gutter: 1.5em, row-gutter: 0.9em, "
                     "stroke: (x, y) => if y == 0 and x > 0 { (bottom: 0.5pt + gray) }, inset: (y: 0.15em), "
                     + ", ".join(cells) + ")", size=SMALL - 2)
        grid.move_to(R.body.center)
        self.reveal(grid, anim=FadeIn)


class Aten(Deck):
    """A screenshot of PyTorch's C++ docs, "ATen: Tensor Library": the aten:: ops in the traces that follow come
    from ATen. One step."""

    theme = THEME

    def construct(self):
        self.title("ATen: PyTorch's tensor library")
        self.reveal(image("images/aten.png", R.body, fit="contain"), anim=FadeIn)


class DecodeTrace(Deck):
    """torch.profiler's trace of one eager decode forward (profile_ffn.py torch --case decode, the traced step after
    two warm-up steps): CPU ops and launches on the host, the kernels on the GPU's stream. Zoomable in the player."""

    theme = THEME

    def construct(self):
        self.title("torch profiler trace: 1 token, eager")
        self.trace("traces/eager_1pass/decode.json", R.body)


class TorchCompile(Deck):
    """What torch.compile does, in two lines (Dynamo, Inductor), then its modes as a table: what each adds and what
    that does for one token. One step."""

    theme = THEME
    STAGES = [
        ("Dynamo", "traces Python's forward into a graph of aten ops"),
        ("Inductor", "fuses elementwise ops and reductions into Triton kernels; matmuls stay cuBLAS"),
    ]
    MODES = [
        ("default", "fusion", "14 kernels → 6, each still launched from the CPU"),
        ("reduce-overhead", r"\+ CUDA graphs", "one launch replays the whole forward (fixed shapes)"),
        ("max-autotune", r"\+ autotuning", "Triton vs cuBLAS per shape, epilogue fusion; slow compile"),
    ]

    def construct(self):
        self.title("What torch.compile does")
        stages = [cell for name, what in self.STAGES for cell in (f"[*{name}*]", f"[{what}]")]
        header = [f'[#text(fill: rgb("{GREY}"))[{h}]]' for h in ("mode", "adds", "1 token")]
        modes = [cell for mode, adds, effect in self.MODES for cell in (f"[`{mode}`]", f"[{adds}]", f"[{effect}]")]
        block = typst(
            "#stack(spacing: 2em, "
            "grid(columns: (auto, auto), column-gutter: 1.2em, row-gutter: 0.7em, " + ", ".join(stages) + "), "
            "grid(columns: (auto, auto, 24em), column-gutter: 1.5em, row-gutter: 0.9em, "
            "stroke: (x, y) => if y == 0 { (bottom: 0.5pt + gray) }, inset: (y: 0.15em), "
            + ", ".join(header + modes) + "))", size=SMALL - 2)
        block.move_to(R.body.center)
        self.reveal(block, anim=FadeIn)


class DecodeTraceCompiled(Deck):
    """The same trace with the block under torch.compile (profile_ffn.py torch --case decode --compile MODE), one slide
    per mode: Inductor's generated Triton kernels and the three cuBLAS GEMVs; with CUDA graphs (reduce-overhead,
    max-autotune), one graph launch replays the kernels."""

    theme = THEME
    MODE = "default"

    def construct(self):
        mode = "" if self.MODE == "default" else f'(mode="{self.MODE}")'
        self.title(f"torch profiler trace: 1 token, torch.compile{mode}")
        self.trace(f"traces/{self.MODE}_1pass/decode.json", R.body)


class DecodeTraceReduceOverhead(DecodeTraceCompiled):
    MODE = "reduce-overhead"


class DecodeTraceMaxAutotune(DecodeTraceCompiled):
    MODE = "max-autotune"


class PrefillTrace(Deck):
    """torch.profiler's trace of one eager prefill forward (profile_ffn.py torch --case prefill): T = 16384 tokens."""

    theme = THEME

    def construct(self):
        self.title(f"torch profiler trace: {SwiGLUBlock.PREFILL} tokens, eager")
        self.trace("traces/eager_1pass/prefill.json", R.body)


class CompileRuntimes(Deck):
    """Wall-clock time per call of the whole block, profiler off, eager and three torch.compile modes, decode and
    prefill side by side, with the speed-up over eager. Every call ends with a sync, like a real decode step.
    Decode (~/work/jobs/ffnprof_decode_latency/latency.py, Dec 2): perf_counter around model(x) + synchronize, the
    median of 200 calls, three repeats agreeing within 2 µs; "CPU launch" is the time until model(x) returns, i.e.
    enqueuing every kernel (or the graph). Compile removes CPU launch time (79 -> 47 µs with CUDA graphs), but the
    GPU is busy ~540 µs with the three memory-bound GEMVs and the CPU only has to stay ahead of it, so the total
    drops by just ~15 µs. Prefill (profile_ffn.py bench, ~/work/jobs/ffnprof_bench_modes): CUDA events around each
    call, the median of 50; at 50 ms a call, launch overhead and the wall-vs-events difference are negligible.
    Both on the local RTX 4090."""

    theme = THEME
    # mode: (decode CPU launch µs, decode total µs), prefill total ms
    DECODE = {"eager": (79, 597), "default": (59, 580), "reduce-overhead": (47, 586), "max-autotune": (49, 581)}
    PREFILL = {"eager": 55.9, "default": 53.4, "reduce-overhead": 53.7, "max-autotune": 48.3}

    @staticmethod
    def table(head, rows):
        """A booktabs table: head cells, then one row per mode of (name, cells...)."""
        cells = ["table.hline(stroke: 0.8pt)", *(f"[*{h}*]" for h in head), "table.hline(stroke: 0.5pt)"]
        for name, *values in rows:
            cells += [f"[{name if name == 'eager' else f'`{name}`'}]", *(f"[{v}]" for v in values)]
        cells.append("table.hline(stroke: 0.8pt)")
        return (f"table(columns: {len(head)}, stroke: none, inset: (x: 0.5em, y: 0.45em), "
                f"align: (left, {', '.join(['right'] * (len(head) - 1))}), " + ", ".join(cells) + ")")

    def construct(self):
        self.title("Runtime per call: eager vs torch.compile")
        grey = lambda v: f'#text(fill: rgb("{GREY}"))[{v}]'
        eager = self.DECODE["eager"][1]
        decode = self.table(["mode", "CPU launch (µs)", "total (µs)", "vs eager"],
                            [(m, launch, total, grey(f"{eager / total:.2f}×"))
                             for m, (launch, total) in self.DECODE.items()])
        eager = self.PREFILL["eager"]
        prefill = self.table(["mode", "total (ms)", "vs eager"],
                             [(m, f"{t:.1f}", grey(f"{eager / t:.2f}×")) for m, t in self.PREFILL.items()])
        heads = ["*1 token* (decode)", f"*{SwiGLUBlock.PREFILL} tokens* (prefill)"]
        block = typst("#grid(columns: 2, column-gutter: 2em, row-gutter: 0.8em, align: center, "
                      + ", ".join(f"[{h}]" for h in heads) + ", " + decode + ", " + prefill + ")", size=SMALL - 3)
        block.move_to(R.body.center + 0.2 * UP)
        note = typst(r"#align(center)[wall clock per call, profiler off, a sync after each call; CPU launch: time until model(x) returns \ median of 200 (decode) / 50 (prefill) calls, RTX 4090]", size=SMALL - 4,
                     color=GREY).next_to(block, DOWN, buff=0.5)
        self.reveal(block, note, anim=FadeIn)


class Roofline(Deck):
    """The roofline of the RTX 4090 that ncu profiled (under its base-clock lock), with W_gate's matmul at decode
    (T = 1, cuBLAS gemvx on the CUDA cores) and at prefill (T = 16384, cuBLAS's ampere_bf16_s1688gemm on the tensor
    cores). Measured numbers from reports/decode.ncu-rep and reports/prefill.ncu-rep (the kernel under aten::linear
    for W_gate):
      time        gpu__time_duration.sum                       decode 185.5 us, prefill 19205.2 us
      DRAM bytes  dram__bytes_read.sum + dram__bytes_write.sum  decode 172.5 MB, prefill 3505.4 MB
      FLOPs       decode: (2 ffma + fadd + fmul) smsp__sass_thread_inst_executed_op_*_pred_on, 168.3 M;
                  prefill: sm__ops_path_tensor_src_bf16_dst_fp32_sparsity_off.sum, 2.749 T (= 2 T d h)
      DRAM peak   dram__bytes.sum.peak_sustained x dram__cycles_elapsed.avg.per_second = 96 B x 10.24 GHz
      FP32 peak   2 x sm__sass_thread_inst_executed_op_ffma_pred_on.sum.peak_sustained x sm__cycles_elapsed
                  .avg.per_second = 2 x 16384 x 2.234 GHz
      tensor peak sm__ops_path_tensor_src_bf16_dst_fp32_sparsity_off.sum.peak_sustained_elapsed.per_second
    Each kernel is a dot at its measured AI (FLOPs over the measured DRAM bytes: the roofline convention, Williams et
    al. 2009, as ncu plots it) and its measured FLOP/s; a vertical line up to the roof above it (decode 95%, prefill
    98% of it), and a horizontal one to the ideal AI (2 T d h FLOPs over the weights, input and output once, bf16):
    the reuse the implementation loses (prefill re-reads tiles: 3.5 GB for an ideal 0.87, AI 784 for 3151, still far
    right of the ridge; decode 0.98 for 1.0).
    Steps: the DRAM slope and the FP32 ceiling, with the two matmuls drawn (dark grey weights times a yellow vector
    or a pink matrix) and their ideal AI, the tensor-core ceiling too; then the two measured kernels."""

    theme = THEME
    BANDWIDTH = 983e9  # B/s
    FP32_PEAK, TENSOR_PEAK = 73.2e12, 146.5e12  # FLOP/s
    ROOF = "#222222"
    WEIGHT = "#4A4A4A"
    DECODE_COLOR, PREFILL_COLOR = "#E6B422", "#E0457B"  # the activations: yellowish, red-pink
    # tokens, measured (time s, DRAM bytes, FLOPs)
    CASES = [(1, 185.5e-6, 172.5e6, 168.3e6), (16384, 19205.2e-6, 3505.4e6, 2 * 16384 * MODEL_DIM * HIDDEN_DIM)]

    @staticmethod
    def ideal_ai(tokens):
        d, h = MODEL_DIM, HIDDEN_DIM
        return 2 * tokens * d * h / (2 * (d * h + tokens * d + tokens * h))

    def roof(self, ai, tensor):
        return min(ai * self.BANDWIDTH, self.TENSOR_PEAK if tensor else self.FP32_PEAK) / 1e12

    def matmul(self, tokens, color, label):
        """W_gate [16384, 5120] (dark grey) times the activation [5120, T] (color), to scale; the stage's name above,
        its ideal AI below."""
        s = 1.5 / HIDDEN_DIM  # frame units per feature or token
        weight = Rectangle(width=MODEL_DIM * s, height=HIDDEN_DIM * s, fill_color=self.WEIGHT, fill_opacity=1,
                           stroke_width=0)
        act = Rectangle(width=max(tokens * s, 0.05), height=MODEL_DIM * s, fill_color=color, fill_opacity=1,
                        stroke_width=0)
        dot = typst("$dot$", size=SMALL)
        pair = VGroup(weight, dot, act).arrange(RIGHT, buff=0.12)
        name = typst(f'#"{label}" $T = {tokens}$', size=SMALL - 2).next_to(pair, UP, buff=0.25)
        ai = self.ideal_ai(tokens)
        ai = typst(f'$"AI" approx {ai:.0f}$ #"FLOP/B"', size=SMALL - 2, color=color).next_to(pair, DOWN, buff=0.25)
        return VGroup(name, pair, ai)

    def construct(self):
        self.title("Roofline: decode/prefill")
        left, right = R.body.hsplit(1.45, 1, gap=0.4)
        ax = Plot(left, xscale="log", yscale="log", xlim=(0.1, 1e4), ylim=(0.1, 400),
                  xlabel="arithmetic intensity (FLOP/B)", ylabel="TFLOP/s")
        x = np.logspace(-1, 4, 400)
        bw, fp32, tc = self.BANDWIDTH / 1e12, self.FP32_PEAK / 1e12, self.TENSOR_PEAK / 1e12  # TFLOP/s per FLOP/B
        label = dict(size=SMALL - 4, color=BLACK, ha="right")
        with ax.group() as cuda_roof:
            ax.plot(x, np.minimum(bw * x, fp32), color=self.ROOF, lw=2)
            ax.text(8e3, fp32 / 2.6, f"FP32, CUDA cores: {fp32:.0f} TFLOP/s", **label)
        with ax.group() as tensor_roof:
            xt = x[x >= fp32 / bw]
            ax.plot(xt, np.minimum(bw * xt, tc), color=self.ROOF, lw=2)
            ax.text(8e3, tc * 1.9, f"bf16 tensor cores: {tc:.0f} TFLOP/s", **label)
        dots = []
        for (tokens, t, nbytes, flops), color in zip(self.CASES, (self.DECODE_COLOR, self.PREFILL_COLOR)):
            measured, achieved = flops / nbytes, flops / t / 1e12
            with ax.group() as dot:  # (measured AI, measured FLOP/s)
                ax.plot([measured], [achieved], "o", color=color, ms=5)
            dots.append(dot)
        tokens, t, nbytes, flops = self.CASES[1]
        achieved = flops / t / 1e12
        with ax.group() as prefill_line:  # prefill: from the measured AI across to the predicted (ideal) one
            ax.plot([flops / nbytes, self.ideal_ai(tokens)], [achieved, achieved], color=self.PREFILL_COLOR, lw=3)
        # the bandwidth roof's label, along its slope
        a, b = ax.coords_to_point(0.3, 0.3 * bw), ax.coords_to_point(3, 3 * bw)
        slope = text(f"DRAM: {self.BANDWIDTH / 1e9:.0f} GB/s", size=SMALL - 4, color=BLACK)
        slope.rotate(np.arctan2(b[1] - a[1], b[0] - a[0])).move_to((a + b) / 2).shift(0.28 * UL)

        drawings = VGroup(self.matmul(1, self.DECODE_COLOR, "decode:"),
                          self.matmul(16384, self.PREFILL_COLOR, "prefill:"))
        drawings.arrange(RIGHT, buff=0.7)
        for part, edge in ((0, UP), (1, UP), (2, UP)):  # names, matmuls and AIs on common lines
            drawings[1][part].align_to(drawings[0][part], edge)
        drawings.move_to(right.point(UP), aligned_edge=UP).shift(0.3 * DOWN)
        legend = text("dot: (measured AI, measured FLOP/s)", size=SMALL - 4, color=GREY)
        legend.next_to(drawings, DOWN, buff=0.6).align_to(drawings, LEFT)
        question = text("what about (predicted AI, measured FLOP/s)?", size=SMALL - 4, color=GREY)
        question.next_to(legend, DOWN, buff=0.2).align_to(legend, LEFT)

        self.reveal(ax, cuda_roof, tensor_roof, slope, drawings)
        self.reveal(dots[0], legend, anim=FadeIn)
        self.reveal(dots[1], anim=FadeIn)
        self.reveal(prefill_line, question, anim=FadeIn)


class DecodeSummary(Deck):
    """The four decode traces side by side, read from the trace files: the step's total time (ProfilerStep#2 on the
    host: launching the forward until cudaDeviceSynchronize returns) and the GPU's kernel time (the sum of the
    kernels' durations), with the number of kernels; their difference is time the GPU sits idle or the host is
    still busy. Rows: eager, then the three compiled modes (default, reduce-overhead, max-autotune)."""

    theme = THEME
    MODES = ["eager", "default", "reduce-overhead", "max-autotune"]

    @staticmethod
    def times(path):
        """(step µs, kernel µs, kernels) of a torch.profiler trace."""
        import json
        events = [e for e in json.loads(open(path).read())["traceEvents"] if e.get("ph") == "X"]
        step = next(e["dur"] for e in events if e["name"].startswith("ProfilerStep"))
        kernels = [e["dur"] for e in events if e.get("cat") == "kernel"]
        return step, sum(kernels), len(kernels)

    def construct(self):
        self.title("1 token: total time and GPU kernel time")
        head = [r"total (µs) \ profiler on", "GPU kernels (µs)", "difference (µs)", "kernels"]
        cells = ["table.hline(stroke: 0.8pt)", "[]", "[]", *(f"[*{h}*]" for h in head), "table.hline(stroke: 0.5pt)"]
        for k, mode in enumerate(self.MODES):
            step, kernel, n = self.times(f"traces/{mode}_1pass/decode.json")
            if mode == "eager":
                cells.append("table.cell(colspan: 2)[eager]")
            else:
                if k == 1:
                    cells.append(f"table.cell(rowspan: {len(self.MODES) - 1}, align: top)[compiled]")
                cells.append(f'[#text(fill: rgb("{GREY}"))[{mode}]]')
            cells += [f"[{step:.0f}]", f"[{kernel:.0f}]", f'[#text(fill: rgb("{GREY}"))[{step - kernel:.0f}]]', f"[{n}]"]
        cells.append("table.hline(stroke: 0.8pt)")
        table = typst("#table(columns: 6, stroke: none, inset: (x: 0.8em, y: 0.5em), "
                      "align: (left, left, right, right, right, right), " + ", ".join(cells) + ")", size=SMALL)
        table.move_to(R.body.center)
        self.reveal(table, anim=FadeIn)


class MatmulTiles(Deck):
    """The prefill matmul C = x W^T on its own, to scale and placed as on the next slide: x [T, d] = [16384, 5120],
    W^T [d, h] = [5120, 16384], C [T, h] = [16384, 16384]. "Tile" always means the real thing: 64 x 128 of C, one
    thread block (cuBLAS's ampere_bf16_s1688gemm_bf16_64x128...). There are 256 x 128 = 32768 of them, far too small
    to draw in C, so the slide zooms twice:
      C, cut by a grey grid into 16 x 8 cells of 16 x 16 tiles: 256 tiles, as many as run at once (two blocks per
        SM, launch__occupancy_limit_registers = 2, on 128 SMs); one cell (top right) is zoomed into, all 256 tiles
        drawn;
      one of those tiles is zoomed into once more: it reads 64 rows of x and 128 columns of W^T, walking d in chunks
        of 32 (assumed: two stages of (64 + 128) x 32 bf16 fit the block's 32 KB of shared memory,
        launch__shared_mem_per_block_static; the kernel name does not say), d's length not to scale.
    Steps: the shapes; the grid and the zoomed cell with its 256 tiles; one tile; its chunks, with the rows of x
    and columns of W^T they come from drawn to scale on the left; the text."""

    theme = THEME
    SIDE = 3.6
    TM, TN, KC = 64, 128, 32  # a tile's rows (T) and columns (h); a d chunk
    GROUP = 16  # tiles per cell, each way

    def construct(self):
        self.title("The prefill matmul: shapes and tiles")
        S, r = self.SIDE, MODEL_DIM / HIDDEN_DIM
        T, d, h = 16384, MODEL_DIM, HIDDEN_DIM
        small = SMALL - 4
        pink, light_pink, dark, light = GemmTiles.X_DARK, GemmTiles.X_LIGHT, GemmTiles.W_DARK, GemmTiles.W_LIGHT
        tile_fill = GemmTiles.C_DONE
        x0, y0 = -3.95 - S * (1 + r) / 2, -0.2 - S * (1 + r) / 2  # as the next slide's diagram
        cx, ctop = x0 + r * S, y0 + S  # C's left edge and top

        def block(x, y, w, hgt, fill, stroke=WHITE, sw=1.5, opacity=1.0):
            """A rectangle by its lower-left corner."""
            return Rectangle(width=w, height=hgt, fill_color=fill, fill_opacity=opacity, color=stroke,
                             stroke_width=sw).move_to([x + w / 2, y + hgt / 2, 0])

        def dashed(a, b):
            return DashedLine(np.array(a, float), np.array(b, float), color=GREY, stroke_width=1.2)

        # 1. the shapes
        xm = block(x0, y0, r * S, S, light_pink)
        wm = block(cx, ctop, S, r * S, light)
        cm = block(cx, y0, S, S, WHITE, stroke=GREY, sw=1)

        def label(name, shape, mob, direction, buff=0.12):
            lines = VGroup(typst(name, size=small), text(shape, size=small - 2, color=GREY))
            return lines.arrange(DOWN, buff=0.04).next_to(mob, direction, buff=buff)

        labels = VGroup(label("$x$: [T, d]", f"[{T}, {d}]", xm, DOWN), label("$C$: [T, h]", f"[{T}, {h}]", cm, DOWN),
                        label("$W^top$: [d, h]", f"[{d}, {h}]", wm, UP, buff=0.08))
        equation = typst("$C = x W^top$", size=small).move_to([x0 + r * S / 2, ctop + r * S / 2, 0])
        self.reveal(xm, wm, cm, labels, equation)

        # 2. C as cells of 16 x 16 tiles; one cell zoomed in, its 256 tiles drawn
        g = self.GROUP
        rows, cols = T // (self.TM * g), h // (self.TN * g)  # 16 x 8 cells
        ch, cw = S / rows, S / cols
        grid = VGroup(*(Line([cx, y0 + ch * i, 0], [cx + S, y0 + ch * i, 0], color=GREY, stroke_width=1)
                        for i in range(1, rows)),
                      *(Line([cx + cw * j, y0, 0], [cx + cw * j, ctop, 0], color=GREY, stroke_width=1)
                        for j in range(1, cols)))
        cell = block(cx + S - cw, ctop - ch, cw, ch, WHITE, stroke=BLACK, sw=2, opacity=0)

        zw, zh = 3.2, 1.6  # the zoomed cell: 16 x 16 tiles, 2048 x 1024 of C
        zx, zy = 0.6, 0.8  # its lower left
        tw, th = zw / g, zh / g
        tiles = VGroup(*(block(zx + j * tw, zy + i * th, tw, th, WHITE, stroke=GREY, sw=0.8)
                         for i in range(g) for j in range(g)))
        frame = block(zx, zy, zw, zh, WHITE, stroke=BLACK, sw=2, opacity=0)
        leads = VGroup(dashed(cell.get_corner(UR), frame.get_corner(UL)),
                       dashed(cell.get_corner(DR), frame.get_corner(DL)))
        self.reveal(grid, cell, leads, tiles, frame, anim=FadeIn)

        # 3. one of its tiles, zoomed in once more: the chunks of x and W^T its block walks along d (d not to scale)
        one = block(zx + zw - tw, zy, tw, th, tile_fill, stroke=BLACK, sw=2.5)
        u = 0.014  # frame units per row or column
        kc, gap = self.KC * u, 0.07
        bw, bh = self.TN * u, self.TM * u
        bx, by = 6.8 - bw, -3.1  # the zoomed tile's lower left
        big = block(bx, by, bw, bh, tile_fill, stroke=BLACK, sw=2)
        link = dashed(one.get_corner(DR), big.get_corner(UL))
        xchunks, wchunks = VGroup(), VGroup()
        for n in range(5):  # nearest the tile first; the second is the dots
            ox = bx - (n + 1) * (kc + gap)
            oy = by + bh + gap + n * (kc + gap)
            if n == 1:
                xchunks.add(typst("$dots.c$", size=small).move_to([ox + kc / 2, by + bh / 2, 0]))
                wchunks.add(typst("$dots.v$", size=small).move_to([bx + bw / 2, oy + kc / 2, 0]))
                continue
            xchunks.add(block(ox, by, kc, bh, pink, sw=1))
            wchunks.add(block(bx, oy, bw, kc, dark, sw=1))
        chunk_labels = VGroup(
            text(f"{self.TM} × {self.TN}", size=small - 2).next_to(big, DOWN, buff=0.1),
            text(f"x: {self.TM} × {self.KC}", size=small - 2, color=pink).next_to(xchunks, DOWN, buff=0.1),
            text(f"Wᵀ: {self.KC} × {self.TN}", size=small - 2, color=dark).next_to(wchunks, UP, buff=0.1),
        )
        chunk_labels[1].align_to(chunk_labels[0], DOWN)
        self.reveal(one, link, big, chunk_labels[0], anim=FadeIn)

        # 4. what it reads: its chunks of x and W^T, and on the left, to scale, the 64 rows of x and the 128 columns
        # of W^T they come from (the tile is the cell's bottom-right one: rows 960-1023, the last 128 columns)
        s = S / T  # frame units per row or column
        row0 = (g - 1) * self.TM  # the tile's first row
        x_rows = block(x0, ctop - (row0 + self.TM) * s, r * S, self.TM * s, pink, stroke=pink, sw=1)
        w_cols = block(cx + S - self.TN * s, ctop, self.TN * s, r * S, dark, stroke=dark, sw=1)
        self.reveal(x_rows, w_cols, xchunks, wchunks, chunk_labels[1], chunk_labels[2], anim=FadeIn)

        # 5. the text
        notes = VGroup(
            text(f"{T // self.TM * h // self.TN} tiles, one thread block each", size=small),
            text(f"grey cell: {g} × {g} tiles", size=small, color=GREY),
            text(f"each walks d in {d // self.KC} chunks of {self.KC}", size=small, color=GREY),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([zx, -0.3, 0], aligned_edge=UL)
        self.reveal(notes, anim=FadeIn)


class GemmTiles(Deck):
    """One thread block's life, for the tile of MatmulTiles (the cell's bottom-right one: rows 960-1023 of T, the
    last 128 columns of h), in the same layout: x, W^T and C in DRAM, to scale. The block walks d in 160 chunks of 32
    (assumed, see MatmulTiles): each step, a 64 x 32 chunk of x and a 32 x 128 chunk of W^T go DRAM -> L2 -> the SM's
    shared memory, and their product is added to the 64 x 128 tile held in registers. Every load passes through L2,
    shared by all SMs; whether a chunk is still there for another block depends on everyone's traffic, so L2 is drawn
    as a pass-through (the previous chunks fade). At the end the tile is written back to C.
    Steps: the layout; the first three chunks; the other 157 at once; the write-back."""

    theme = THEME
    X_LIGHT, X_DARK = "#F6C9D8", "#E0457B"  # x, the prefill activation (pink, as on the roofline)
    W_LIGHT, W_DARK = "#D5D5D5", "#4A4A4A"  # W, dark grey
    C_DONE = "#F08DAF"
    SIDE = 3.6  # C's side, as on MatmulTiles
    TM, TN, KC = 64, 128, 32
    ROW0 = 15 * 64  # the tile's first row (MatmulTiles: the bottom-right tile of the top-right cell)

    def block(self, x, y, w, hgt, fill, stroke=WHITE, sw=1.0, opacity=1.0):
        """A rectangle by its lower-left corner."""
        return Rectangle(width=w, height=hgt, fill_color=fill, fill_opacity=opacity, color=stroke,
                         stroke_width=sw).move_to([x + w / 2, y + hgt / 2, 0])

    def arrow(self, a, b):
        return Arrow(np.array(a, float), np.array(b, float), buff=0, stroke_width=2.5, tip_length=0.13, color=BLACK)

    def construct(self):
        self.title("One thread block: walk d, accumulate, write back")
        S, r = self.SIDE, MODEL_DIM / HIDDEN_DIM
        T, d = 16384, MODEL_DIM
        small = SMALL - 4
        n_chunks = d // self.KC
        x0, y0 = -3.95 - S * (1 + r) / 2, -0.2 - S * (1 + r) / 2  # as MatmulTiles
        cx, ctop = x0 + r * S, y0 + S
        s = S / T  # frame units per row or column

        # DRAM, with x, W^T and C as on the previous slide, and the tile's rows of x and columns of W^T
        hbm = Rectangle(width=5.6, height=5.75, color=GREY, stroke_width=1.5).move_to([-3.95, -0.425, 0])
        hbm_label = text("DRAM", size=small, color=GREY).move_to(hbm.get_corner(DL) + [0.15, 0.2, 0], aligned_edge=DL)
        xm = self.block(x0, y0, r * S, S, self.X_LIGHT, sw=0)
        wm = self.block(cx, ctop, S, r * S, self.W_LIGHT, sw=0)
        cm = self.block(cx, y0, S, S, WHITE, stroke=GREY)
        names = VGroup(typst("$x$", size=small).next_to(xm, LEFT, buff=0.08),
                       typst("$W^top$", size=small).next_to(wm, LEFT, buff=0.12),
                       typst("$C$", size=small).move_to(cm))
        ty = ctop - self.ROW0 * s  # the tile's top
        x_rows = self.block(x0, ty - self.TM * s, r * S, self.TM * s, self.X_DARK, stroke=self.X_DARK)
        w_cols = self.block(cx + S - self.TN * s, ctop, self.TN * s, r * S, self.W_DARK, stroke=self.W_DARK)
        c_tile = self.block(cx + S - self.TN * s, ty - self.TM * s, self.TN * s, self.TM * s, self.C_DONE,
                            stroke=self.C_DONE, sw=1.5)

        # L2 and the SM: shared memory for one chunk of each, the tile in registers
        u = 0.013  # frame units per row or column, for the chunks and the tile
        kc, tw, th = self.KC * u, self.TN * u, self.TM * u
        l2 = Rectangle(width=2.6, height=2.6, color=GREY, stroke_width=1.5).move_to([0.55, 0.3, 0])
        l2_label = text("L2 (all SMs)", size=small, color=GREY).next_to(l2, UP, buff=0.1)
        lx, ly = l2.get_center()[0] - tw / 2, l2.get_bottom()[1] + 0.4  # the chunks' lower left in L2
        sm = Rectangle(width=3.9, height=3.4, color=GREY, stroke_width=1.5).move_to([4.95, 0.3, 0])
        sm_label = text("one SM", size=small, color=GREY).next_to(sm, UP, buff=0.1)
        ax, ay = 6.6 - tw, -1.0  # the accumulator's lower left
        acc = self.block(ax, ay, tw, th, self.C_DONE, stroke=GREY, opacity=0)
        xs_slot = self.block(ax - 0.15 - kc, ay, kc, th, WHITE, stroke=GREY, opacity=0)
        ws_slot = self.block(ax, ay + th + 0.15, tw, kc, WHITE, stroke=GREY, opacity=0)
        sm_notes = VGroup(text("shared memory", size=small - 4, color=GREY).next_to(ws_slot, UP, buff=0.1),
                          text("registers", size=small - 4, color=GREY).next_to(acc, DOWN, buff=0.1))
        arrows = VGroup(self.arrow([hbm.get_right()[0], 0.3, 0], [l2.get_left()[0], 0.3, 0]),
                        self.arrow([l2.get_right()[0], 0.3, 0], [sm.get_left()[0], 0.3, 0]))
        self.reveal(hbm, hbm_label, xm, wm, cm, names, x_rows, w_cols, l2, l2_label, sm, sm_label,
                    xs_slot, ws_slot, acc, sm_notes, arrows)

        counter = {"mob": None}

        def show_count(k):
            new = text(f"chunk {k} of {n_chunks}", size=small).next_to(sm, DOWN, buff=0.25)
            if counter["mob"] is not None:
                self.remove(counter["mob"])
            counter["mob"] = new
            self.add(new)

        def marks(k):
            """Markers at chunk k along d: on x's rows (left to right) and W^T's columns (top to bottom)."""
            f = (k + 0.5) / n_chunks
            mx = Rectangle(width=0.09, height=0.09, color=BLACK, stroke_width=2).move_to(
                [x0 + f * r * S, ty - self.TM * s / 2, 0])
            mw = Rectangle(width=0.09, height=0.09, color=BLACK, stroke_width=2).move_to(
                [cx + S - self.TN * s / 2, ctop + r * S - f * r * S, 0])
            return VGroup(mx, mw)

        held = {"l2": None, "smem": None}

        def chunk(k, run=1.0):
            """Chunk k: HBM -> L2 -> shared memory; the tile in registers grows."""
            m = marks(k)
            xc = self.block(lx, ly, kc, th, self.X_DARK, sw=1)
            wc = self.block(lx, ly + th + 0.15, tw, kc, self.W_DARK, sw=1)
            src = VGroup(self.block(0, 0, kc, th, self.X_DARK, sw=1).scale(0.15).move_to(m[0]),
                         self.block(0, 0, tw, kc, self.W_DARK, sw=1).scale(0.15).move_to(m[1]))
            self.add(m, src)
            out = [FadeOut(held["l2"])] if held["l2"] is not None else []
            self.play(Transform(src[0], xc), Transform(src[1], wc), *out, run_time=0.4 * run)
            held["l2"] = src
            inner = VGroup(self.block(0, 0, kc, th, self.X_DARK, sw=1).move_to(xs_slot),
                           self.block(0, 0, tw, kc, self.W_DARK, sw=1).move_to(ws_slot))
            moving = src.copy()
            self.add(moving)
            out = [FadeOut(held["smem"])] if held["smem"] is not None else []
            self.play(Transform(moving, inner), *out, run_time=0.4 * run)
            held["smem"] = moving
            show_count(k + 1)
            self.play(Transform(acc, acc.copy().set_fill(opacity=0.12 * (k + 1))), FadeOut(m), run_time=0.3 * run)

        for k in range(3):
            chunk(k)
        self.step()

        # the other 157 at once: the markers sweep to the end, the tile fills
        m0, m1 = marks(3), marks(n_chunks - 1)
        self.add(m0)
        self.play(Transform(m0, m1), Transform(acc, acc.copy().set_fill(opacity=1)), run_time=1.5, rate_func=linear)
        show_count(n_chunks)
        self.play(FadeOut(m0), FadeOut(held["l2"]), FadeOut(held["smem"]), run_time=0.3)
        self.step()

        # write back: the tile goes to C in DRAM (through L2, like every access)
        back = acc.copy()
        self.add(back)
        self.play(Transform(back, c_tile.copy().set_fill(self.C_DONE, opacity=1)),
                  Transform(acc, acc.copy().set_fill(opacity=0)), run_time=0.8)
        self.remove(back)
        mark = Rectangle(width=0.09, height=0.09, color=BLACK, stroke_width=2).move_to(c_tile)
        self.reveal(c_tile, mark, text("write back: 64 × 128 to C", size=small).next_to(sm, DOWN, buff=0.25),
                    replace=counter["mob"], anim=FadeIn)


class RTX4090(Deck):
    """The RTX 4090 (AD102, Ada) as a schematic, data flowing left to right: DRAM -> L2 -> 128 SMs, one SM opened
    up: its L1 / shared memory feeding four partitions, each with a register file, 32 FP32 CUDA cores and a tensor
    core. Sizes from ncu's device attributes (128 SMs, 72 MiB L2, 100 KB shared per SM) and NVIDIA's Ada whitepaper
    (256 KB registers and 128 KB L1 per SM). Bandwidths and peaks at the 2.52 GHz boost clock: DRAM 1008 GB/s
    (384-bit GDDR6X at 21 Gb/s); shared memory 128 B/clk per SM; tensor 65536 bf16 FLOP/clk (ncu's peak_sustained),
    FP32 2 x 16384 FLOP/clk. The L2 figure is measured (a 24 MB -> 24 MB copy that stays in L2, Dec 2); a 1 GB copy
    through DRAM reaches 864 GB/s. The roofline slide uses ncu's base-clock lock (2.23 GHz) instead."""

    theme = THEME
    DRAM, L2, SM, L1 = "#DCE5EF", "#D3E6D8", "#F3E3C3", "#E6DAF0"
    REGS, CORES, TENSOR = "#F4CFC4", "#1F6FD1", "#76B900"
    TOP, BOTTOM = 2.25, -2.75  # the drawing's vertical extent

    def box(self, x0, x1, y0, y1, fill, edge=None, width=1.5):
        return Rectangle(width=x1 - x0, height=y1 - y0, fill_color=fill, fill_opacity=1,
                         stroke_width=width if edge else 0, color=edge or fill).move_to([(x0 + x1) / 2, (y0 + y1) / 2, 0])

    def arrow(self, a, b, label, above=True):
        arrow = Arrow(np.array(a, float), np.array(b, float), buff=0, stroke_width=2.5, tip_length=0.13, color=BLACK)
        label = typst(label, size=SMALL - 4).next_to(arrow, UP if above else DOWN, buff=0.08)
        return VGroup(arrow, label)

    def named(self, x0, x1, fill, name, size):
        """A tall box over the drawing's height with its name and size in the middle."""
        box = self.box(x0, x1, self.BOTTOM, self.TOP, fill)
        words = VGroup(typst(f"*{name}*", size=SMALL - 2), typst(f"#align(center)[{size}]", size=SMALL - 4)).arrange(DOWN, buff=0.08)
        return VGroup(box, words.move_to(box))

    def partition(self, x0, x1, y0, y1):
        """One of an SM's four partitions: its registers on top, feeding 32 CUDA cores and a tensor core."""
        frame = self.box(x0, x1, y0, y1, WHITE, edge=GREY, width=1)
        regs = self.box(x0 + 0.1, x1 - 0.1, y1 - 0.4, y1 - 0.08, self.REGS)
        regs_text = typst("registers 64 KB", size=SMALL - 6).move_to(regs)
        mid = y0 + 0.72  # the cores' and the tensor core's centre height
        size, gap = 0.085, 0.03  # 32 CUDA cores as a 4 x 8 grid of squares
        cores = VGroup(*(self.box(0, size, 0, size, self.CORES).move_to([c * (size + gap), -r * (size + gap), 0])
                         for r in range(4) for c in range(8)))
        cores.move_to([x0 + 0.2 + cores.width / 2, mid, 0])
        tensor = self.box(0, 0.42, 0, 0.42, self.TENSOR).move_to([x1 - 0.55, mid, 0])
        names = VGroup(*(typst(f"#align(center)[{name}]", size=SMALL - 7).move_to([x, y0 + 0.27, 0])
                         for name, x in [(r"32 FP32 \ cores", cores.get_center()[0]),
                                         (r"tensor \ core", tensor.get_center()[0])]))
        feed = VGroup(*(Arrow([x, regs.get_bottom()[1] - 0.02, 0], [x, top + 0.03, 0], buff=0, stroke_width=1.5,
                              tip_length=0.08, color=BLACK)
                        for x, top in [(cores.get_center()[0], cores.get_top()[1]),
                                       (tensor.get_center()[0], tensor.get_top()[1])]))
        return VGroup(frame, regs, regs_text, cores, tensor, names, feed)

    def construct(self):
        self.title("RTX 4090: memory hierarchy and compute")
        dram = self.named(-6.75, -5.15, self.DRAM, "DRAM", "24 GB \\ GDDR6X")
        l2 = self.named(-3.9, -2.75, self.L2, "L2", "72 MB")

        # the 128 SMs as an 8 x 16 grid, the top right one opened up on the right
        side, gap = 0.235, 0.075
        grid = VGroup(*(self.box(0, side, 0, side, self.SM).move_to([c * (side + gap), -r * (side + gap), 0])
                        for r in range(16) for c in range(8)))
        grid.move_to([-0.6, (self.TOP + self.BOTTOM) / 2 - 0.1, 0])
        mark = self.box(0, side, 0, side, self.SM, edge=BLACK, width=2).move_to(grid[7])
        sms = typst("*128 SMs*", size=SMALL - 2).next_to(grid, UP, buff=0.12)

        x0, x1 = 1.75, 6.75  # one SM, opened up
        sm = self.box(x0, x1, self.BOTTOM, self.TOP, "#FBF5EA", edge=BLACK, width=1.5)
        sm_name = typst("*one SM*", size=SMALL - 4).next_to(sm, UP, buff=0.08).align_to(sm, LEFT)
        zoom = VGroup(DashedLine(mark.get_corner(UR), sm.get_corner(UL), color=GREY, stroke_width=1),
                      DashedLine(mark.get_corner(DR), sm.get_corner(DL), color=GREY, stroke_width=1))
        l1 = self.box(x0 + 0.2, x1 - 0.2, self.TOP - 0.85, self.TOP - 0.2, self.L1)
        l1_text = typst("#align(center)[*L1 / shared memory* 128 KB \\ (up to 100 KB shared)]", size=SMALL - 5).move_to(l1)
        py = [self.BOTTOM + 0.15, (self.BOTTOM + self.TOP - 1.5) / 2, self.TOP - 1.5]  # partitions' rows
        px = [x0 + 0.2, (x0 + x1) / 2, x1 - 0.2]  # and columns
        parts = VGroup(*(self.partition(px[c] + (0.06 if c else 0), px[c + 1] - (0 if c else 0.06),
                                        py[r] + (0.06 if r else 0), py[r + 1] - (0 if r else 0.06))
                         for r in range(2) for c in range(2)))
        mx = (x0 + x1) / 2
        l1_feed = Arrow([mx, l1.get_bottom()[1], 0], [mx, py[2] + 0.02, 0], buff=0, stroke_width=2.5, tip_length=0.13,
                        color=BLACK)
        l1_rate = typst("128 B/clk per SM \\ (41 TB/s in all)", size=SMALL - 6).next_to(l1_feed, RIGHT, buff=0.1)

        y = (self.TOP + self.BOTTOM) / 2
        dram_l2 = self.arrow([-5.1, y, 0], [-3.95, y, 0], "1008 GB/s")
        l2_sm = self.arrow([-2.7, y, 0], [grid.get_left()[0] - 0.1, y, 0], "≈ 3.3 TB/s \\*")

        note = typst("peaks at 2.52 GHz: tensor cores 165 TFLOP/s (bf16 in, fp32 accumulate), CUDA cores 82.6 TFLOP/s "
                     "(fp32); in all 32 MB of registers and 16 MB of L1 \\ "
                     "\\* measured: a copy that stays in L2 (a copy through DRAM reaches 864 GB/s)",
                     size=SMALL - 6, color=GREY)
        note.move_to([0, R.body.y0 + 0.15, 0])
        self.reveal(dram, l2, dram_l2, grid, mark, sms, l2_sm, anim=FadeIn)
        self.reveal(zoom, sm, sm_name, l1, l1_text, l1_feed, l1_rate, parts, note, anim=FadeIn)

SLIDES = order(SwiGLUCode, SwiGLUBlock, TorchVsNcu, Aten, DecodeTrace, TorchCompile, DecodeTraceCompiled, DecodeTraceReduceOverhead,
               DecodeTraceMaxAutotune, DecodeSummary, PrefillTrace, CompileRuntimes, Roofline, MatmulTiles, GemmTiles,
               RTX4090)
