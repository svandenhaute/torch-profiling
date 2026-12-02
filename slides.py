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


class DecodeTrace(Deck):
    """torch.profiler's trace of one eager decode forward (profile_ffn.py torch --case decode, the traced step after
    two warm-up steps): CPU ops and launches on the host, the kernels on the GPU's stream. Zoomable in the player."""

    theme = THEME

    def construct(self):
        self.title("torch profiler trace: 1 token, eager")
        self.trace("traces/eager_1pass/decode.json", R.body)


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
        with ax.group() as points:
            for (tokens, t, nbytes, flops), color in zip(self.CASES, (self.DECODE_COLOR, self.PREFILL_COLOR)):
                ideal, measured = self.ideal_ai(tokens), flops / nbytes
                achieved = flops / t / 1e12
                # at the measured AI, up from the measured FLOP/s to the roof; across to the ideal AI
                ax.plot([measured, measured], [achieved, self.roof(measured, tokens > 1)], color=color, lw=3)
                ax.plot([measured, ideal], [achieved, achieved], color=color, lw=3)
                ax.plot([measured], [achieved], "o", color=color, ms=5)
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
        legend = typst(f'#text(fill: rgb("{GREY}"))[dot: measured, at the measured AI \\ '
                       f'vertical: up to the roof \\ horizontal: to the ideal AI]', size=SMALL - 4)
        legend.next_to(drawings, DOWN, buff=0.6).align_to(drawings, LEFT)

        self.reveal(ax, cuda_roof, tensor_roof, slope, drawings)
        self.reveal(points, legend, anim=FadeIn)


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
        head = ["total (µs)", "GPU kernels (µs)", "difference (µs)", "kernels"]
        cells = ["table.hline(stroke: 0.8pt)", "[]", "[]", *(f"[*{h}*]" for h in head), "table.hline(stroke: 0.5pt)"]
        for k, mode in enumerate(self.MODES):
            step, kernel, n = self.times(f"traces/{mode}_1pass/decode.json")
            if mode == "eager":
                cells.append("table.cell(colspan: 2)[eager]")
            else:
                if k == 1:
                    cells.append(f"table.cell(rowspan: {len(self.MODES) - 1}, align: horizon)[compiled]")
                cells.append(f'[#text(fill: rgb("{GREY}"))[{mode}]]')
            cells += [f"[{step:.0f}]", f"[{kernel:.0f}]", f'[#text(fill: rgb("{GREY}"))[{step - kernel:.0f}]]', f"[{n}]"]
        cells.append("table.hline(stroke: 0.8pt)")
        table = typst("#table(columns: 6, stroke: none, inset: (x: 0.8em, y: 0.5em), "
                      "align: (left, left, right, right, right, right), " + ", ".join(cells) + ")", size=SMALL)
        table.move_to(R.body.center)
        self.reveal(table, anim=FadeIn)


class MatmulTiles(Deck):
    """The prefill matmul on its own, to scale and placed as on the next slide: C = x W^T, x [T, d] = [16384, 5120],
    W^T [d, h] = [5120, 16384], C [T, h] = [16384, 16384]. Steps: the full shapes, FLOPs and bytes; one tile, which is
    one thread block: a 64 x 128 block of C (cuBLAS's ampere_bf16_s1688gemm_bf16_64x128...), which needs a 64-row
    strip of x and a 128-column strip of W^T, walked over d in chunks (32 assumed: two stages of (64 + 128) x 32 bf16
    fit the block's 32 KB of shared memory, launch__shared_mem_per_block_static; the kernel name does not say),
    zoomed in to scale except for d's length; the tile count (256 x 128 = 32768, two blocks per SM at a time:
    launch__occupancy_limit_registers = 2) and the next slide's schematic grid, each drawn tile 32 x 32 real ones."""

    theme = THEME
    SIDE = 3.6

    def construct(self):
        self.title("The prefill matmul: shapes and tiles")
        S, r = self.SIDE, MODEL_DIM / HIDDEN_DIM
        T, d, h = 16384, MODEL_DIM, HIDDEN_DIM
        small = SMALL - 4
        pink, light_pink, dark, light = GemmTiles.X_DARK, GemmTiles.X_LIGHT, GemmTiles.W_DARK, GemmTiles.W_LIGHT
        x0, y0 = -3.95 - S * (1 + r) / 2, -0.2 - S * (1 + r) / 2  # as the next slide's diagram

        def block(x, y, w, hgt, fill, stroke=WHITE, sw=1.5):
            return Rectangle(width=w, height=hgt, fill_color=fill, fill_opacity=1, color=stroke,
                             stroke_width=sw).move_to([x + w / 2, y + hgt / 2, 0])

        xm = block(x0, y0, r * S, S, light_pink)
        wm = block(x0 + r * S, y0 + S, S, r * S, light)
        cm = block(x0 + r * S, y0, S, S, WHITE, stroke=GREY, sw=1)

        def label(name, shape, mob, direction, buff=0.12):
            lines = VGroup(typst(name, size=small), text(shape, size=small - 2, color=GREY))
            return lines.arrange(DOWN, buff=0.04).next_to(mob, direction, buff=buff)

        labels = VGroup(label("$x$: [T, d]", f"[{T}, {d}]", xm, DOWN), label("$C$: [T, h]", f"[{T}, {h}]", cm, DOWN),
                        label("$W^top$: [d, h]", f"[{d}, {h}]", wm, RIGHT))
        equation = typst("$C = x W^top$", size=small).move_to([x0 + r * S / 2, y0 + S + r * S / 2, 0])
        facts = VGroup(
            text(f"2 T d h = {2 * T * d * h / 1e12:.2f} TFLOP", size=small),
            text(f"x {2 * T * d / 1e6:.0f} MB, W {2 * d * h / 1e6:.0f} MB, C {2 * T * h / 1e6:.0f} MB (bf16)",
                 size=small),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([0.4, -1.4, 0], aligned_edge=LEFT)
        self.reveal(xm, wm, cm, labels, equation, facts)

        # one tile and the bands it reads, drawn enlarged (to scale it is 1/32768 of C, invisible): a band of
        # x rows and a band of W^T columns, both cut along d into chunks; drawn as the next slide draws C[0, 0]
        s = S / T  # frame units per row or column, to scale
        tm, tn = 64, 128
        cw, ch, kd = S / 4, S / 8, r * S / 4  # drawn tile width and height, drawn chunk length along d
        tx, ty = x0 + r * S, y0 + S - ch
        tile = block(tx, ty, cw, ch, GemmTiles.C_DONE, stroke=BLACK, sw=2)
        x_band = VGroup(*(block(x0 + k * kd, ty, kd, ch, pink) for k in range(4)))
        w_band = VGroup(*(block(tx, y0 + S + (3 - k) * kd, cw, kd, dark) for k in range(4)))
        tile_label = text("one tile", size=small - 2).move_to(tile)

        # ... and zoomed in, to scale except for d's length: chunks of 32
        u = 1.2 / tn  # zoom: frame units per row or column
        kc = 32
        zx, zy = 3.7, -0.1  # the zoomed tile's centre
        ztile = Rectangle(width=tn * u, height=tm * u, fill_color=GemmTiles.C_DONE, fill_opacity=1, color=GREY,
                          stroke_width=1).move_to([zx, zy, 0])
        gap = 0.08
        xchunks, wchunks = VGroup(), VGroup()
        for n, name in enumerate(("1", "2", "3", None, "160")):  # left to right, ending next to the tile
            cx = ztile.get_left()[0] - gap - (4 - n) * (kc * u + 0.06) - kc * u / 2
            cy = ztile.get_top()[1] + gap + (4 - n) * (kc * u + 0.06) + kc * u / 2
            if name is None:
                xchunks.add(typst("$dots.c$", size=small).move_to([cx, zy, 0]))
                wchunks.add(typst("$dots.v$", size=small).move_to([zx, cy, 0]))
                continue
            xchunks.add(Rectangle(width=kc * u, height=tm * u, fill_color=pink, fill_opacity=1, color=WHITE,
                                  stroke_width=1).move_to([cx, zy, 0]))
            wchunks.add(Rectangle(width=tn * u, height=kc * u, fill_color=dark, fill_opacity=1, color=WHITE,
                                  stroke_width=1).move_to([zx, cy, 0]))
        zoom_labels = VGroup(
            text("x chunk: 64 × 32", size=small - 2, color=pink).next_to(xchunks, DOWN, buff=0.12),
            text("Wᵀ chunk: 32 × 128", size=small - 2, color=dark).next_to(wchunks, RIGHT, buff=0.15),
            text("C tile: 64 × 128", size=small - 2).next_to(ztile, DOWN, buff=0.12),
        )
        zoom_labels[1].align_to(wchunks, UP)
        tile_text = VGroup(
            text("one tile = one thread block on an SM: 64 × 128 of C, reading", size=small),
            text("64 rows of x and 128 columns of Wᵀ, summed in registers", size=small),
            text("while walking d = 5120 in chunks", size=small),
            text("left: enlarged, 4 chunks drawn; right: to scale (×43),", size=small, color=GREY),
            text("160 chunks of 32 (32: assumed, not in the kernel name)", size=small, color=GREY),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([0.4, -1.75, 0], aligned_edge=LEFT)
        self.reveal(x_band, w_band, tile, tile_label, ztile, xchunks, wchunks, zoom_labels, tile_text,
                    replace=facts, anim=FadeIn)

        # all tiles, and the next slide's schematic grid: 8 x 4 drawn tiles of 32 x 32 real ones
        grid = VGroup(*(Line([x0 + r * S, y0 + S * f, 0], [x0 + r * S + S, y0 + S * f, 0], color=BLACK,
                             stroke_width=1.5) for f in np.arange(1, 8) / 8),
                      *(Line([x0 + r * S + S * f, y0, 0], [x0 + r * S + S * f, y0 + S, 0], color=BLACK,
                             stroke_width=1.5) for f in np.arange(1, 4) / 4))
        count_text = VGroup(
            text(f"{T // tm} × {h // tn} = {T // tm * h // tn} tiles; 2 per SM at a time (registers),", size=small),
            text("so 256 of them run at once on the 128 SMs", size=small),
            text("next slide keeps this drawing: 8 × 4 drawn tiles, each standing", size=small, color=GREY),
            text("for 32 × 32 real ones; 4 drawn chunks along d, 40 real each", size=small, color=GREY),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(tile_text, aligned_edge=UL)
        self.reveal(grid, count_text, replace=[tile_text, tile_label], anim=FadeIn)


class GemmTiles(Deck):
    """How the prefill GEMM C = x W^T ([16384, 5120] x [5120, 16384]) runs, schematically: the matrices sit in DRAM, to
    scale (x left of C, W^T above it), C cut into 64 x 128 tiles (8 x 4 drawn of 256 x 128); each tile is one thread
    block on an SM, which walks K in chunks (4 drawn): a chunk of x's row strip and of W^T's column strip go
    DRAM -> L2 -> the SM's shared memory, the tile accumulates in registers and is written back at the end.
    Every block on the left is 2D, to scale: an x chunk 2048 tokens x 1280 of K (5.2 MB in bf16), a W^T chunk 1280 of
    K x 4096 outputs (10.5 MB). L2 is a list, the most recently used chunk on top, one bar per chunk, all equally
    thick, their length in proportion to the bytes (W twice x); 75 MB holds 14 x chunks or 7 W chunks, what no longer
    fits falls out at the bottom.
    Steps: the layout (DRAM, L2, four of the 128 SMs); one tile through its K loop; the whole GEMM from the start,
    in waves of four tiles (one per SM) down the columns of C, the first wave animated; the other waves, at once;
    the measured totals of the real kernel (reports/prefill.ncu-rep, W_gate's GEMM:
    lts__t_sectors_srcunit_tex_op_read.sum x 32 B = 65 GB from L2, dram__bytes_read.sum = 2.45 GB,
    lts__t_sector_hit_rate.pct = 96.3)."""

    theme = THEME
    X_LIGHT, X_DARK = "#F6C9D8", "#E0457B"  # x, the prefill activation (pink, as on the roofline)
    W_LIGHT, W_DARK = "#D5D5D5", "#4A4A4A"  # W, dark grey
    C_DONE = "#F08DAF"
    ROWS, COLS, KS = 8, 4, 4  # tiles of C drawn (rows over T, columns over 16384 outputs), chunks of K drawn
    SMS = 4
    L2_UNITS = 14  # 75 MB in x chunks of 5.2 MB; a W chunk takes two
    SIDE = 3.6  # C's side
    LINE = 1.5

    def rect(self, width, height, center, fill, opacity=1.0, stroke=WHITE, stroke_width=None):
        return Rectangle(width=width, height=height, fill_color=fill, fill_opacity=opacity, color=stroke,
                         stroke_width=self.LINE if stroke_width is None else stroke_width).move_to(center)

    def arrow(self, start, end):
        return Arrow(np.array(start, float), np.array(end, float), buff=0, stroke_width=2.5, tip_length=0.13,
                     color=BLACK, max_tip_length_to_length_ratio=0.5)

    def construct(self):
        self.title("GEMM: tiles through DRAM, L2 and the SMs")
        S, r = self.SIDE, MODEL_DIM / HIDDEN_DIM
        small = SMALL - 4

        # DRAM, with the three matrices
        dram = Rectangle(width=5.6, height=5.75, color=GREY, stroke_width=1.5).move_to([-3.95, -0.425, 0])
        dram_label = text("DRAM: 24 GB, 983 GB/s", size=small, color=GREY)
        dram_label.move_to(dram.get_corner(DL) + [0.15, 0.25, 0], aligned_edge=DL)
        x0, y0 = -3.95 - S * (1 + r) / 2, -0.2 - S * (1 + r) / 2  # the diagram's lower left
        xw, xh = r * S / self.KS, S / self.ROWS  # a chunk of x: K across, T down
        cw, ch = S / self.COLS, S / self.ROWS  # a tile of C
        wh = r * S / self.KS  # a chunk of W^T: K down
        X = [[self.rect(xw, xh, [x0 + (k + 0.5) * xw, y0 + S - (i + 0.5) * xh, 0], self.X_LIGHT)
              for k in range(self.KS)] for i in range(self.ROWS)]
        W = [[self.rect(cw, wh, [x0 + r * S + (j + 0.5) * cw, y0 + S + r * S - (k + 0.5) * wh, 0], self.W_LIGHT)
              for j in range(self.COLS)] for k in range(self.KS)]
        C = [[self.rect(cw, ch, [x0 + r * S + (j + 0.5) * cw, y0 + S - (i + 0.5) * ch, 0], WHITE, stroke=GREY,
                        stroke_width=1) for j in range(self.COLS)] for i in range(self.ROWS)]
        corner = [x0 + r * S / 2, y0 + S + r * S / 2, 0]
        equation = typst("$C = x W^top$", size=small).move_to(corner)
        x_label = typst("$x$", size=small, color=self.X_DARK).next_to(VGroup(*X[self.ROWS // 2]), LEFT, buff=0.1)

        # L2: a stack of chunks, most recently used on top, to scale
        l2 = Rectangle(width=2.3, height=3.0, color=GREY, stroke_width=1.5).move_to([0.55, 0.4, 0])
        l2_label = text("L2: 75 MB", size=small, color=GREY).next_to(l2.get_top(), DOWN, buff=0.12)
        top, pitch, length = 1.5, 2.45 / self.L2_UNITS, 0.85  # a row per chunk; an x chunk's bar length
        stack = []  # [key, units, mobject or None], most recently used first

        def units(key):
            return 1 if key[0] == "x" else 2

        def chip(index):
            """The bar of stack[index] at its row: all bars equally thick, their length in proportion to their
            bytes (a W chunk twice an x chunk)."""
            key = stack[index][0]
            bar = self.rect(units(key) * length, 0.8 * pitch, ORIGIN, self.X_DARK if key[0] == "x" else self.W_DARK,
                            stroke_width=0)
            return bar.move_to([-0.3, top - (index + 0.5) * pitch, 0], aligned_edge=LEFT)

        gauge = {"mob": None}

        def show_fill():
            """L2's occupancy, at its bottom."""
            used = sum(5.24 * e[1] for e in stack)
            new = text(f"{used:.0f} of 75 MB used", size=small - 4, color=GREY)
            new.next_to(l2.get_bottom(), UP, buff=0.1)
            if gauge["mob"] is not None:
                self.remove(gauge["mob"])
            gauge["mob"] = new
            self.add(new)

        def request(keys, animate=True):
            """Bring keys (in order of use) into L2. Returns the animations (misses fly in from DRAM, the stack
            re-sorts, what no longer fits fades out) and the number of misses."""
            misses = 0
            for key in keys:
                entry = next((e for e in stack if e[0] == key), None)
                if entry is not None:
                    stack.remove(entry)
                else:
                    misses += 1
                    source = None
                    if animate:
                        kind, a, b = key
                        cell = X[a][b] if kind == "x" else W[a][b]
                        source = cell.copy().set_fill(self.X_DARK if kind == "x" else self.W_DARK)
                        self.add(source)
                    entry = [key, units(key), source]
                stack.insert(0, entry)
            evicted = []
            while sum(e[1] for e in stack) > self.L2_UNITS:
                evicted.append(stack.pop())
            anims = []
            for e in evicted:
                if e[2] is not None:
                    (anims.append(FadeOut(e[2])) if animate else self.remove(e[2]))
            if animate:
                anims += [Transform(e[2], chip(n)) for n, e in enumerate(stack)]
            return anims, misses

        # the SMs: each a small matmul, chunks in shared memory, the tile in registers
        sms = []
        for s in range(self.SMS):
            cy = 2.45 - 0.525 - s * 1.17
            box = Rectangle(width=3.65, height=1.05, color=GREY, stroke_width=1.5).move_to([4.925, cy, 0])
            acc = self.rect(1.2, 0.6, [5.35, cy - 0.12, 0], self.C_DONE, opacity=0, stroke=GREY, stroke_width=1)
            xs = self.rect(0.22, 0.6, [4.56, cy - 0.12, 0], WHITE, opacity=0, stroke=GREY, stroke_width=1)
            ws = self.rect(1.2, 0.2, [5.35, cy + 0.36, 0], WHITE, opacity=0, stroke=GREY, stroke_width=1)
            name = text(f"SM {s + 1}", size=small, color=GREY).move_to([3.55, cy, 0])
            sms.append(dict(box=box, acc=acc, xs=xs, ws=ws, name=name, x=None, w=None))
        notes = VGroup(text("smem", size=small - 4, color=GREY).next_to(sms[0]["ws"], RIGHT, buff=0.12),
                       text("regs", size=small - 4, color=GREY).next_to(sms[0]["acc"], RIGHT, buff=0.12))
        more = text("(4 of 128 SMs)", size=small - 4, color=GREY).next_to(sms[-1]["box"], DOWN, buff=0.08)
        more.align_to(sms[-1]["box"], RIGHT)
        arrows = VGroup(self.arrow([dram.get_right()[0], 0.4, 0], [l2.get_left()[0], 0.4, 0]),
                        *(self.arrow([l2.get_right()[0], 0.4 + 0.3 * (1.5 - s), 0], sm["box"].get_left())
                          for s, sm in enumerate(sms)))

        self.reveal(dram, dram_label, *(c for row in X for c in row), *(c for row in W for c in row),
                    *(c for row in C for c in row), equation, x_label, l2, l2_label, notes, more, arrows,
                    *(m for sm in sms for m in (sm["box"], sm["acc"], sm["xs"], sm["ws"], sm["name"])))

        def slot_fill(slot, key):
            return slot.copy().set_fill(self.X_DARK if key[0] == "x" else self.W_DARK, opacity=1).set_stroke(
                WHITE, width=self.LINE)

        counts = dict(dram=0, l2=0)

        def chunk_step(tiles, k):
            """K chunk k for these tiles, one per SM: DRAM -> L2, L2 -> the SMs' shared memory, accumulate."""
            keys = [key for i, j in tiles for key in (("x", i, k), ("w", k, j))]
            anims, misses = request(keys)
            self.play(*anims, run_time=0.45)
            show_fill()
            counts["dram"] += misses
            moves = []
            for s, (i, j) in enumerate(tiles):
                sm = sms[s]
                for key, slot in ((("x", i, k), "xs"), (("w", k, j), "ws")):
                    held = next(e for e in stack if e[0] == key)[2].copy()
                    self.add(held)
                    moves.append(Transform(held, slot_fill(sm[slot], key)))
                    if sm[slot[0]] is not None:
                        moves.append(FadeOut(sm[slot[0]]))
                    sm[slot[0]] = held
            counts["l2"] += len(keys)
            self.play(*moves, run_time=0.45)
            self.play(*(Transform(sms[s]["acc"], sms[s]["acc"].copy().set_fill(self.C_DONE,
                                                                                 opacity=(k + 1) / self.KS))
                        for s in range(len(tiles))), run_time=0.25)

        def write_back(tiles):
            results, anims = [], []
            for s, (i, j) in enumerate(tiles):
                res = sms[s]["acc"].copy()
                self.add(res)
                results.append(res)
                anims += [Transform(res, C[i][j].copy().set_fill(self.C_DONE, opacity=1)),
                          Transform(sms[s]["acc"], sms[s]["acc"].copy().set_fill(opacity=0))]
            self.play(*anims, run_time=0.6)
            return results

        # one tile: C[0, 0] on SM 1
        frames = VGroup(*(Rectangle(width=m.width, height=m.height, color=BLACK, stroke_width=3).move_to(m)
                          for m in (VGroup(*X[0]), VGroup(*(W[k][0] for k in range(self.KS))), C[0][0])))
        caption = VGroup(text("one tile: 64 × 128 outputs; K walked in chunks (4 drawn)", size=small),
                         text("x chunk 5.2 MB, W chunk 10.5 MB; in L2, bar length ∝ bytes", size=small, color=GREY))
        caption.arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([-0.6, -2.75, 0], aligned_edge=LEFT)
        self.play(Create(frames), FadeIn(caption), run_time=0.5)
        for k in range(self.KS):
            chunk_step([(0, 0)], k)
        first = write_back([(0, 0)])
        self.step()

        # the whole GEMM from the start, in waves of four tiles down the columns of C
        self.play(*(FadeOut(m) for m in (*first, *(e[2] for e in stack), frames, caption)),
                  *(FadeOut(sms[0][key]) for key in "xw"), run_time=0.4)
        stack.clear()
        show_fill()
        sms[0]["x"] = sms[0]["w"] = None
        counts.update(dram=0, l2=0)

        def counters():
            ideal = self.KS * (self.ROWS + self.COLS)
            return VGroup(
                text(f"DRAM → L2: {counts['dram']} chunks  (each chunk once: {ideal})", size=small),
                text(f"L2 → SMs: {counts['l2']} chunks", size=small),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([-0.6, -2.75, 0], aligned_edge=LEFT)

        order = [(i, j) for j in range(self.COLS) for i in range(self.ROWS)]
        waves = [order[w:w + self.SMS] for w in range(0, len(order), self.SMS)]
        count = counters()
        self.add(count)
        for k in range(self.KS):
            chunk_step(waves[0], k)
            self.remove(count)
            count = counters()
            self.add(count)
        write_back(waves[0])
        self.step()

        # the other waves, at once
        for wave in waves[1:]:
            for k in range(self.KS):
                keys = [key for i, j in wave for key in (("x", i, k), ("w", k, j))]
                counts["dram"] += request(keys, animate=False)[1]
                counts["l2"] += len(keys)
        for e in stack:  # the chips of what L2 holds at the end
            if e[2] is not None:
                self.remove(e[2])
        final = []
        for n, e in enumerate(stack):
            e[2] = chip(n)
            final.append(e[2])
        for s, (i, j) in enumerate(waves[-1]):  # the SMs hold the last chunks
            for key, slot in ((("x", i, self.KS - 1), "xs"), (("w", self.KS - 1, j), "ws")):
                if sms[s][slot[0]] is not None:
                    self.remove(sms[s][slot[0]])
                sms[s][slot[0]] = slot_fill(sms[s][slot], key)
                final.append(sms[s][slot[0]])
        for i, j in order[self.SMS:]:
            final.append(C[i][j].copy().set_fill(self.C_DONE, opacity=1))
        self.remove(count)
        count = counters()
        show_fill()
        self.reveal(*final, count)

        real = VGroup(
            text("the real kernel: 32768 tiles; L2 → SMs 65 GB, DRAM → L2 2.45 GB", size=small),
            text("(96% of L2 reads hit; each input once: 0.34 GB)", size=small, color=GREY),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to(count, aligned_edge=LEFT)
        self.reveal(real, replace=count)

SLIDES = order(SwiGLUBlock, SwiGLUCode, TorchVsNcu, DecodeTrace, DecodeTraceCompiled, DecodeTraceReduceOverhead,
               DecodeTraceMaxAutotune, DecodeSummary, PrefillTrace, Roofline, MatmulTiles, GemmTiles)
