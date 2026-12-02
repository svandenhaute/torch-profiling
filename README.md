# FFN block profiling

`ffn.py`: `y = x + SwiGLU(RMSNorm(x))`, Llama 4 Maverick dense-FFN sizes (5120 -> 16384), bf16.
Two inputs: decode `(1, 1, 5120)` and prefill `(1, 16384, 5120)`.
