"""y = x + SwiGLU(RMSNorm(x)), sized like a dense FFN layer of Llama 4 Maverick.

Llama 4 Maverick (config.json): hidden_size=5120, intermediate_size_mlp=16384
(the dense FFN in the non-MoE layers), no biases, bf16.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, model_dim: int = 5120):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(model_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eps = torch.finfo(x.dtype).eps  # same default as F.rms_norm
        x_fp32 = x.float()  # normalize in fp32, as Llama does
        mean_square = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        normalized = x_fp32 * torch.rsqrt(mean_square + eps)
        return self.weight * normalized.type_as(x)


class SwiGLU(nn.Module):
    def __init__(self, model_dim: int = 5120, hidden_dim: int = 16384):
        super().__init__()
        self.gate_proj = nn.Linear(model_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(model_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, model_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class MLP(nn.Module):
    def __init__(self, model_dim: int = 5120, hidden_dim: int = 16384):
        super().__init__()
        self.norm = RMSNorm(model_dim)
        self.swiglu = SwiGLU(model_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.swiglu(self.norm(x))


def make_batches(
    model_dim: int = 5120,
    prefill_length: int = 16384,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two (batch, sequence, model_dim) inputs for a single user."""
    generator = torch.Generator(device=device).manual_seed(seed)
    decode = torch.randn(1, 1, model_dim, device=device, dtype=dtype, generator=generator)
    prefill = torch.randn(
        1, prefill_length, model_dim, device=device, dtype=dtype, generator=generator
    )
    return decode, prefill


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MLP().to(device=device, dtype=torch.bfloat16).eval()
    decode, prefill = make_batches(device=device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"params: {num_params / 1e6:.1f} M ({num_params * 2 / 1e6:.0f} MB in bf16)")
    with torch.inference_mode():
        for name, x in [("decode", decode), ("prefill", prefill)]:
            y = model(x)
            print(f"{name:8s} x {tuple(x.shape)} -> y {tuple(y.shape)} {y.dtype}")
