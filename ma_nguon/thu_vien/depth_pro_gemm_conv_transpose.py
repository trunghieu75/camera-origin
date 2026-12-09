"""Opt-in: ConvTranspose2d with kernel == stride (no overlap) as one FP32 GEMM.

out[b, o, s*y+dy, s*x+dx] = sum_i in[b, i, y, x] * W[i, o, dy, dx] + bias[o]
is computed as (B*H*W x Cin) @ (Cin x Cout*k*k), then rearranged; bias added
after the product, as in the convolution.  Same FP32 precision and the same
weights; only the summation order differs from PyTorch's CPU deconvolution,
so results agree to FP32 rounding (~1e-6 relative), NOT bit for bit.
On Pi 5 (torch 2.8 CPU) the original path takes ~140 ms per Depth Pro 2x2
upsample call; this GEMM takes ~8-10 ms.  Any other configuration falls back.
"""
import torch
import torch.nn.functional as F


def conv_transpose_gemm(x, w, b, k):
    B, C, H, W = x.shape
    O = w.shape[1]
    y = x.permute(0, 2, 3, 1).reshape(B * H * W, C) @ w.reshape(C, O * k * k)
    if x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous():
        # keep the channels-last output layout PyTorch returns for such inputs
        y = y.reshape(B, H, W, O, k, k).permute(0, 1, 4, 2, 5, 3).reshape(B, H * k, W * k, O).permute(0, 3, 1, 2)
    else:
        y = y.reshape(B, H, W, O, k, k).permute(0, 3, 1, 4, 2, 5).reshape(B, O, H * k, W * k)
    return y if b is None else y + b.view(1, -1, 1, 1)


class GemmConvTranspose:
    def __init__(self):
        self.previous = None; self.calls = 0; self.fallbacks = 0

    def __enter__(self):
        if self.previous is not None:
            raise RuntimeError('Context already entered')
        self.previous = F.conv_transpose2d; previous = self.previous; state = self

        def as_pair(v):
            return tuple(v) if isinstance(v, (tuple, list)) else (v, v)

        def conv_transpose2d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
            k = tuple(weight.shape[2:]) if weight.ndim == 4 else None
            if (input.ndim == 4 and weight.ndim == 4 and input.device.type == 'cpu'
                    and input.dtype == weight.dtype == torch.float32 and (bias is None or bias.dtype == torch.float32)
                    and not torch.is_grad_enabled() and groups == 1 and k[0] == k[1]
                    and as_pair(stride) == k and as_pair(padding) == (0, 0) and as_pair(output_padding) == (0, 0)
                    and as_pair(dilation) == (1, 1) and input.shape[1] == weight.shape[0]):
                state.calls += 1
                return conv_transpose_gemm(input, weight, bias, k[0])
            state.fallbacks += 1
            return previous(input, weight, bias, stride, padding, output_padding, groups, dilation)

        F.conv_transpose2d = conv_transpose2d
        return self

    def __exit__(self, *args):
        if self.previous is not None:
            F.conv_transpose2d = self.previous; self.previous = None
