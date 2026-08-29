"""Quantization correctness: bounds, invariances, and the GPTQ claim itself.

The GPTQ test is the one that matters: on correlated inputs, error-propagating
quantization must reconstruct layer OUTPUTS better than round-to-nearest at
the same bit width, even though its weights are further from the originals.
That output-vs-weights distinction is the entire insight of the paper.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from quantlab.quant import awq_scale_then_rtn, gptq_quantize, quantize_rtn

torch.manual_seed(0)


def test_rtn_bounds():
    w = torch.randn(64, 128)
    for bits in [8, 4, 3, 2]:
        wq = quantize_rtn(w, bits)
        qmax = 2 ** (bits - 1) - 1
        scale = w.abs().amax(dim=-1, keepdim=True) / qmax
        # every value is a multiple of its row scale, within qmax steps
        steps = wq / scale
        assert torch.allclose(steps, torch.round(steps), atol=1e-4)
        assert steps.abs().max() <= qmax + 1e-4
        # 8-bit should be nearly lossless
        if bits == 8:
            assert (wq - w).abs().max() < scale.max() * 0.51
    print("  ok  RTN: on-grid, in-range, 8-bit near-lossless")


def test_gptq_beats_rtn_on_outputs():
    # correlated inputs: the regime GPTQ exploits
    torch.manual_seed(1)
    n, inn, out = 2048, 256, 128
    mix = torch.randn(inn, inn) * 0.3 + torch.eye(inn)
    x = torch.randn(n, inn) @ mix
    w = torch.randn(out, inn) * 0.5
    H = 2.0 * (x.T @ x)

    y_ref = x @ w.T
    for bits in [4, 3]:
        w_rtn = quantize_rtn(w, bits)
        w_gptq = gptq_quantize(w, H, bits)
        err_rtn = (x @ w_rtn.T - y_ref).pow(2).mean()
        err_gptq = (x @ w_gptq.T - y_ref).pow(2).mean()
        ratio = err_rtn / err_gptq
        assert ratio > 1.5, f"GPTQ not beating RTN at {bits} bits: {ratio:.2f}x"
        # and the weights themselves are FURTHER from the originals
        wdist_rtn = (w_rtn - w).pow(2).mean()
        wdist_gptq = (w_gptq - w).pow(2).mean()
        print(f"  ok  GPTQ {bits}-bit: output error {ratio:.1f}x lower than RTN, "
              f"weight distance {wdist_gptq / wdist_rtn:.1f}x HIGHER (the paper's point)")
        assert wdist_gptq > wdist_rtn


def test_awq_protects_salient_channels():
    torch.manual_seed(2)
    inn, out = 256, 128
    w = torch.randn(out, inn) * 0.5
    act = torch.ones(inn)
    act[:8] = 50.0  # eight channels carry huge activations
    x = torch.randn(1024, inn) * act

    w_rtn = quantize_rtn(w, 3, group_size=128)
    w_awq = awq_scale_then_rtn(w, act, 3, group_size=128)
    y = x @ w.T
    err_rtn = (x @ w_rtn.T - y).pow(2).mean()
    err_awq = (x @ w_awq.T - y).pow(2).mean()
    assert err_awq < err_rtn, "AWQ scaling failed to help on salient channels"
    print(f"  ok  AWQ 3-bit: output error {err_rtn / err_awq:.1f}x lower than plain "
          "RTN when 8 channels dominate activations")


if __name__ == "__main__":
    test_rtn_bounds()
    test_gptq_beats_rtn_on_outputs()
    test_awq_protects_salient_channels()
    print("all quantization tests passed")
