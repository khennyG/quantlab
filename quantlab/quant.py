"""Quantization from first principles: RTN, GPTQ, and AWQ-style scaling.

All three methods produce fake-quantized weights (quantize, then dequantize
back to fp32) so quality can be measured with the unmodified model code. The
algorithms are the point; the papers' math is implemented here, not imported.
"""

import torch


def quantize_rtn(w, bits, per_channel=True, group_size=None):
    """Round-to-nearest, symmetric. w: (out, in) or Conv1D (in, out); the
    channel axis is the LAST one's complement: scales are per row of `w` as
    passed, so pass weights so that rows are output channels.

    group_size: if set, scales are computed per contiguous group of that many
    input columns within each row (finer than per-channel).
    """
    qmax = 2 ** (bits - 1) - 1
    if group_size:
        out, inn = w.shape
        assert inn % group_size == 0
        g = w.reshape(out, inn // group_size, group_size)
        scale = g.abs().amax(dim=-1, keepdim=True) / qmax
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        q = torch.clamp(torch.round(g / scale), -qmax, qmax)
        return (q * scale).reshape(out, inn)
    dim = -1 if per_channel else None
    if dim is None:
        scale = w.abs().max() / qmax
        scale = scale if scale > 0 else torch.tensor(1.0)
    else:
        scale = w.abs().amax(dim=dim, keepdim=True) / qmax
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q * scale


@torch.no_grad()
def gptq_quantize(w, H, bits, block_size=128, percdamp=0.01):
    """GPTQ (Frantar et al. 2022), the real algorithm.

    w: (out, in) weight, H: (in, in) Hessian proxy 2*sum(x x^T) from
    calibration. Quantizes columns one at a time in blocks; after fixing each
    column, the still-unquantized columns absorb the rounding error, weighted
    by the inverse Hessian, so later columns compensate for earlier mistakes.
    Returns the fake-quantized weight.
    """
    w = w.clone().float()
    out, inn = w.shape
    qmax = 2 ** (bits - 1) - 1

    H = H.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    w[:, dead] = 0

    damp = percdamp * torch.diag(H).mean()
    H += torch.eye(inn) * damp

    # Cholesky of the inverse, upper triangular: Hinv's structure gives the
    # per-column error propagation weights.
    Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    scale = w.abs().amax(dim=1, keepdim=True) / qmax  # per-row symmetric
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)

    for b0 in range(0, inn, block_size):
        b1 = min(b0 + block_size, inn)
        W_blk = w[:, b0:b1].clone()
        Err = torch.zeros_like(W_blk)
        Hinv_blk = Hinv[b0:b1, b0:b1]

        for j in range(b1 - b0):
            col = W_blk[:, j]
            d = Hinv_blk[j, j]
            q = torch.clamp(torch.round(col / scale[:, 0]), -qmax, qmax) * scale[:, 0]
            err = (col - q) / d
            W_blk[:, j] = q
            if j + 1 < b1 - b0:
                W_blk[:, j + 1:] -= err.unsqueeze(1) @ Hinv_blk[j, j + 1:].unsqueeze(0)
            Err[:, j] = err

        w[:, b0:b1] = W_blk
        if b1 < inn:
            w[:, b1:] -= Err @ Hinv[b0:b1, b1:]

    return w


@torch.no_grad()
def awq_scale_then_rtn(w, act_absmean, bits, alpha=0.5, group_size=128):
    """AWQ's core idea (Lin et al. 2023): channels that see large activations
    matter more, so shrink their quantization burden. Scale input channel i by
    s_i = act_i^alpha (normalized), quantize W*s^-1... equivalently fold s into
    the weight before RTN and back out after, protecting salient channels.

    w: (out, in), act_absmean: (in,) mean |activation| per input channel.
    """
    s = act_absmean.clamp(min=1e-5) ** alpha
    s = s / s.mean()
    w_scaled = w * s.unsqueeze(0)          # salient channels grow...
    wq = quantize_rtn(w_scaled, bits, group_size=group_size)
    return wq / s.unsqueeze(0)             # ...and shrink back after rounding


@torch.no_grad()
def gptq_quantize_grouped(w, H, bits, group_size=128, block_size=128, percdamp=0.01):
    """GPTQ with group-wise scales, the production configuration: error
    propagation from the paper plus a fresh scale every `group_size` columns,
    computed from the error-compensated weights at group entry."""
    w = w.clone().float()
    out, inn = w.shape
    qmax = 2 ** (bits - 1) - 1

    H = H.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    w[:, dead] = 0
    H += torch.eye(inn) * (percdamp * torch.diag(H).mean())
    Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    scale = torch.ones(out)
    for b0 in range(0, inn, block_size):
        b1 = min(b0 + block_size, inn)
        W_blk = w[:, b0:b1].clone()
        Err = torch.zeros_like(W_blk)
        Hinv_blk = Hinv[b0:b1, b0:b1]
        for j in range(b1 - b0):
            col_abs = b0 + j
            if col_abs % group_size == 0:  # fresh scale for the new group
                g1 = min(col_abs + group_size, inn)
                scale = w[:, col_abs:g1].abs().amax(dim=1) / qmax
                scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            col = W_blk[:, j]
            d = Hinv_blk[j, j]
            q = torch.clamp(torch.round(col / scale), -qmax, qmax) * scale
            err = (col - q) / d
            W_blk[:, j] = q
            if j + 1 < b1 - b0:
                W_blk[:, j + 1:] -= err.unsqueeze(1) @ Hinv_blk[j, j + 1:].unsqueeze(0)
            Err[:, j] = err
        w[:, b0:b1] = W_blk
        if b1 < inn:
            w[:, b1:] -= Err @ Hinv[b0:b1, b1:]
    return w


@torch.no_grad()
def awq_search_then_rtn(w, act_absmean, H, bits, group_size=128,
                        alphas=(0.0, 0.25, 0.5, 0.75, 1.0)):
    """AWQ as the paper actually does it: search the scaling exponent per
    layer. Candidates are scored analytically with the calibration Hessian:
    expected output MSE of a weight perturbation dW is tr(dW H dW^T)."""
    best, best_err = None, None
    for a in alphas:
        wq = awq_scale_then_rtn(w, act_absmean, bits, alpha=a,
                                group_size=group_size) if a > 0 else \
             quantize_rtn(w, bits, group_size=group_size)
        d = (wq - w).float()
        err = ((d @ H.float()) * d).sum()
        if best_err is None or err < best_err:
            best, best_err, best_a = wq, err, a
    return best, best_a
