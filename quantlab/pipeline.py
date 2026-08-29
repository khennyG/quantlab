"""Calibration, evaluation, and weight surgery for GPT-2 quantization.

Calibration runs 32 sequences of 512 tokens through the fp32 model with hooks
on every Conv1D input, accumulating the GPTQ Hessian proxy H = 2 sum(x x^T)
and the AWQ activation statistic mean|x| per input channel.

Evaluation is strided perplexity on wikitext-2 test: block 1024, stride 512,
scored on the non-overlapping half of each window. Protocol fixed across every
method so numbers compare.
"""

from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# every quantizable Conv1D in a GPT-2 block
TARGETS = ["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]


def load_model():
    model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    torch.set_num_threads(4)
    return model


def named_conv1d(model):
    for i, block in enumerate(model.transformer.h):
        for t in TARGETS:
            mod = block
            for part in t.split("."):
                mod = getattr(mod, part)
            yield f"h.{i}.{t}", mod


@torch.no_grad()
def calibrate(model, n_seq=32, seq_len=512, seed=0):
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    text = (DATA / "wikitext2_train.txt").read_text()
    ids = tok(text[: 4_000_000], return_tensors="pt").input_ids[0]
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(ids) - seq_len - 1, n_seq)

    stats = {name: {"H": torch.zeros(m.weight.shape[0], m.weight.shape[0]),
                    "absmean": torch.zeros(m.weight.shape[0]), "n": 0}
             for name, m in named_conv1d(model)}
    hooks = []

    def make_hook(name):
        def hook(module, inputs, output):
            x = inputs[0].reshape(-1, inputs[0].shape[-1]).float()  # (N, in)
            st = stats[name]
            st["H"] += 2.0 * (x.T @ x)
            st["absmean"] += x.abs().sum(dim=0)
            st["n"] += x.shape[0]
        return hook

    for name, mod in named_conv1d(model):
        hooks.append(mod.register_forward_hook(make_hook(name)))
    for s in starts:
        model(ids[s : s + seq_len].unsqueeze(0))
    for h in hooks:
        h.remove()
    for st in stats.values():
        st["absmean"] /= st["n"]
    return stats


@torch.no_grad()
def perplexity(model, max_chars=140_000, block=1024, stride=512):
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    text = (DATA / "wikitext2_test.txt").read_text()[:max_chars]
    ids = tok(text, return_tensors="pt").input_ids[0]
    nll, count = 0.0, 0
    for start in range(0, len(ids) - 1, stride):
        end = min(start + block, len(ids))
        window = ids[start:end]
        logits = model(window.unsqueeze(0)).logits[0]
        # score only the tokens whose context is at least `stride` long
        # (the second half of each window), except the very first window
        score_from = 0 if start == 0 else block - stride
        lp = torch.log_softmax(logits[:-1], dim=-1)
        targets = window[1:]
        take = lp[score_from:, :].gather(1, targets[score_from:].unsqueeze(1))
        nll -= take.sum().item()
        count += take.numel()
        if end == len(ids):
            break
    return float(np.exp(nll / count)), count


class WeightPatcher:
    """Swap fake-quantized weights in and out of the live model."""

    def __init__(self, model):
        self.model = model
        self.originals = {name: m.weight.data.clone()
                          for name, m in named_conv1d(model)}
        self.modules = dict(named_conv1d(model))

    def apply(self, new_weights):
        """new_weights: {name: (out, in) tensor} in row=output orientation."""
        for name, w in new_weights.items():
            self.modules[name].weight.data = w.T.contiguous()  # Conv1D is (in, out)

    def restore(self, names=None):
        for name in (names or self.originals):
            self.modules[name].weight.data = self.originals[name].clone()

    def original_T(self, name):
        """Original weight as (out, in): rows are output channels."""
        return self.originals[name].T.contiguous()
