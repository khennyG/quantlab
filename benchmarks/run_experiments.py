"""The full grid: every method at every bit-width, one fixed eval protocol.

Writes one JSON line per configuration to assets/results.jsonl as it goes, so
a crash loses nothing and progress is watchable with tail -f.
"""

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantlab.pipeline import WeightPatcher, calibrate, load_model, named_conv1d, perplexity
from quantlab.quant import awq_scale_then_rtn, gptq_quantize, quantize_rtn

OUT = ROOT / "assets" / "results.jsonl"


def log(rec):
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(rec, flush=True)


def main():
    model = load_model()
    patcher = WeightPatcher(model)

    t0 = time.time()
    ppl, n_tok = perplexity(model)
    log({"config": "fp32", "ppl": round(ppl, 3), "eval_tokens": n_tok,
         "s": round(time.time() - t0, 1)})

    print("calibrating (32 x 512 tokens, hooks on every Conv1D)...", flush=True)
    t0 = time.time()
    stats = calibrate(model)
    print(f"calibration done in {time.time() - t0:.0f}s", flush=True)

    def run(config, weight_fn):
        t0 = time.time()
        new = {name: weight_fn(name) for name, _ in named_conv1d(model)}
        t_q = time.time() - t0
        patcher.apply(new)
        ppl, _ = perplexity(model)
        patcher.restore()
        log({"config": config, "ppl": round(ppl, 3),
             "quant_s": round(t_q, 1), "s": round(time.time() - t0, 1)})

    for bits in [8, 4]:
        run(f"rtn_pertensor_{bits}",
            lambda n, b=bits: quantize_rtn(patcher.original_T(n), b, per_channel=False))
    for bits in [8, 4, 3, 2]:
        run(f"rtn_perchannel_{bits}",
            lambda n, b=bits: quantize_rtn(patcher.original_T(n), b))
    for bits in [4, 3, 2]:
        run(f"rtn_group128_{bits}",
            lambda n, b=bits: quantize_rtn(patcher.original_T(n), b, group_size=128))
    for bits in [4, 3, 2]:
        run(f"gptq_{bits}",
            lambda n, b=bits: gptq_quantize(patcher.original_T(n),
                                            stats[n]["H"], b))
    for bits in [4, 3, 2]:
        run(f"awq_g128_{bits}",
            lambda n, b=bits: awq_scale_then_rtn(patcher.original_T(n),
                                                 stats[n]["absmean"], b))

    print("grid complete", flush=True)


if __name__ == "__main__":
    main()
