"""Round two: the production configurations and the fragility map.

1. GPTQ with group-128 scales (what GPTQ deployments actually use).
2. AWQ with per-layer alpha search scored by the calibration Hessian.
3. Attribution: quantize one transformer block at a time (3-bit, group-128
   RTN) and measure the perplexity damage each block alone causes.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantlab.pipeline import WeightPatcher, calibrate, load_model, named_conv1d, perplexity
from quantlab.quant import awq_search_then_rtn, gptq_quantize_grouped, quantize_rtn

OUT = ROOT / "assets" / "results.jsonl"


def log(rec):
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(rec, flush=True)


def main():
    model = load_model()
    patcher = WeightPatcher(model)
    print("calibrating...", flush=True)
    stats = calibrate(model)

    for bits in [4, 3, 2]:
        t0 = time.time()
        new = {name: gptq_quantize_grouped(patcher.original_T(name),
                                           stats[name]["H"], bits)
               for name, _ in named_conv1d(model)}
        patcher.apply(new)
        ppl, _ = perplexity(model)
        patcher.restore()
        log({"config": f"gptq_g128_{bits}", "ppl": round(ppl, 3),
             "s": round(time.time() - t0, 1)})

    for bits in [4, 3, 2]:
        t0 = time.time()
        new, alphas = {}, {}
        for name, _ in named_conv1d(model):
            wq, a = awq_search_then_rtn(patcher.original_T(name),
                                        stats[name]["absmean"],
                                        stats[name]["H"], bits)
            new[name], alphas[name] = wq, a
        patcher.apply(new)
        ppl, _ = perplexity(model)
        patcher.restore()
        from collections import Counter
        log({"config": f"awq_search_{bits}", "ppl": round(ppl, 3),
             "alpha_hist": dict(Counter(alphas.values())),
             "s": round(time.time() - t0, 1)})

    # fragility attribution: one block at a time, 3-bit group-128 RTN
    for i in range(12):
        t0 = time.time()
        names = [n for n, _ in named_conv1d(model) if n.startswith(f"h.{i}.")]
        new = {n: quantize_rtn(patcher.original_T(n), 3, group_size=128)
               for n in names}
        patcher.apply(new)
        ppl, _ = perplexity(model)
        patcher.restore()
        log({"config": f"block_{i}_only_3bit", "ppl": round(ppl, 3),
             "s": round(time.time() - t0, 1)})

    print("round two complete", flush=True)


if __name__ == "__main__":
    main()
