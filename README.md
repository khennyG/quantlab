# quantlab

Post-training quantization implemented from the papers, not imported: round-
to-nearest at every scale granularity, GPTQ with the full Hessian machinery
([Frantar et al. 2022, arXiv:2210.17323](https://arxiv.org/abs/2210.17323)),
and AWQ-style activation-aware scaling with per-layer search
([Lin et al. 2023, arXiv:2306.00978](https://arxiv.org/abs/2306.00978)). All of it applied to GPT-2, all of it measured on
one fixed wikitext-2 protocol, 34 full evaluations, including the configs
that failed and the comparison I got wrong the first time.

![The compression cliff](assets/pareto.svg)

The headline: **4-bit GPTQ with group-128 scales reaches perplexity 28.5
against the fp32 baseline's 26.2**, an 8x memory cut for a 9% quality tax. At
3 bits the same method is the only one still standing (112 versus 2,482 for
naive per-channel rounding). At 2 bits everything dies, and the numbers
saying so are in the table too.

## The one idea GPTQ actually is

![GPTQ compensation animated](assets/gptq.gif)

Rounding error is a move in weight space, but damage is measured in loss
space, and the loss surface around a trained layer is a tilted valley (the
tilt is activation correlation, estimated from calibration data as
H = 2 X X&#7488;). RTN snaps every weight independently and takes whatever loss hit
the grid dictates. GPTQ rounds one column at a time and slides the not-yet-
rounded columns along the valley to absorb each error before they round. The
result is provably worse by weight distance and dramatically better by loss,
which my test suite verifies directly: at 4 bits, GPTQ's outputs are 2x more
accurate than RTN's while its weights sit 2.5x further from the originals.
(Animation source: [assets/manim_gptq.py](assets/manim_gptq.py), video in
[assets/gptq.mp4](assets/gptq.mp4).)

## What a fair comparison took

My first grid had a confound I only caught staring at the results: my GPTQ
used one scale per output channel while my best RTN used a scale per 128
weights, so "GPTQ vs RTN" was really "algorithm vs scale granularity," and
granularity was winning (group-128 RTN at 183 beat per-channel GPTQ at 504).
The fix was implementing what production GPTQ deployments actually run,
error compensation AND grouped scales, and that configuration wins everything:

![Climbing down the cliff](assets/ladder.svg)

Every rung is one idea. Scale granularity is worth more than I expected
(2,482 to 183 on its own). The compensation trick is worth 5x at matched
granularity (2,482 to 504). Stacked, they land at 112. The lesson I'd repeat
to anyone benchmarking quantizers: the quantization grid and the rounding
policy are separate axes, and comparing across both at once produces
conclusions that are half method, half accounting.

## AWQ, honestly

Activation-aware scaling with the paper's fixed alpha of 0.5 made things
WORSE on GPT-2 than plain grouped rounding (245 vs 183 at 3 bits). The paper
searches alpha per layer, so I did too, scoring candidates analytically with
the same calibration Hessian GPTQ uses (expected output MSE of a weight
change dW is tr(dW H dW&#7488;), no extra forward passes needed). The search chose
a gentle alpha of 0.25 for 40 of 48 layers and improved AWQ to 143, better
than plain grouping, still behind GPTQ. At 2 bits the proxy actively misleads
(the search made things worse), which is worth knowing: analytic proxies for
loss damage stop correlating once quantization noise stops being a
perturbation.

## Which layers can take the hit

![Layer fragility](assets/fragility.svg)

I expected a load-bearing layer. There isn't one: quantizing any single block
to 3 bits costs between 5% and 12% perplexity, with the mid-stack (L4 to L6)
roughly twice as sensitive as the late blocks. The cliff is a collective
phenomenon, which is exactly why whole-model methods like GPTQ matter more
than layer triage at this scale.

## Scoreboard

| method | 8-bit | 4-bit | 3-bit | 2-bit |
|---|---|---|---|---|
| RTN, per-tensor | 29.8 | 9,626 | | |
| RTN, per-channel | 26.2 | 42.4 | 2,482 | 6,787 |
| RTN, group-128 | | 31.6 | 183 | 18,855 |
| GPTQ, per-channel | | 32.9 | 504 | 48,598 |
| **GPTQ, group-128** | | **28.5** | **112** | 17,835 |
| AWQ, searched alpha | | 30.8 | 143 | 217,724 |

fp32 baseline: **26.2**. Protocol: wikitext-2 test, block 1024, stride 512,
scoring only tokens with at least 512 tokens of context, identical for every
cell. Effective bits differ slightly per column (group-128 pays +0.25 bits of
scale storage; the Pareto chart accounts for it).

## Running it

```bash
pip install numpy torch "transformers==4.44.2" pandas pyarrow
python tests/test_quant.py            # algorithm invariants, incl. GPTQ vs RTN
python benchmarks/run_experiments.py  # the base grid (about an hour on CPU)
python benchmarks/run_experiments2.py # grouped GPTQ, searched AWQ, attribution
python assets/make_visuals.py         # every chart, from the logged results
```

## Where this sits

Fourth in the from-scratch ML systems series:
[ember](https://github.com/Kenny0bi/ember) built autograd,
[forge-lm](https://github.com/Kenny0bi/forge-lm) studied training,
[tinyserve-engine](https://github.com/Kenny0bi/tinyserve-engine) built
inference (and its INT8 was the naive per-channel RTN this project outgrew).
The pattern I keep finding: the paper's headline idea is real, but half the
production win lives in the unglamorous accounting around it.
