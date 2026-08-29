"""quantlab visuals, generated from assets/results.jsonl.

Palette: compression under lamplight. Indigo ground, violet for GPTQ,
magenta for RTN, mint for AWQ, amber for the fp32 reference.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"

BG = "#12101d"
PANEL = "#191627"
GRID = "#2b2745"
INK = "#e9e6f7"
FAINT = "#8b86a8"
VIOLET = "#a78bfa"
MAGENTA = "#f472b6"
MINT = "#6ee7b7"
AMBER = "#fbbf24"
RED = "#f87171"


def results():
    out = {}
    for line in (ASSETS / "results.jsonl").read_text().strip().split("\n"):
        r = json.loads(line)
        out[r["config"]] = r
    return out


def header(w, h, title, subtitle):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'font-family="Menlo, Consolas, monospace">',
        f'<rect width="{w}" height="{h}" fill="{BG}" rx="14"/>',
        f'<text x="46" y="52" fill="{INK}" font-size="21" font-weight="bold">{title}</text>',
        f'<text x="46" y="74" fill="{FAINT}" font-size="12.5" '
        f'font-family="Georgia, serif" font-style="italic">{subtitle}</text>',
    ]


# families: (config prefix, scale overhead in bits, color, label)
FAMILIES = [
    ("rtn_pertensor", 0.0, "#7d5b8f", "RTN, one scale per tensor"),
    ("rtn_perchannel", 0.042, MAGENTA, "RTN, per-channel scales"),
    ("rtn_group128", 0.25, "#fb923c", "RTN, group-128 scales"),
    ("gptq", 0.042, "#c4b5fd", "GPTQ, per-channel"),
    ("gptq_g128", 0.25, VIOLET, "GPTQ, group-128"),
    ("awq_search", 0.25, MINT, "AWQ, searched alpha"),
]


def render_pareto():
    res = results()
    fp32 = res["fp32"]["ppl"]
    W, H = 1160, 620
    px0, px1, py0, py1 = 110, W - 320, 120, H - 100

    def sx(bits):
        return px0 + (px1 - px0) * (bits - 1.8) / (8.6 - 1.8)

    lo, hi = np.log10(fp32 * 0.9), np.log10(2e5)

    def sy(ppl):
        return py1 - (py1 - py0) * (np.log10(ppl) - lo) / (hi - lo)

    s = header(W, H, "the compression cliff, and the ropes down it",
               "wikitext-2 perplexity (log scale) vs effective bits per weight "
               "for every method: below 4 bits, the algorithm is everything")
    for p in [30, 100, 1000, 10000, 100000]:
        s.append(f'<line x1="{px0}" y1="{sy(p):.0f}" x2="{px1}" y2="{sy(p):.0f}" '
                 f'stroke="{GRID}" stroke-width="1"/>')
        lab = f"{p:,}"
        s.append(f'<text x="{px0 - 10}" y="{sy(p) + 4:.0f}" fill="{FAINT}" '
                 f'font-size="10.5" text-anchor="end">{lab}</text>')
    for b in [2, 3, 4, 8]:
        s.append(f'<text x="{sx(b):.0f}" y="{py1 + 24}" fill="{FAINT}" '
                 f'font-size="11" text-anchor="middle">{b}-bit</text>')

    s.append(f'<line x1="{px0}" y1="{sy(fp32):.0f}" x2="{px1}" y2="{sy(fp32):.0f}" '
             f'stroke="{AMBER}" stroke-width="1.8" stroke-dasharray="6 5"/>')
    s.append(f'<text x="{px1 + 8}" y="{sy(fp32) + 4:.0f}" fill="{AMBER}" '
             f'font-size="11">fp32 · {fp32}</text>')

    ly = 120
    for prefix, overhead, col, label in FAMILIES:
        pts = []
        for bits in [8, 4, 3, 2]:
            key = f"{prefix}_{bits}"
            if key in res:
                pts.append((bits + overhead, res[key]["ppl"]))
        if not pts:
            continue
        pts.sort()
        poly = " ".join(f"{sx(b):.1f},{sy(p):.1f}" for b, p in pts)
        s.append(f'<polyline points="{poly}" fill="none" stroke="{col}" '
                 f'stroke-width="2.4" opacity="0.92" stroke-linejoin="round"/>')
        for b, p in pts:
            s.append(f'<circle cx="{sx(b):.1f}" cy="{sy(p):.1f}" r="4.4" fill="{col}"/>')
        s.append(f'<line x1="{px1 + 8}" y1="{ly + 24}" x2="{px1 + 30}" y2="{ly + 24}" '
                 f'stroke="{col}" stroke-width="3"/>')
        s.append(f'<text x="{px1 + 38}" y="{ly + 28}" fill="{INK}" font-size="10.5">'
                 f'{label}</text>')
        ly += 24

    best3 = min((res[k]["ppl"], k) for k in res if k.endswith("_3") and "block" not in k)
    s.append(f'<text x="{px0}" y="{H - 36}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             f'x-axis includes scale-storage overhead (group-128 pays +0.25 bits) · '
             f'best 3-bit rope: {best3[1]} at ppl {best3[0]:,}</text>')
    s.append("</svg>")
    (ASSETS / "pareto.svg").write_text("\n".join(s))
    print("pareto.svg")


def render_ladder():
    res = results()
    fp32 = res["fp32"]["ppl"]
    rungs = [
        ("rtn_pertensor_4", "one scale for a whole tensor (and a bit MORE)"),
        ("rtn_perchannel_3", "a scale per output channel"),
        ("gptq_3", "rounding order made to compensate"),
        ("rtn_group128_3", "a scale per 128 weights"),
        ("awq_search_3", "group scales tilted toward loud activations"),
        ("gptq_g128_3", "compensation AND fine scales"),
    ]
    rungs = [(k, d) for k, d in rungs if k in res]
    W, H = 1160, 150 + len(rungs) * 62
    s = header(W, H, "climbing down the 3-bit cliff",
               "each rung is one idea added; perplexity is the fall arrester "
               "(fp32 floor: " + str(fp32) + ")")
    hi = max(np.log10(res[k]["ppl"]) for k, _ in rungs)
    lo = np.log10(fp32)
    x0, bar_max = 460, 620
    for i, (k, desc) in enumerate(rungs):
        y = 128 + i * 62
        ppl = res[k]["ppl"]
        w = bar_max * (np.log10(ppl) - lo + 0.05) / (hi - lo + 0.05)
        t = i / max(1, len(rungs) - 1)
        col = MAGENTA if i == 0 else (VIOLET if i >= len(rungs) - 2 else "#fb923c")
        s.append(f'<text x="{x0 - 16}" y="{y + 5}" fill="{INK}" font-size="12.5" '
                 f'text-anchor="end">{k}</text>')
        s.append(f'<text x="{x0 - 16}" y="{y + 22}" fill="{FAINT}" font-size="10.5" '
                 f'text-anchor="end">{desc}</text>')
        s.append(f'<line x1="{x0}" y1="{y}" x2="{x0 + w:.0f}" y2="{y}" '
                 f'stroke="{col}" stroke-width="22" stroke-linecap="round" '
                 f'opacity="0.9"/>')
        s.append(f'<text x="{x0 + w + 14:.0f}" y="{y + 5}" fill="{col}" '
                 f'font-size="13" font-weight="bold">{ppl:,.0f}</text>')
    s.append(f'<text x="{x0}" y="{H - 30}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             'bar length is log-perplexity above the fp32 floor: shorter is better</text>')
    s.append("</svg>")
    (ASSETS / "ladder.svg").write_text("\n".join(s))
    print("ladder.svg")


def render_fragility():
    res = results()
    fp32 = res["fp32"]["ppl"]
    blocks = [(i, res[f"block_{i}_only_3bit"]["ppl"]) for i in range(12)
              if f"block_{i}_only_3bit" in res]
    if not blocks:
        print("no attribution data yet, skipping fragility")
        return
    W, H = 1160, 440
    px0, px1, py1 = 110, W - 60, H - 130
    s = header(W, H, "which layers can take the hit",
               "quantize ONE transformer block to 3 bits (group-128 RTN), leave "
               "the other eleven in fp32, measure the damage alone")
    hi = max(p for _, p in blocks)
    band = (px1 - px0) / 12
    for i, ppl in blocks:
        x = px0 + band * (i + 0.5)
        frac = (ppl - fp32) / (hi - fp32 + 1e-9)
        h = 24 + 170 * frac
        col = MINT if frac < 0.25 else ("#fb923c" if frac < 0.6 else RED)
        s.append(f'<line x1="{x:.0f}" y1="{py1}" x2="{x:.0f}" y2="{py1 - h:.0f}" '
                 f'stroke="{col}" stroke-width="26" stroke-linecap="round" '
                 f'opacity="0.9"/>')
        s.append(f'<text x="{x:.0f}" y="{py1 - h - 12:.0f}" fill="{col}" '
                 f'font-size="11" text-anchor="middle">{ppl:.1f}</text>')
        s.append(f'<text x="{x:.0f}" y="{py1 + 22}" fill="{INK}" font-size="11.5" '
                 f'text-anchor="middle">L{i}</text>')
    # the baseline is the floor the bars rise from
    s.append(f'<line x1="{px0 - 10}" y1="{py1 + 2}" x2="{px1 + 10}" y2="{py1 + 2}" '
             f'stroke="{AMBER}" stroke-width="1.4" stroke-dasharray="5 5"/>')
    s.append(f'<text x="{px1 + 10}" y="{py1 + 36}" fill="{AMBER}" font-size="10.5" '
             f'text-anchor="end">floor = fp32 baseline {fp32}</text>')
    worst = max(blocks, key=lambda t: t[1])
    s.append(f'<text x="{px0}" y="{H - 36}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             'the damage is spread thin: even the worst block alone '
             f'(L{worst[0]}) costs only {(worst[1] / fp32 - 1) * 100:.0f}% over baseline. '
             'the cliff is a team effort, but the mid-stack (L4-L6) is roughly '
             'twice as sensitive as the late blocks</text>')
    s.append("</svg>")
    (ASSETS / "fragility.svg").write_text("\n".join(s))
    print("fragility.svg")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in {"pareto": render_pareto, "ladder": render_ladder,
                     "fragility": render_fragility}.items():
        if which in ("all", name):
            fn()
