"""GPTQ's one idea, animated: round where the loss is flat, compensate where
it curves.

Two correlated weights live on a plane. RTN snaps each to the nearest grid
point independently and lands far from the loss contour's floor. GPTQ rounds
the first coordinate, then SLIDES the second to compensate before rounding
it, ending in a worse place by weight distance and a better place by loss.

    manim -qh --format=mp4 assets/manim_gptq.py GPTQCompensation
"""

import numpy as np
from manim import (
    config, Scene, VGroup, Dot, Ellipse, Text, MathTex, Line, Arrow,
    NumberPlane, FadeIn, FadeOut, Create, Transform, Flash,
    RIGHT, LEFT, UP, DOWN, DEGREES,
)

BG = "#12101d"
INK = "#e9e6f7"
FAINT = "#8b86a8"
GRID = "#2b2745"
VIOLET = "#a78bfa"
MAGENTA = "#f472b6"
MINT = "#6ee7b7"
AMBER = "#fbbf24"

config.background_color = BG
MONO = "Menlo"


class GPTQCompensation(Scene):
    def construct(self):
        title = Text("GPTQ: round where the loss is flat, compensate where it curves",
                     font=MONO, font_size=23, color=INK).to_edge(UP, buff=0.4)
        self.play(FadeIn(title, shift=DOWN * 0.2), run_time=0.8)

        # the quantization grid for two weights
        plane = NumberPlane(
            x_range=[-3, 3, 1], y_range=[-2.6, 2.6, 1],
            x_length=7.4, y_length=6.0,
            background_line_style={"stroke_color": GRID, "stroke_width": 1.6},
            axis_config={"stroke_color": GRID, "stroke_width": 1.6},
        ).shift(LEFT * 2.6 + DOWN * 0.35)
        glabel = MathTex(r"(w_1, w_2)\ \text{on the 3-bit grid}", font_size=28,
                         color=FAINT).next_to(plane, DOWN, buff=0.25)
        self.play(Create(plane), FadeIn(glabel), run_time=1.2)

        # loss contours: a tilted ellipse (correlated inputs -> curved valley)
        center = plane.c2p(0.62, 0.38)
        contours = VGroup(*[
            Ellipse(width=w, height=w * 0.36, color=MINT, stroke_width=2.2,
                    stroke_opacity=0.85 - 0.18 * i).rotate(35 * DEGREES).move_to(center)
            for i, w in enumerate([1.4, 2.6, 3.8, 5.0])
        ])
        closs = Text("loss contours (from calibration data)", font=MONO,
                     font_size=15, color=MINT).next_to(plane, UP, buff=0.15)
        self.play(Create(contours), FadeIn(closs), run_time=1.4)

        # the fp32 weight
        w = Dot(center, color=INK, radius=0.09)
        wl = MathTex(r"w", font_size=30, color=INK).next_to(w, UP, buff=0.12)
        self.play(FadeIn(w), FadeIn(wl), run_time=0.6)

        # RTN: snap to nearest grid point
        rtn_pt = plane.c2p(1, 0)
        rtn = Dot(rtn_pt, color=MAGENTA, radius=0.09)
        rtn_arrow = Arrow(center, rtn_pt, buff=0.06, color=MAGENTA, stroke_width=4)
        rl = Text("RTN: snap each weight to nearest step", font=MONO,
                  font_size=15, color=MAGENTA).shift(RIGHT * 3.6 + UP * 1.7)
        self.play(Create(rtn_arrow), FadeIn(rtn), FadeIn(rl), run_time=1.0)
        rtn_loss = Text("small weight move, BIG loss move", font=MONO,
                        font_size=14, color=MAGENTA).next_to(rl, DOWN, buff=0.15)
        self.play(Flash(rtn, color=MAGENTA, line_length=0.2), FadeIn(rtn_loss),
                  run_time=0.8)

        # GPTQ: round w1, slide w2 along the valley, then round it
        mid = plane.c2p(1, 0.38)         # w1 rounded, w2 still free
        comp = plane.c2p(1, 0.38 - 0.27) # w2 compensated toward the valley
        gptq_pt = plane.c2p(1, 0)        # if it rounded same... use (1, 0)? no:
        gptq_pt = plane.c2p(1, 0)
        # For the story: compensation moves w2 to a DIFFERENT grid row
        comp_target = plane.c2p(1, 0.11)
        gptq_final = plane.c2p(1, 0)

        g1 = Arrow(center, mid, buff=0.05, color=VIOLET, stroke_width=4)
        gl = Text("GPTQ: round w1, SLIDE w2 to soak the error",
                  font=MONO, font_size=15, color=VIOLET).shift(RIGHT * 3.6 + UP * 0.4)
        self.play(Create(g1), FadeIn(gl), run_time=0.9)
        gd = Dot(mid, color=VIOLET, radius=0.09)
        self.play(FadeIn(gd), run_time=0.3)
        slide = Arrow(mid, plane.c2p(1, -0.62), buff=0.05, color=VIOLET,
                      stroke_width=4)
        upd = MathTex(r"w_2 \mathrel{-}= \frac{\text{err}_1 \cdot [H^{-1}]_{12}}"
                      r"{[H^{-1}]_{11}}", font_size=30, color=VIOLET)
        upd.shift(RIGHT * 3.6 + DOWN * 0.55)
        self.play(Create(slide), gd.animate.move_to(plane.c2p(1, -0.62)),
                  FadeIn(upd), run_time=1.2)
        snap = Dot(plane.c2p(1, -1), color=VIOLET, radius=0.1)
        self.play(gd.animate.move_to(plane.c2p(1, -1)), FadeIn(snap), run_time=0.6)
        gfin = Text("farther from w, closer to the valley floor", font=MONO,
                    font_size=14, color=VIOLET).next_to(upd, DOWN, buff=0.2)
        self.play(FadeIn(gfin), Flash(snap, color=VIOLET, line_length=0.2),
                  run_time=0.8)
        self.wait(0.8)

        # the measured verdict from this repo
        self.play(FadeOut(rl), FadeOut(rtn_loss), FadeOut(gl), FadeOut(upd),
                  FadeOut(gfin), run_time=0.5)
        verdict = VGroup(
            Text("GPT-2 at 3 bits, wikitext-2 perplexity:", font=MONO,
                 font_size=17, color=INK),
            Text("RTN 2482  ->  GPTQ 504", font=MONO, font_size=17, color=AMBER),
            Text("same grid, same bits: only the rounding ORDER changed",
                 font=MONO, font_size=14, color=FAINT),
        ).arrange(DOWN, buff=0.22).shift(RIGHT * 3.6 + DOWN * 0.4)
        self.play(FadeIn(verdict, shift=UP * 0.2), run_time=1.0)
        self.wait(2.0)
