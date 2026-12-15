"""Compose the LiNE architecture figure with the same gripper render as Figure 1."""

from math import atan2, cos, sin
from pathlib import Path

import numpy as np
import pymupdf as pdf
from render_line_teaser import prepare
from render_line_visual_abstract import ASSETS, WORK, register_fonts
from report_line_three_way import OUT, read
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfgen.canvas import Canvas


def verify():
    """Guard the labels against accidental reuse for a different checkpoint."""
    cfg = read(OUT.parent / "config.json")
    selected = read(OUT.parent / "selection.json")
    assert cfg["version"] == selected["version"] == "v0.19B"
    assert cfg["parameters"] == 29142 and cfg["calls_per_step"] == 5 and not cfg["teacher_distillation"]
    assert (cfg["source_version"], cfg["source_step"], selected["step"]) == ("v0.19", 250, 500)
    assert (cfg["original_slots_per_update"], cfg["local_slots_per_update"]) == (2, 2)
    assert cfg["data_counts"] == {
        "public_garments": 15,
        "public_motions": 55,
        "robot_sources": 9,
        "procedural_sources": 18,
    }
    assert cfg["table_sources"] == 15 and cfg["optimizer"] == "AdamW"
    loss = cfg["losses"]
    assert loss["balanced_objective"]["acceleration_weight"] == 0.001 and loss["table_weight"] == 0.15
    assert loss["response"] == {
        "transport": 0.45,
        "edge_tail": 0.08,
        "force": 0.30,
        "extension": 1.15,
        "compression": 0.75,
        "min_delta_mm": 0.1,
    }
    assert read(OUT)["setup"]["methods"]["student"]["checkpoint_sha256"] == selected["sha256"]


def draw():
    verify()
    if not all((WORK / ("teaser-0." + ext)).exists() for ext in ["png", "npz"]):
        prepare(read(OUT))
    register_fonts(Path(__file__).read_text(encoding="utf8"))
    W, H = 1800, 1124
    stem = ASSETS / "line-v019b-architecture"
    c = Canvas(str(stem.with_suffix(".pdf")), pagesize=(W * 0.5, H * 0.5), invariant=True)
    c.scale(0.5, 0.5)
    c.setTitle("LiNE | Architecture and two-stage training")
    c.setSubject("LiNE v0.19B | Learned cloth optimization for robotic manipulation")
    c.setAuthor("LiNE")
    ink = "#102445"
    blue = "#1255D2"
    teal = "#007A70"
    orange = "#D5521D"
    gray = "#485F7D"
    muted = "#7992B5"
    rule = "#CBDBEB"
    pale = "#EFF6FF"
    mid = "#95B7ED"
    white = "#ffffff"

    def label(x, y, s, n=21, col=ink, f="Text", a="l", maxw=9999):
        w = fm.stringWidth(s, f, n)
        x = x - w * ({"l": 0, "c": 0.5, "r": 1}[a])
        assert w <= maxw, s
        assert x >= 0 and x + w < W and y < H and y >= n, (s, x, w)
        c.setFillColor(HexColor(col))
        c.setFont(f, n)
        c.drawString(x, H - y, s)

    def center(x, y, s, n=21, col=ink, f="Text", maxw=9999):
        label(x, y, s, n, col, f, "c", maxw)

    def fill(col):
        c.setFillColor(HexColor(col))

    def pen(col, w):
        c.setLineWidth(w)
        c.setLineCap(1)
        c.setLineJoin(1)
        c.setStrokeColor(HexColor(col))

    def rect(x, y, w, h, col, r=0):
        fill(col)
        c.roundRect(x, H - y - h, w, h, r, fill=1, stroke=0)

    def dot(x, y, r, col, border="", w=1):
        fill(col)
        if border:
            pen(border, w)
        c.circle(x, H - y, r, fill=1, stroke=int(bool(border)))

    def line(points, col=ink, w=2, dash=None):
        c.saveState()
        pen(col, w)
        if dash:
            c.setDash(dash)
        p = c.beginPath()
        p.moveTo(points[0][0], H - points[0][1])
        for x, y in points[1:]:
            p.lineTo(x, H - y)
        c.drawPath(p)
        c.restoreState()

    def poly(pts, col, border="", w=1):
        if border:
            pen(border, w)
        fill(col)
        p = c.beginPath()
        p.moveTo(pts[0][0], H - pts[0][1])
        for x, y in pts[1:]:
            p.lineTo(x, H - y)
        p.close()
        c.drawPath(p, fill=1, stroke=int(bool(border)))

    def arr(pts, col=blue, w=3, head=10, dash=None):
        x, y = pts[-1]
        x1, y1 = pts[-2]
        a = atan2(y - y1, x - x1)
        e = (x - head * cos(a), y - head * sin(a))
        line(pts[:-1] + [e], col, w, dash)
        poly(
            [
                (x, y),
                (e[0] + head * 0.53 * sin(a), e[1] - head * 0.53 * cos(a)),
                (e[0] - head * 0.53 * sin(a), e[1] + head * 0.53 * cos(a)),
            ],
            col,
        )

    def section(y, l, s, color):
        rect(42, y - 34, 44, 44, color, 10)
        center(64, y - 3, l, 26, white, "Black")
        label(102, y, s, 34, ink, "Bold")

    def span(x, y, x2, w=2, col=rule):
        line([(x, y), (x2, y)], col, w)

    def neuron(x, y):
        # Encoder hidden activations, two layers visualized with representative nodes.
        for a, b in [(x - 51, x), (x, x + 51)]:
            for j in range(-2, 3):
                for k in range(-2, 3):
                    line([(a, y + j * 21), (b, y + k * 21)], "#BCD0EE", 1.35)
        for j, col in enumerate([muted, blue, blue]):
            for k in range(-2, 3):
                dot(x + (j - 1) * 51, y + k * 21, 7, col, white, 1.6)

    def graph(x, y):
        # Triangulated local mesh patch with one highlighted one-ring.
        pts = {
            (i, j): (x + i * 37 + j * 12, y + j * 28 + 4 * np.sin(i * 1.8) - 4 * np.cos(j * 1.5))
            for j in range(-2, 3)
            for i in range(-2, 3)
        }
        v = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
        poly([pts[q] for q in v], "#C1EDE4")
        for (i, j), p in pts.items():
            for di, dj in v[:3]:
                if (i + di, j + dj) in pts:
                    line([p, pts[i + di, j + dj]], "#A4BDDD", 1.7)
        for k in v:
            line([pts[k], pts[0, 0]], teal, 3)
        for k, p in pts.items():
            dot(*p, 7 if k in v else 4.7, teal if k in v else "#7393BA", white, 1.5)
        dot(*pts[0, 0], 10, blue, white, 2.6)

    def update(x, y):
        outer = [(-73, 8), (-37, -21), (25, -25), (76, -9), (42, 23), (-20, 31)]
        outer = [(x + a, y + b) for a, b in outer]
        poly(outer, "#ECF4FF", mid, 1.7)
        q = (x + 13, y - 57)
        for j, v in enumerate(outer):
            line([v, (x, y)], mid, 1.5, [5, 5])
            line([v, q], blue, 1.7)
            dot(*v, 4.8, blue)
        dot(x, y, 6, white, muted, 2)
        arr([(x, y - 4), (x + 12, y - 48)], orange, 4, 11)
        dot(*q, 7, orange, white, 1)

    def garment(x, y):
        pts = [
            (-13, -30),
            (-32, -19),
            (-40, 0),
            (-24, 7),
            (-19, -2),
            (-20, 32),
            (20, 32),
            (19, -2),
            (24, 7),
            (40, 0),
            (32, -19),
            (13, -30),
            (6, -22),
            (-6, -22),
        ]
        poly([(x + a, y + b) for a, b in pts], "#DCEBFF", blue, 2.7)
        line([(x - 11, y + 3), (x - 12, y + 23)], "#8FB6EE", 2)
        line([(x + 6, y + 12), (x + 9, y + 29)], "#8FB6EE", 2)
        line([(x - 12, y - 24), (x - 7, y - 17), (x + 7, y - 17), (x + 12, y - 24)], blue, 2)

    def robot(x, y):
        poly([(x - 39, y + 22), (x - 15, y + 12), (x + 11, y + 23), (x - 11, y + 35)], "#B7E9E2", teal, 2)
        p = [(x + 27, y + 19), (x + 30, y - 9), (x + 7, y - 30), (x - 18, y - 16)]
        line(p, ink, 14)
        line(p, "#DDE8F6", 9)
        for q in p:
            dot(*q, 7, white, ink, 2.5)
            dot(*q, 2.8, ink)
        line([(x - 26, y + 2), (x - 26, y - 6), (x - 10, y - 6), (x - 10, y + 2)], ink, 3)
        arr([(x - 18, y + 17), (x - 18, y + 1)], orange, 2.5, 8)

    def glyph(x, y, j, col):
        if j == 0:
            line([(x - 27, y - 17), (x - 14, y + 3), (x - 3, y + 8), (x + 9, y + 3), (x + 23, y - 17)], col, 3)
            dot(x - 3, y + 8, 5, col)
            arr([(x + 21, y + 14), (x + 21, y - 5)], col, 2.5, 8)
        if j == 1:
            line([(x - 24, y - 3), (x - 6, y - 13), (x + 24, y - 8)], col, 3.2)
            line([(x - 24, y + 10), (x + 2, y + 3), (x + 24, y + 12)], col, 3.2)
            dot(x - 6, y - 13, 5, col)
            dot(x + 2, y + 3, 4, col)
        if j == 2:
            line([(x - 25, y + 10), (x + 26, y + 10)], col, 2, [4, 4])
            line([(x - 25, y + 5), (x - 12, y - 1), (x + 5, y + 3), (x + 25, y - 14)], col, 3)
            for p, q in [(-25, 5), (-12, -1), (5, 3), (25, -14)]:
                dot(x + p, y + q, 4, col)
        if j == 3:
            arr([(x - 26, y - 7), (x + 24, y - 7)], col, 3, 10)
            arr([(x - 26, y + 8), (x + 12, y + 8)], muted, 3, 9)
            line([(x + 15, y - 12), (x + 15, y + 14)], col, 1.7, [3, 4])
        if j == 4:
            line([(x - 23, y), (x + 23, y)], col, 3)
            for z in (-1, 1):
                dot(x + z * 23, y, 5, col)
                line([(x + z * 14, y - 12), (x + z * 14, y + 12)], muted, 2, [4, 4])
        if j == 5:
            for h in range(5):
                dot(x - 25 + 10 * h, y - 13 + 0.98 * h * h, 3.2, col)
            arr([(x + 24, y - 13), (x + 24, y + 14)], col, 3.1, 10)

    def widths(x, y, values, col, prefix=""):
        chunks = ([prefix] if prefix else []) + list(map(str, values))
        ww = [fm.stringWidth(v, "Bold" if not prefix else "Text", 21) for v in chunks]
        left = x - (sum(ww) + 30 * (len(values) - 1) + (13 if prefix else 0)) / 2
        for j, v in enumerate(chunks):
            label(left, y, v, 21, col, "Bold" if not prefix else "Text")
            left += ww[j]
            if j == 0 and prefix:
                left += 13
            elif j < len(chunks) - 1:
                arr([(left + 6, y - 7), (left + 24, y - 7)], col, 1.9, 6.3)
                left += 30

    # Title
    label(41, 77, "LiNE", 71, blue, "Black")
    line([(236, 29), (236, 83)], rule, 2)
    label(269, 71, "Architecture and two-stage training", 43, ink, "Bold")
    label(1757, 50, "ROBOTIC CLOTH MANIPULATION", 20, gray, "Bold", "r")
    label(1757, 79, "v0.19B", 23, blue, "Black", "r")
    span(42, 107, 1758)
    section(166, "A", "One physics step", blue)
    label(
        1757,
        163,
        "29,142 parameters    /    5 shared-weight passes    /    No post-correction",
        26,
        blue,
        "Bold",
        "r",
    )
    # Physical input, measured cloth state. Contact geometry enters via the energy gradient.
    x0, y0, width = 22, 236, 303
    h = width * 1240 / 1600
    c.drawImage(str(WORK / "teaser-0.png"), x0, H - y0 - h, width, h)
    with np.load(WORK / "teaser-0.npz") as f:
        coords = f["coords"] * width / 1600 + [x0, y0]
        cursor = int(f["cursor"])
    for col, w in [(white, 6), (orange, 3)]:
        line(coords[: cursor + 1], col, w)
        line(coords[cursor:], col, w, [6, 7])
    for jj, r in [(0, 4), (cursor, 7), (-1, 4)]:
        dot(*coords[jj], r, orange, white, 2)
    center(174, 227, "Cloth state", 26, ink, "Bold")
    center(174, 486, "Inertial prediction", 21, gray, "Bold")
    center(174, 514, "Gravity, elasticity", 21, gray)
    center(174, 540, "and contact forces", 21, gray)
    # Recurrent cell
    rect(337, 195, 1169, 314, pale, 19)
    for x in (626, 842, 1129):
        line([(x, 221), (x, 477)], rule, 1.6)
    for x, s in [(481, "Vertex features"), (733, "Encoder"), (987, "Residual GNN"), (1316, "Two output heads")]:
        center(x, 242, s, 25, ink, "Bold")
    arr([(295, 346), (354, 346)], blue, 3, 11)
    for i, (t, col) in enumerate(
        zip(["Energy gradient", "Prior gradient", "Prior update"], [blue, "#668CC5", teal])
    ):
        y = 302 + i * 43
        for j in range(3):
            rect(369 + j * 17, y - 15, 13, 19, col, 2.4)
        label(432, y, t, 20, ink, "Text", maxw=165)
    center(481, 440, "3 normalized vectors", 20, gray)
    center(481, 471, "9 channels per vertex", 20, blue, "Bold")
    neuron(733, 346)
    widths(733, 440, [9, 48, 48], blue)
    center(733, 471, "SiLU activation", 20, gray)
    graph(987, 346)
    center(987, 440, "Neighbor mean", 21, teal, "Bold")
    widths(987, 471, [48, 192, 48], gray, "MLP")
    for u in (626, 842):
        rect(u - 18, 330, 36, 32, pale)
        arr([(u - 17, 346), (u + 17, 346)], blue, 3, 11)
    line([(1099, 346), (1130, 346)], blue, 3)
    for y, a, b in [(296, "Direction", "Per vertex · tanh"), (396, "Scale per axis", "Vertex mean pooling")]:
        arr([(1130, 346), (1130, y), (1165, y)], blue, 3, 10)
        rect(1171, y - 37, 220, 76, white, 11)
        center(1281, y - 6, a, 22, blue, "Bold")
        center(1281, y + 22, b, 19, gray)
        arr([(1391, y), (1448, y), (1448, 346 + (24 if y > 346 else -24))], blue, 3, 10)
    widths(1316, 471, [48, 48, 3], gray, "Each MLP")
    dot(1448, 346, 20, blue)
    center(1448, 355, "×", 30, white, "Bold")
    arr([(1468, 346), (1556, 346)], blue, 3.3, 12)
    center(1644, 227, "Vertex update", 25, ink, "Bold")
    update(1644, 366)
    center(1644, 438, "Apply grasp targets", 21, ink, "Bold")
    center(1644, 470, "Save position and", 20, gray)
    center(1644, 496, "velocity after pass 5", 20, gray)
    # Loop through the same learned update
    line([(1644, 514), (1644, 552), (1218, 552)], blue, 3)
    dot(1644, 514, 4.5, blue)
    center(1048, 560, "Repeat after passes 1 to 4", 23, blue, "Bold")
    arr([(878, 552), (481, 552), (481, 515)], blue, 3, 11)
    center(
        1048, 594, "Recompute the energy gradient and carry forward the last gradient and displacement.", 20, gray
    )
    span(42, 622, 1758)
    # Joint training
    section(681, "B", "Two-stage training", teal)
    label(1757, 678, "AdamW    /    4 windows per update    /    No NeDO distillation", 23, teal, "Bold", "r")
    for x in (590, 1178):
        line([(x, 722), (x, 1039)], rule, 1.6)
    label(46, 750, "Mixed training data", 28, ink, "Bold")
    label(46, 785, "Sampling strategy from the v0.17 series", 20, gray)
    garment(92, 850)
    robot(92, 958)
    label(156, 834, "2 public windows", 23, blue, "Bold")
    label(156, 865, "15 garments, 55 VTO motions", 21, ink)
    label(156, 893, "HOOD + ContourCraft   /   4 steps each", 20, gray)
    label(156, 944, "2 generated windows", 23, teal, "Bold")
    label(156, 975, "9 robot tasks, 18 contact and 15 table scenes", 18.8, ink)
    label(156, 1003, "8 steps each", 20, gray)
    for x in (590, 1178):
        dot(x, 744, 24, white)
        arr([(x - 19, 744), (x + 19, 744)], teal, 3.5, 12)
    for x, tag, title, sub, col in [
        (630, "1", "Motion and contact", "v0.19    /    250 updates from v0.14C", teal),
        (1217, "2", "Response refinement", "v0.19B    /    500 additional updates", orange),
    ]:
        dot(x + 16, 741, 17, col)
        center(x + 16, 748, tag, 20, white, "Black")
        label(x + 48, 750, title, 28, ink, "Bold")
        label(x, 785, sub, 20, gray)
    rows = [
        ("Physical motion", "Energy, stretch and inertia"),
        ("Contact losses", "Self-contact, table and gripper"),
        ("VBD supervision", "Position and motion on valid intervals"),
        ("Directional progress", "Penalize progress below 85% of reference"),
        ("Local deformation", "Penalize edge ratios outside 0.75 to 1.15"),
        ("Force response", "Match free-flight center-of-mass motion"),
    ]
    for i, (s, t) in enumerate(rows):
        x = 630 if i < 3 else 1217
        y = 836 + i % 3 * 80
        col = teal if i < 3 else orange
        glyph(x + 32, y + 4, i, col)
        label(x + 80, y, s, 22, ink, "Bold", maxw=365)
        label(x + 80, y + 28, t, 19.5, gray, maxw=465)
        if i >= 3:
            label(1754, y, "Weight  " + ["0.45", "0.08", "0.30"][i - 3], 20, orange, "Bold", "r")
    span(42, 1059, 1758)
    label(45, 1100, "Stage 2", 21, orange, "Bold")
    label(144, 1100, "Retain the base losses, with two lower weights", 21, gray)
    label(773, 1100, "Acceleration", 21, ink, "Bold")
    widths(995, 1100, ["0.005", "0.001"], gray, "")
    label(1281, 1100, "Table contact", 21, ink, "Bold")
    widths(1505, 1100, ["0.50", "0.15"], gray, "")
    c.showPage()
    c.save()

    with pdf.open(stem.with_suffix(".pdf")) as doc:
        page = doc[0]
        page.get_pixmap(matrix=pdf.Matrix(4, 4), alpha=False).save(str(stem.with_suffix(".png")))
        page.get_pixmap(matrix=pdf.Matrix(1.5, 1.5), alpha=False).save(str(WORK / "architecture-preview.png"))


if __name__ == "__main__":
    draw()
