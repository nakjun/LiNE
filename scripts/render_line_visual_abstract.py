"""Build the LiNE visual abstract from stored evaluation geometry and audited metrics."""
import json
from pathlib import Path
from statistics import median

import numpy as np
import pyvista as pv
import pymupdf
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from render_nedo_robot_demo import RobotGeometry
from run_nedo_robot_demo import load_mujoco, to_world
from run_nedo_robot_dangle import SCENE as DANGLE
from run_nedo_robot_skirt import SCENE as SKIRT
from run_nedo_robot_tshirt_lift import SCENE as SHIRT
from run_nedo_robot_four_layer import OUTPUT as SQUARE, probe_columns

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "docs/benchmarks/v0.19b-500"
RUN = ROOT / "outputs/line-v019b/test-500"
WORK = ROOT / "outputs/line-visual"
ASSETS = ROOT / "docs/assets"
SCENES = [
    ("robot-tshirt-neck-lift", SHIRT, 1.65, "#ff9b07", (.23, -1.8, 1.15), "Neckline pull"),
    ("robot-dangle", DANGLE, 1.50, "#00b59c", (1.3, -.6, .42), "Single-point lift"),
    ("robot-skirt", SKIRT, 3.50, "#f22b78", (1.8, -.33, .52), "Skirt lift"),
    ("robot-square", SQUARE, 1.10, "#0689f6", (-1.8, -.28, 1.12), "Bimanual fold"),
]
TIMES = [0., 1.5, 3., 4.5, 6.]


def geometry(path):
    with np.load(path / "rollout.npz") as data:
        return {k: data[k] for k in ("student_positions", "faces", "qpos", "time_s")}


def frame(data, sec):
    ix = int(np.abs(data["time_s"] - sec).argmin())
    assert abs(data["time_s"][ix] - sec) < 1e-5
    return ix


def render(data, name, sec, color, direction, scene=None):
    i = frame(data, sec)
    cloth = to_world(data["student_positions"][i])
    triangles = np.column_stack((np.full(len(data["faces"]), 3), data["faces"])).ravel()
    mesh = pv.PolyData(cloth, triangles)
    mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
    size = (1440, 1120) if scene else (960, 776)
    plot = pv.Plotter(off_screen=True, window_size=size)
    plot.set_background("white")
    plot.ren_win.SetMultiSamples(8)
    actor = plot.add_mesh(mesh, color=color, show_edges=False, ambient=.26, diffuse=.83,
                          specular=.12, specular_power=24)
    actor.prop.interpolation = "phong"
    points = [cloth]
    if scene:
        mj = load_mujoco()
        robot = RobotGeometry(mj, mj.MjModel.from_xml_path(str(scene / "workcell.xml")))
        xyz = robot.points(data["qpos"][i])
        points.append(xyz)
        arm = pv.PolyData(xyz, robot.faces)
        arm.cell_data["colors"] = robot.rgb
        plot.add_mesh(arm, scalars="colors", rgb=True, smooth_shading=True, ambient=.28,
                      diffuse=.72, specular=.24, specular_power=24)
        config = json.loads((scene / "robot_metrics.json").read_bytes())
        if config.get("visible_worktable", True):
            z = config["support_height_m"]
            table = pv.Box(bounds=(*config["support_x_m"], *config["support_y_m"], z-.030, z))
            plot.add_mesh(table, color="#dbe4e9", ambient=.55, diffuse=.48)
            points.append(table.points)
    else:
        # Use a single camera and scale for the whole sequence.
        points = [to_world(data["student_positions"][::15]).reshape(-1, 3)]
    xyz = np.vstack(points)
    axis = direction / np.linalg.norm(direction)
    right = np.cross([0, 0, 1], axis)
    right /= np.linalg.norm(right)
    up = np.cross(axis, right)
    basis = np.stack((right, up, axis)).T
    proj = xyz @ basis
    ctr = basis @ ((proj.max(0) + proj.min(0)) / 2)
    plot.camera_position = (ctr + 4 * axis, ctr, up)
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = .525 * max(np.ptp(proj[:, 1]), np.ptp(proj[:, 0]) * size[1] / size[0])
    plot.screenshot(WORK / f"{name}.png")
    plot.close()


def prepare(report):
    WORK.mkdir(exist_ok=True, parents=True)
    for key, scene, t, color, direction, _ in SCENES:
        data = geometry(RUN / Path(report["cases"][key]["gif"]).parent)
        render(data, key, t, color, direction, scene)
        if scene == SQUARE:
            for j, sec in enumerate(TIMES):
                render(data, f"fold-{j}", sec, color, (1.4, -.6, 1.8))



def register_fonts():
    """Embed the repository's Pretendard (fontTools with Brotli support)."""
    from fontTools.ttLib import TTFont as VariableFont
    from fontTools.varLib.instancer import instantiateVariableFont
    from fontTools.subset import Subsetter

    source = ROOT / "dashboard/fonts/PretendardVariable.woff2"
    alphabet = Path(__file__).read_text(encoding="utf8") + "".join(map(chr, range(32, 127)))
    for name, weight in (("Text", 490), ("Bold", 720), ("Black", 840)):
        font = VariableFont(source)
        font.flavor = None
        subset = Subsetter()
        subset.populate(text=alphabet)
        subset.subset(font)
        instantiateVariableFont(font, {"wght": weight}, inplace=True)
        path = WORK / (name + ".ttf")
        font["name"].setName("Pretendard-" + name, 6, 3, 1, 0x409)
        font.save(path)
        pdfmetrics.registerFont(TTFont(name, str(path)))


def evidence(report):
    case = report["cases"]["robot-square"]
    folder = RUN / Path(case["gif"]).parent
    logged = json.loads((folder / "metrics.json").read_bytes())
    assert logged["checkpoint_sha256"] == report["setup"]["methods"]["student"]["checkpoint_sha256"]
    student = case["methods"]["student"]
    stack = student["motion"]["final_stack"]
    data = geometry(folder)
    hits = probe_columns(data["student_positions"][-1], data["faces"], *stack["probe_corners_cloth_xz_m"])
    counts = np.asarray([len(h) for h in hits]).reshape(7, 7)
    # In plan view, rows follow cloth z (negative world y), columns follow x.
    grid = counts.T
    assert np.count_nonzero(grid == 4) == stack["probes_with_expected_layers"]
    record = logged["methods"]["student"]
    unsafe = (set(record["ccd"]["unsafe_committed_frame_segments"]),
              set(record["robot_contact_ccd"]["unsafe_frame_paths"]))
    assert len(unsafe[0] | unsafe[1]) == student["ipc_captures"]["ordinary_1"]["unsafe_paths"]
    assert data["time_s"][-1] == TIMES[-1] and len(data["time_s"]) == case["physics_steps"] + 1
    return grid, unsafe, case["physics_steps"]


INK, MUTED, HAIR = "#10253c", "#475e72", "#cfdae2"
BLUE, GREEN, RED = "#006bc5", "#007f76", "#bd4433"
WIDTH, HEIGHT = 1600, 940
TITLE = "LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation"


def compose(report, korean=False, paper=False):
    grid, unsafe, steps = evidence(report)
    suffix = "-figure1" if paper else "-ko" if korean else ""
    stem = "line-v019b-abstract" + suffix
    path = ASSETS / (stem + ".pdf")
    # The paper variant omits the title and is sized to 178 mm at its native scale.
    trim = 122 if paper else 0
    scale = 178 / 25.4 * 72 / WIDTH
    c = Canvas(str(path), pagesize=(WIDTH * scale, (HEIGHT - trim) * scale),
               invariant=1, pageCompression=1)
    c.setTitle(TITLE)
    c.setAuthor("Sim2PhysicalAI")
    c.scale(scale, scale)
    c.setFillColor(HexColor("#ffffff"))
    c.rect(0, 0, WIDTH, HEIGHT, stroke=0, fill=1)

    def label(x, y, words, size, face="Text", color=INK, align="left", limit=None):
        if limit:
            size = min(size, size * limit / pdfmetrics.stringWidth(words, face, size))
        c.setFont(face, size)
        c.setFillColor(HexColor(color))
        {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align](x, HEIGHT-y, words)

    def line(x1, y1, x2, y2, color=HAIR, width=1.7):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.line(x1, HEIGHT-y1, x2, HEIGHT-y2)

    def pic(name, cx, cy, w, h):
        c.drawImage(str(WORK / f"{name}.png"), cx-w/2, HEIGHT-cy-h/2, w, h)

    def loc(english, korean_text):
        return korean_text if korean else english

    if not paper:
        label(32, 80, "LiNE", 78, "Black", BLUE)
        line(233, 26, 233, 92, HAIR, 2.5)
        label(265, 53, TITLE.split(": ")[1], 36, "Bold", limit=1303)
        label(266, 92, loc("Five updates per physics step with one shared graph neural network",
                           "하나의 그래프 신경망으로 물리 스텝마다 정점 변위를 다섯 번 갱신한다"), 25, color=MUTED)
        label(1566, 92, loc("v0.19B   /   step 500", "v0.19B   /   500스텝"), 23, "Bold", BLUE, "right")
        line(32, 118, 1568, 118)

    # Four independent scenes. The cloth colors follow the benchmark GIFs.
    for j, (key, _, _, color, _, title) in enumerate(SCENES):
        x = (207, 578, 976, 1380)[j]
        h = (289, 268, 286, 289)[j]
        pic(key, x, 278, h * 1440/1120, h)
        text = loc(title, ("티셔츠 목둘레 당기기", "한 점 매달기", "스커트 들기", "양팔 사각 천 접기")[j])
        label(x, 451, text, 29, "Bold", align="center")
    line(32, 477, 1568, 477)
    label(34, 520, loc("Two successive folds", "양팔로 두 번 접기"), 32, "Bold")
    label(1090, 520, loc("Simulated time", "시뮬레이션 시간"), 23, color=MUTED, align="right")
    line(1119, 502, 1119, 787)
    label(1156, 520, loc("Final layer count", "최종 겹 수"), 32, "Bold")
    xs = np.linspace(138, 986, len(TIMES))
    for j, (sec, x) in enumerate(zip(TIMES, xs)):
        pic(f"fold-{j}", x, 607, 207, 207*776/960)
        label(x, 709, f"{sec:.1f} s", 23, "Bold", MUTED, "center")
    line(xs[0], 721, xs[-1], 721, HAIR)
    for x in xs:
        line(x, 717, x, 792, HAIR)
    for row, events in enumerate(unsafe):
        y = 731 + row * 32
        title = (loc("Self", "자기"), loc("Robot", "로봇"))[row]
        label(111, y+18, title, 21, "Bold", MUTED, "right")
        # IPC indices identify the end of each unsafe interval.
        track = np.zeros(steps, dtype=bool)
        track[np.array(sorted(events)) - 1] = True
        line(xs[0], y+10, xs[-1], y+10, "#e6edf2", 20)
        for begin, end in np.flatnonzero(np.diff(np.r_[False, track, False])).reshape(-1, 2):
            line(xs[0] + (xs[-1]-xs[0])*begin/steps, y+10, xs[0]+(xs[-1]-xs[0])*end/steps, y+10, RED, 20)
        label(1088, y+18, f"{len(events):,}", 22, "Bold", RED, "right")

    for (i, j), n in np.ndenumerate(grid):
        x, y = 1174 + j*31, 559 + i*31
        c.setFillColor(HexColor("#d8eefc" if n == 4 else "#ffdbcc"))
        c.circle(x, HEIGHT-y, 14, fill=1, stroke=0)
        label(x, y+6.5, str(n), 19, "Bold", BLUE if n == 4 else RED, "center")
    good = np.count_nonzero(grid == 4)
    label(1472, 608, f"{good}/{grid.size}", 48, "Black", BLUE, "center")
    label(1472, 643, loc("sites with 4 layers", "4겹 측정 지점"), 21, "Bold", MUTED, "center", limit=174)
    label(1472, 693, loc("7 × 7 grid", "7 × 7 격자"), 23, "Bold", INK, "center")
    label(1472, 723, loc("at 6.0 s", "6.0초 시점"), 22, color=MUTED, align="center")

    label(34, 826, loc("Red marks crossings", "빨간색은 교차 구간"), 22, "Bold", RED)
    count = len(unsafe[0] | unsafe[1])
    label(1090, 826, loc(f"{count:,} of {steps:,} intervals contain self or robot crossings",
                         f"자기 또는 로봇 교차가 발생한 구간은 {steps:,}개 중 {count:,}개"), 22, color=MUTED, align="right")
    label(1362, 812, loc("Orange marks counts other than 4.", "주황색은 4겹이 아닌 지점"), 21, color=MUTED, align="center")
    line(32, 849, 1568, 849, INK, 2.5)
    cases = list(report["cases"].values())
    strict = sum(r["line_zero_crossings"] for r in cases)
    speed = 100 * (1 - median(r["line_p95_ratio"] for r in cases))
    methods = report["setup"]["methods"]
    params = 100 * (1 - methods["student"]["parameters"] / methods["teacher10"]["parameters"])
    label(36, 891, loc("vs. NeDO", "NeDO 대비"), 26, "Bold")
    label(36, 922, loc("9 test scenes", "보류 9개 장면"), 22, color=MUTED)
    for x, value, text1, text2, color in [
            (258, f"{params:.1f}%", loc("fewer parameters", "파라미터 감소"),
             f"{methods['teacher10']['parameters']:,} → {methods['student']['parameters']:,}", BLUE),
            (716, f"{speed:.1f}%", loc("lower p95 step latency", "스텝 p95 단축"),
             loc("median across scenes", "장면별 단축률 중앙값"), BLUE),
            (1222, f"{strict}/{len(cases)}", loc("LiNE scenes passed", "LiNE 무관통 장면"),
             loc("all crossing checks", "내부 경로 포함"), GREEN)]:
        line(x-25, 870, x-25, 924)
        label(x, 913, value, 49, "Black", color)
        x += 105 if "/" in value else 181
        label(x, 891, text1, 24, "Bold")
        label(x, 921, text2, 22, color=MUTED)
    c.save()
    with pymupdf.open(path) as pdf:
        page = pdf[0]
        zoom = WIDTH/page.rect.width
        page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).save(WORK / (stem + ".png"))
        if not paper:
            page.get_pixmap(matrix=pymupdf.Matrix(2*zoom, 2*zoom)).save(ASSETS / (stem + ".png"))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-renders", action="store_true")
    args = parser.parse_args()
    results = json.loads((RELEASE / "results.json").read_bytes())
    if not args.reuse_renders:
        prepare(results)
    register_fonts()
    compose(results)
    compose(results, korean=True)
    compose(results, paper=True)
