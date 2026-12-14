"""Publish three synchronized GIFs from one live snapshot or a completed validation."""
import argparse
import time
import traceback

import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from line_v017_common import ROOT, DATA, PRIOR, atomic
from line_validation_assets import file_digest
from line_fold_validation import NAME, PROTOCOL
from replay_line_v014c_confirmation import read
from render_nedo_robot_demo import RobotGeometry, font, make_panel, load_mujoco, to_world
from render_line_v014c_confirmation import CASES, INK, MUTED, ACCENT

RUN = ROOT / "outputs/line-v018"
VERSION = "v0.18"
TAG = "v018"
OUT = RUN / "previews"
WIDTH, HEIGHT, HEADER = 360, 330, 60


def render(folder, source, row, spec, step, decision=None):
    slug, title, _, color, direction = spec
    name = row["name"]
    assert name.startswith(slug) and row["split"] == "validation"
    rig = (DATA/row["colliders"]).resolve().parent
    assert file_digest(DATA/row["colliders"]) == row["colliders_sha256"]
    with np.load(DATA/row["episode"]) as cloth, np.load(DATA/row["colliders"]) as body:
        t, faces, grip = cloth["time_s"], cloth["faces"], cloth["active_grasp"]
        np.testing.assert_array_equal(t,body["time_s"])
        qpos = body["qpos"]
    poses, grabs = [], []
    paths = [p/f"{name}.npz" for p in (RUN/"references", PRIOR/"validation/baseline", source)]
    if name==NAME and decision and decision.get('fold_protocol')==PROTOCOL:
        root = RUN/PROTOCOL
        current = decision['cases'][NAME]
        baseline = decision['baseline_overrides'][NAME]
        grabs = [current['reference_grasp'],baseline['grasp'],current['grasp']]
        signature = read(root/'commands.json')
        assert current['command_sha256']==baseline['command_sha256']==signature['controls']
        assert file_digest(root/'geometry.npz')==signature['geometry']
        assert file_digest(root/'controls.npz')==signature['controls']
        with np.load(root/'geometry.npz') as geometry, np.load(root/'controls.npz') as commands:
            t = commands['time_s']
            faces = commands['faces']
            np.testing.assert_array_equal(geometry['time_s'],t)
            qpos = geometry['qpos']
            grip = commands['active_grasp']
            release_b = int(commands['end'])
            if grabs[-1]['acquired']:
                grip[int(commands['start']):int(commands['end'])+1,commands['grasp_ids'][1]] = True
        paths[:2] = [root/'vbd.npz',root/'baseline.npz']
        assert file_digest(paths[2])==read(root/f'{step:06d}.json')['trajectory_sha256']
    for path in paths:
        with np.load(path) as f:
            poses.append(f["positions"])
            if "valid" in f:
                valid = f["valid"]
    if grabs:
        if not all(g['acquired'] for g in grabs):
            valid[grabs[0]['frame']:] = False
        assert int(valid.sum()) == current['audited_frames']
        title = "Table fold"
    assert all(p.shape == (len(t),row["vertices"],3) and np.isfinite(p).all() for p in poses)
    mj = load_mujoco()
    robot = RobotGeometry(mj,mj.MjModel.from_xml_path(str(rig/"workcell.xml")))
    fixture = read(rig/"robot_metrics.json") | {"visible_worktable":False}
    if grabs:
        fixture.update(signature['fixture'])
        direction=(-1.,.04,2.2)
    xyz = to_world(np.stack(poses))
    center = (xyz.min((0,1,2))+xyz.max((0,1,2)))/2
    normal = np.array(direction)/np.linalg.norm(direction)
    right = np.cross([0,0,1],normal)
    right /= np.linalg.norm(right)
    up = np.cross(normal,right)
    scale = 1.12*max(abs((xyz-center)@up).max(), abs((xyz-center)@right).max()*HEIGHT/WIDTH)
    if grabs:
        center = np.array([-.097,0.,fixture['support_height_m']+.046])
        scale = max(.355,1.08*abs((xyz-center)@up).max(),1.08*abs((xyz-center)@right).max()*HEIGHT/WIDTH)
    labels = ["Newton VBD", "LiNE v0.14C", "LiNE " + VERSION]
    width = WIDTH*3
    base = Image.new("RGB",(width,HEIGHT+HEADER+54),"white")
    draw = ImageDraw.Draw(base)
    plot = pv.Plotter(shape=(1,3),window_size=(width,HEIGHT),off_screen=True,border=False)
    plot.ren_win.SetMultiSamples(0)
    panels = []
    frames = []
    ticks = np.linspace(0,len(t)-1,round((t[-1]-t[0])*40)+1).round().astype(int)
    if grabs:
        ticks = np.unique(np.r_[ticks,grabs[0]['frame']-1,grabs[0]['frame']])
    try:
        for col,label in enumerate(labels):
            plot.subplot(0,col)
            panels.append(make_panel(plot,robot,robot.points(qpos[0]),dict(positions=poses[col],faces=faces),
                                     fixture,cloth_color=color))
            plot.camera_position = [center+normal*3,center,(0,0,1)]
            plot.camera.parallel_scale = scale
            plot.set_background("#EDF2F5")
            draw.text((col*WIDTH+14,16),label,font=font(23,bold=True),fill=ACCENT if col==2 else INK)
            if col:
                extra = f"Step {step:,}" if col==2 else "Baseline"
                draw.text(((col+1)*WIDTH-15,22),extra,font=font(16,bold=True),fill=MUTED,anchor="ra")
        y = HEADER+HEIGHT
        draw.text((14,y+14),title,font=font(19,bold=True),fill=INK)
        draw.text((width-15,y+15),"0.5x    /    300 Hz",font=font(17),fill=MUTED,anchor="ra")
        for i in ticks:
            points = robot.points(qpos[i])
            for col,(body,mesh) in enumerate(panels):
                plot.subplot(0,col)
                body.points = points.copy()
                mesh.points = xyz[col,i].copy()
                mesh.compute_normals(cell_normals=False,consistent_normals=False,inplace=True)
                plot.reset_camera_clipping_range()
            plot.render()
            image = base.copy()
            image.paste(Image.fromarray(plot.screenshot(return_img=True)),(0,HEADER))
            draw = ImageDraw.Draw(image)
            for j,grasp in enumerate(grabs):
                status = "Parked" if i<=signature['first_clear'] else "Approach" if i<grasp['frame'] else (
                    "Missed" if not grasp['acquired'] else "Held" if i<=release_b else "Released")
                px = j*WIDTH+9
                draw.rounded_rectangle((px,HEADER+8,px+132,HEADER+35),radius=6,fill="white")
                draw.text((px+9,HEADER+10),"B / "+status,font=font(15,bold=True),
                          fill="#AA4418" if status=="Missed" else ACCENT)
            for x in (WIDTH,2*WIDTH):
                draw.line((x,HEADER,x,y),fill="white",width=3)
            draw.text((WIDTH-15,22),"Valid" if valid[i] else "Excluded",font=font(16,bold=True),
                      fill=ACCENT if valid[i] else "#AA4418",anchor="ra")
            caption = f"{t[i]:.2f} s     /     " + (f"Frame {i}" if grabs else f"{int(grip[i].sum())} grasped")
            if grabs:
                phase = ("A folds" if i<signature['first_release'] else "A releases and retreats" if i<=signature['first_clear']
                         else "B approaches" if i<signature['b_close'] else "B fold command" if i<=release_b else "B releases and retreats")
                caption = f"{t[i]:.2f} s    /    {phase}"
            draw.text((width//2,y+14),caption,
                      font=font(18,bold=True),fill=INK,anchor="ma")
            draw.rectangle((0,y+49,round((width-1)*i/(len(t)-1)),y+53),fill=ACCENT)
            frames.append(image.quantize(colors=256,method=Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE))
    finally:
        plot.close()
    tmp = folder/f"{slug}.tmp.gif"
    durations = [50]*(len(frames)-1)+[850]
    if grabs:
        # Round the 0.5x timestamps to GIF centiseconds, including the pinch instant.
        stamps = np.rint(t[ticks]*200).astype(int)
        durations = (10*np.diff(stamps)).tolist()+[850]
    frames[0].save(tmp,save_all=True,append_images=frames[1:],loop=0,optimize=False,
                   duration=durations)
    with Image.open(tmp) as saved:
        assert saved.n_frames==len(frames) and saved.info["loop"]==0
        saved.seek(len(frames)-1)
        saved.load()
    if TAG in ('v019','v019b') and name==NAME and grabs:
        slug = 'table-fold-v2'
    tmp.replace(folder/f"{slug}.gif")
    print("Rendered",step,name,len(frames),flush=True)
    extra = dict(protocol=PROTOCOL,grasps=grabs,table_paths=current['table_paths'],
                 table_depth_mm=current['table_depth_mm'],dual_grasp_frames=current['dual_grasp_frames'],
                 b_step_mm=current['b_step_mm']) if grabs else {}
    return dict(slug=slug,name=name,frames=len(frames),valid=int(valid.sum()),total=len(t),**extra)


def publish(step,validation,fold_only=False):
    folder = OUT/f"{step:06d}"
    folder.mkdir(exist_ok=True,parents=True)
    cfg = read(RUN/"references/manifest.json")["config"]
    assert file_digest(DATA/"dataset.json")==cfg["dataset_sha256"]
    names = cfg["selection"]
    if validation:
        source = RUN/"validation"/f"{TAG}-{step:06d}"
        evidence = read(RUN/"validation"/f"decision-{step:06d}.json")
        digest = file_digest(RUN/f"step-{step:06d}.pt")
        assert digest==evidence["checkpoint_sha256"]==read(source/"summary.json")["config"]["sha256"]
        assert evidence["step"]==step and set(evidence["cases"])==set(names)
    else:
        source = folder
        evidence = read(folder/"capture.json")
        assert evidence["step"]==step and set(evidence["cases"])==set(names)
        digest = evidence["sha256"]
        for name in names:
            assert file_digest(source/f"{name}.npz")==evidence["cases"][name]
    rows = {r["name"]:r for r in read(DATA/"dataset.json")["episodes"]}
    reuse = {}
    if fold_only:
        prev = read(folder/'ready.json')
        assert validation and prev['sha256']==digest and evidence.get('fold_protocol')==PROTOCOL
        reuse = {s['name']:s for s in prev['scenes'] if s['name']!=NAME and (folder/(s['slug']+'.gif')).is_file()}
    scenes = [reuse.get(name) or render(folder,source,rows[name],spec,step,evidence) for name,spec in zip(names,CASES,strict=True)]
    result = dict(step=step,sha256=digest,validation=validation,scenes=scenes)
    if evidence.get("fold_protocol"):
        result["fold_protocol"] = evidence["fold_protocol"]
    atomic(folder/"ready.json",result)
    latest = OUT/"latest.json"
    if not latest.exists() or read(latest)["step"]<=step:
        atomic(latest,result)


def watch():
    # Read completed validation rollouts; never import PyTorch or start a second training job.
    while True:
        try:
            latest = read(OUT/"latest.json")["step"] if (OUT/"latest.json").exists() else 0
            decision = RUN/"validation-latest.json"
            if decision.exists():
                step = read(decision)["step"]
                if step>latest and (RUN/"validation"/f"decision-{step:06d}.json").exists():
                    publish(step,True)
            if TAG in ('v019','v019b'):
                from render_line_edge_compare import pending, select_run, force_checks
                select_run(RUN)
                pending()
                if TAG=='v019b':
                    force_checks()
            if (RUN/"completion.json").exists() or (RUN/"training-stop").exists():
                return
        except Exception:
            traceback.print_exc()
            time.sleep(120)
        time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--v019", action="store_true")
    parser.add_argument("--v019b", action="store_true")
    parser.add_argument("--fold-only",action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture",type=int)
    group.add_argument("--validation",type=int)
    group.add_argument("--watch",action="store_true")
    args = parser.parse_args()
    if args.v019b:
        RUN = ROOT / "outputs/line-v019b"
        OUT = RUN / "previews"
        VERSION, TAG = "v0.19B", "v019b"
    elif args.v019:
        RUN = ROOT / "outputs/line-v019"
        OUT = RUN / "previews"
        VERSION, TAG = "v0.19", "v019"
    elif args.refine:
        RUN = ROOT / "outputs/line-v018b"
        OUT = RUN / "previews"
        VERSION, TAG = "v0.18B", "v018b"
    if args.watch:
        watch()
    else:
        publish(args.capture or args.validation,args.validation is not None,args.fold_only)
