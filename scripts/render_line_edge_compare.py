"""Synchronized closed-loop trials. Each controller observes its own deformed surface."""
import os
import subprocess
import sys
import time
import traceback
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw

from line_v017_common import ROOT, PRIOR, DATA, atomic
from line_fold_validation import NAME, read, file_digest
from render_line_table_fold import detail, RobotGeometry, font, load_mujoco, make_panel, to_world, INK, MUTED, ACCENT

RUN = ROOT/'outputs/line-v019'
EDGE = RUN/'right-edge'


def select_run(run):
    global RUN, EDGE
    RUN = run
    EDGE = RUN/'right-edge'


def gpu_script(name,args):
    wsl = ['wsl.exe', '-d', os.environ.get('LINE_WSL_DISTRO', 'NeDO-Ubuntu'), '-e']
    home = os.environ.get('LINE_GPU_HOME')
    if not home:
        user_home = subprocess.check_output([*wsl, 'printenv', 'HOME'], text=True).strip()
        home = user_home + '/.local/share/nedo-gpu'
    subprocess.run([*wsl,'env','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1',
                    f'PYTHONPATH=scripts:outputs/line-solver-comparison/newton:{home}/regrasp',
                    home+'/env/bin/python','-Bu','scripts/'+name,*args],
                   cwd=ROOT,check=True,timeout=1800)


def motion(tag, expected):
    folder = EDGE/tag
    report, path = folder/'report.json', folder/'motion.npz'
    if not report.exists():
        args = ['--step',tag] if tag.isdigit() else ['--method',tag]
        if RUN.name=='line-v019b':
            args.append('--v019b')
        gpu_script('line_right_edge.py',args)
    cmd = read(report)
    if cmd['checkpoint'] != expected or cmd['trajectory_sha256'] != file_digest(path):
        raise ValueError(f'Stale motion {tag}')
    with np.load(path) as data:
        return cmd, dict(data)


def state(cmd,k):
    g = cmd['result']
    if k >= cmd['b_close'] and not g['acquired']:
        return 'B missed grasp'
    for end,label in [(cmd['first_release'],'A folds'),(cmd['first_clear'],'A retreats'),
                      (g['travel'],'B finds edge'),(g['above'],'B moves across'),(g['down'],'B stops above'),
                      (g['touch'],'B lowers'),(cmd['b_close'],'B closes fingers'),(cmd['b_release'],'B folds')]:
        if k < end:
            return label
    return 'B releases'


def render(trials,step,out):
    row = next(r for r in read(DATA/'dataset.json')['episodes'] if r['name']==NAME)
    rig = (DATA/row['colliders']).resolve().parent
    first, data = trials[0]
    fixture = read(rig/'robot_metrics.json') | first['fixture']
    mj = load_mujoco()
    geometry = RobotGeometry(mj,mj.MjModel.from_xml_path(str(rig/'workcell.xml')))
    t = data['time_s']
    w,h,y = 370,340,60
    base = Image.new('RGB',(3*w,y+h+54),'white')
    draw = ImageDraw.Draw(base)
    center = np.array([-.097,0,fixture['support_height_m']+.046])
    ray = np.array(first['view'])
    normal = ray/np.linalg.norm(ray)
    right = np.cross([0.,0.,1.],normal)
    right /= np.linalg.norm(right)
    up = np.cross(normal,right)
    ticks = np.unique(np.r_[np.arange(0,len(t),7.5).round().astype(int),len(t)-1,
                           first['first_clear'],first['b_release'],[cmd['b_close'] for cmd,_ in trials]])
    version = 'v0.19B' if RUN.name=='line-v019b' else 'v0.19'
    labels = ['Newton VBD','LiNE v0.14C',f'LiNE {version}    /    {step:,}']
    plot = pv.Plotter(shape=(1,3),window_size=(3*w,h),off_screen=True,border=False)
    panels,frames = [],[]
    try:
        for j,(cmd,d) in enumerate(trials):
            for key in ('view','fixture','first_clear','first_release','b_release'):
                assert cmd[key]==first[key]
            for key in ('time_s','faces'):
                np.testing.assert_array_equal(d[key],data[key])
            np.testing.assert_array_equal(d['qpos'][:first['first_clear']+1],data['qpos'][:first['first_clear']+1])
            draw.text((j*w+15,16),labels[j],font=font(22,bold=True),fill=ACCENT if j==2 else INK)
            plot.subplot(0,j)
            body,mesh = make_panel(plot,geometry,geometry.points(d['qpos'][0]),d,fixture,cloth_color='#007DDA')
            panels.append((body,mesh,to_world(d['positions'])))
            plot.camera_position = [center+ray,center,(0,0,1)]
            plot.camera.parallel_scale = .365
            plot.set_background('#EDF2F5')
        for k in ticks:
            for j,(body,mesh,xyz) in enumerate(panels):
                plot.subplot(0,j)
                body.points = geometry.points(trials[j][1]['qpos'][k]).copy()
                mesh.points = xyz[k].copy()
                mesh.compute_normals(cell_normals=False,consistent_normals=False,inplace=True)
                plot.reset_camera_clipping_range()
            plot.render()
            image = base.copy()
            image.paste(Image.fromarray(plot.screenshot(return_img=True)),(0,y))
            draw = ImageDraw.Draw(image)
            for j,(cmd,d) in enumerate(trials):
                left = j*w
                if j:
                    draw.line((left,y,left,y+h),fill='white',width=3)
                if cmd['first_clear']<=k<=cmd['b_close']:
                    vertex = cmd['result']['vertex']
                    rel = (panels[j][2][k,vertex]-center)*h/(2*.365)
                    u,v = left+w/2+rel@right,y+h/2-rel@up
                    draw.ellipse((u-9,v-9,u+9,v+9),outline='white',width=4)
                    draw.ellipse((u-8,v-8,u+8,v+8),outline='#F65814',width=3)
                    draw.text((left+14,y+12),f'Vertex {vertex}',font=font(16,bold=True),
                              fill='#B53800',stroke_width=2,stroke_fill='white')
                phase = state(cmd,k)
                draw.text((left+15,h+y+13),phase,font=font(18,bold=True),
                          fill='#B53800' if 'missed' in phase else INK)
                draw.text((left+w-14,h+y+14),f'{t[k]:.2f} s',anchor='ra',font=font(16),fill=MUTED)
            draw.rectangle((0,y+h+49,round((w*3-1)*t[k]/t[-1]),y+h+53),fill=ACCENT)
            frames.append(image.quantize(colors=256,method=Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE))
    finally:
        plot.close()
    durations = (10*np.diff(np.rint(t[ticks]*200).astype(int))).tolist()+[850]
    tmp = out.with_suffix('.tmp.gif')
    frames[0].save(tmp,save_all=True,append_images=frames[1:],duration=durations,optimize=False,loop=0)
    with Image.open(tmp) as gif:
        assert gif.n_frames==len(frames) and gif.info['loop']==0
    tmp.replace(out)


def publish(step):
    tag = f'{step:06d}'
    folder = EDGE/tag
    digest = file_digest(RUN/f'step-{tag}.pt')
    assert read(RUN/'validation'/f'decision-{tag}.json')['checkpoint_sha256']==digest
    trials = [motion('vbd',None),motion('baseline',file_digest(PRIOR/'initial.pt')),motion(tag,digest)]
    solo = folder/'right-edge.gif'
    if not solo.exists():
        detail(step,True,publish=False,run=RUN)
    out = folder/'right-edge-compare.gif'
    render(trials,step,out)
    comparison = dict(step=step,sha256=file_digest(out),methods=[c['result'] for c,_ in trials],
                      trajectories=[c['trajectory_sha256'] for c,_ in trials])
    # The existing sequential-fold slot is now closed loop. Keep the fixed-command
    # video alongside its original measurements, including on pre-upgrade runs.
    preview = RUN/'previews'/tag
    current = preview/'sequential-fold.gif'
    archive = preview/'table-fold-v2.gif'
    meta = read(preview/'ready.json')
    if meta['sha256']!=digest or not meta['validation']:
        raise ValueError('Mismatched validation preview')
    if not archive.exists() and current.exists():
        os.link(current,archive)
    for scene in meta['scenes']:
        if scene['name']==NAME:
            scene['slug']='table-fold-v2'
    tmp = preview/'edge-link.tmp'
    tmp.unlink(missing_ok=True)
    os.link(out,tmp)
    tmp.replace(current)
    atomic(preview/'ready.json',meta)
    atomic(folder/'comparison.json',comparison)
    latest = EDGE/'latest.json'
    if not latest.exists() or read(latest)['step']<=step:
        atomic(latest,dict(step=step,sha256=file_digest(solo),result=trials[-1][0]['result'],comparison=comparison))
    print('Published right edge',step,flush=True)


def pending():
    import msvcrt
    EDGE.mkdir(exist_ok=True)
    with (EDGE/'render.lock').open('a+b') as lock:
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            return False
        return process_ready()


def process_ready():
    waiting = False
    for path in sorted((RUN/'validation').glob('decision-*.json')):
        tag = path.stem.split('-')[-1]
        folder = EDGE/tag
        if not (RUN/'previews'/tag/'ready.json').exists():
            waiting = True
            continue
        if not all((folder/f).exists() for f in ('comparison.json','right-edge.gif','right-edge-compare.gif')):
            publish(int(tag))
    return not waiting


def force_checks():
    for path in sorted((RUN/'validation').glob('decision-*.json')):
        tag = path.stem.split('-')[-1]
        probe = RUN/'force-check'/f'step-{tag}.json'
        if not probe.exists():
            gpu_script('check_line_v019b_response.py',['--step',tag])
        if read(probe)['sha256'] != read(path)['checkpoint_sha256']:
            raise ValueError('Force check is for a different checkpoint')


if __name__=='__main__':
    if '--v019b' in sys.argv:
        select_run(ROOT/'outputs/line-v019b')
    if '--watch' not in sys.argv:
        pending()
    else:
        while True:
            try:
                if pending() and ((RUN/'completion.json').exists() or (RUN/'training-stop').exists()):
                    break
            except Exception:
                traceback.print_exc()
            time.sleep(45)
