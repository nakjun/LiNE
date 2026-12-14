"""Validate and publish the nine-scene comparison for a preselected LiNE checkpoint."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from PIL import Image
from report_line_v014c import CASES, METHODS, REPEATED, ROOT, collect_suite, plot, read

TITLES = dict(zip(CASES, ("대각선 접기·밀기", "두 점 시차 비틀기", "펼쳤다 다시 접기", "깃발 교차축 접기",
                         "깃발 비대칭 접기", "한 점 매달기", "스커트 들기·정지", "양팔 사각 천 접기",
                         "티셔츠 목둘레 들기·당기기"), strict=True))


def check_inputs(row, reference, case):
    for key in ("mesh_sha256", "control_sha256", "vertices", "physics_steps"):
        if row[key] != reference[key]:
            raise ValueError(f"{case} changed {key}")
    for record in (row, reference):
        if case.startswith("robot-") and not record.get("robot_contact", {}).get("colliders_sha256"):
            raise ValueError(f"Missing collider hash for {case}")
    if case.startswith("robot-") and row["robot_contact"]["colliders_sha256"] != reference["robot_contact"]["colliders_sha256"]:
        raise ValueError(f"{case} changed colliders")


def collect(root, selection):
    baseline = read(ROOT / selection["reference"])
    run = root / selection["suite"]
    weights = root / selection["checkpoint"]
    for path in (weights, root / selection["source"]):
        if sha256(path.read_bytes()).hexdigest() != selection["sha256"]:
            raise ValueError(f"Unexpected weights in {path}")
    report = collect_suite(run / "suite", run / "evaluation", weights)
    report["selection"] = selection
    setup = report["setup"]
    if setup["methods"]["teacher10"] != baseline["setup"]["methods"]["teacher10"]:
        raise ValueError("NeDO baseline changed")
    student = setup["methods"]["student"]
    if student["passes"] != 5 or student["dat"] or setup["repeats"] != 3:
        raise ValueError("Invalid inference settings")
    for key in ("dataset_sha256", "gpu"):
        if setup[key] != baseline["setup"][key]:
            raise ValueError(key)
    for case, row in report["cases"].items():
        check_inputs(row, baseline["cases"][case], case)
        steps = row["physics_steps"]
        if [row["internal_self"][k]["checked"] for k in ("initialization", "updates")] != [steps, 5 * steps]:
            raise ValueError(f"Incomplete update trace for {case}")
        for key, method in row["methods"].items():
            if len(method["timing"]["runs"]) != 3:
                raise ValueError(case)
            captures = method["ipc_captures"]
            if len(captures) != (3 if case in REPEATED else 1) + int(key == "student"):
                raise ValueError(f"Missing captures for {case}")
            for cap in captures.values():
                if case.startswith("robot-") and "robot" not in cap["domains"]:
                    raise ValueError(f"Missing robot audit for {case}")
                if case == "robot-tshirt-neck-lift" and "worktop" not in cap["domains"]:
                    raise ValueError("Missing worktop audit")
        media = Path("evaluation" if case in REPEATED else "suite") / case / "gt_pred.gif"
        with Image.open(run / media) as gif:
            if gif.n_frames < 2 or gif.info.get("loop") != 0:
                raise ValueError(f"Expected animated looping GIF for {case}")
            row["gif"] = media.as_posix()
            row["gif_frames"] = gif.n_frames
            gif.seek(gif.n_frames - 1)
            gif.load()
    return report


def summarize(report):
    for name, row in report["cases"].items():
        gt, pred = (row["methods"][key] for key in METHODS)
        motion = pred["motion"]
        def peak(domain, metric):
            return max((cap["domains"][domain][metric] for cap in pred["ipc_captures"].values()
                        if domain in cap["domains"]), default=None)
        yield dict(scene=name, title=TITLES[name], steps=row["physics_steps"],
                   nedo_ms=gt["timing"]["p95_ms"], line_ms=pred["timing"]["p95_ms"],
                   reduction_pct=100 * (1 - row["line_p95_ratio"]), ratio=row["line_p95_ratio"],
                   nedo_safe_pct=100 * gt["safe_path_fraction"], line_safe_pct=100 * pred["safe_path_fraction"],
                   unsafe_paths=pred["max_unsafe_paths"], self_paths=peak("self", "paths"),
                   robot_paths=peak("robot", "paths"), table_paths=peak("worktop", "paths"),
                   init_unsafe=row["internal_self"]["initialization"]["unsafe"],
                   updates_unsafe=row["internal_self"]["updates"]["unsafe"], zero=row["line_zero_crossings"],
                   rmse_mm=motion["rollout_rmse_to_nedo_mm"], final_mm=motion["final_rmse_to_nedo_mm"],
                   hold_jitter_mm=motion["jitter"]["by_cutoff_hz"]["20"]["settling"]["rms_mm"],
                   grip_mm=motion["peak_grasp_error_mm"], gif=row["gif"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    selection = read(root / "selection.json")
    out = root / selection["suite"]
    report = collect(root, selection)
    rows = list(summarize(report))
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (out / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(report, out / "p95.png")
    plot(report, out / "unsafe.png", unsafe=True)
    markup = page(report, rows)
    for tag, filename, link in (("style", "report.css", '<link rel="stylesheet" href="report.css">'),
                                ("script", "report.js", '<script src="report.js"></script>')):
        before, body = markup.split(f"<{tag}>", 1)
        content, after = body.split(f"</{tag}>", 1)
        (out / filename).write_text(content, encoding="utf-8")
        markup = before + link + after
    pending = out / "index.tmp"
    pending.write_text(markup, encoding="utf-8")
    pending.replace(out / "index.html")
    for row in rows:
        print("{title}  {nedo_ms:.2f} → {line_ms:.2f} ms  {line_safe_pct:.2f}%  {rmse_mm:.2f} mm  {zero}".format(**row))


def page(report, rows):
    sel = report["selection"]
    label = f'LiNE {sel["version"]} · {sel["step"]} 스텝'
    pairs = sum(r["ratio"] <= .8 for r in rows)
    zero = sum(r["zero"] for r in rows)
    speed = median(r["reduction_pct"] for r in rows)
    steps = sum(r["steps"] for r in rows)
    def count(n):
        return f"{n:,}" if n is not None else "—"
    table = ""
    for i, r in enumerate(rows):
        counts = " / ".join(count(r[k]) for k in ("self_paths", "robot_paths", "table_paths"))
        table += f"""<tr><td><a href="{r['gif']}" data-i="{i}">{r['title']}</a></td>
        <td>{r['nedo_ms']:.2f} → <b>{r['line_ms']:.2f}</b></td>
        <td class="{'pass' if r['ratio'] <= .8 else 'risk'}">{r['reduction_pct']:.1f}%</td>
        <td>{r['nedo_safe_pct']:.1f} → <b>{r['line_safe_pct']:.1f}%</b></td>
        <td>{counts}</td><td>{r['init_unsafe']} / {r['updates_unsafe']}</td>
        <td>{r['rmse_mm']:.2f}</td><td>{r['hold_jitter_mm']:.4f}</td>
        <td class="{'pass' if r['zero'] else 'risk'}">{'없음' if r['zero'] else '발생'}</td></tr>"""
    sheet = report["cases"]["robot-square"]["methods"]["student"]["motion"]["final_stack"]
    return """<!DOCTYPE html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
@font-face{font-family:Pretendard;src:url(/fonts/PretendardVariable.woff2)}
*{box-sizing:border-box}body{max-width:1200px;margin:auto;padding:32px 4% 60px;color:#181b21;background:white;
font:15px/1.55 Pretendard,'Malgun Gothic',sans-serif;font-variant-numeric:tabular-nums}
a{color:#145575;text-underline-offset:4px}nav,header,.stats{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px}
h1,h2{letter-spacing:-.04em;line-height:1.25}h1{font-size:clamp(26px,4vw,42px);margin-bottom:8px}
h2{font-size:21px;margin-top:30px}p,small,nav{color:#515d69}small{font-size:13px}
.stats{border-block:1px solid #d7e0e5;padding:16px 0}.stats b{display:block;font-size:25px;color:#12171e}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}
th,td{text-align:right;padding:9px 8px;border-bottom:1px solid #e2e7ec}th{background:#f3f6f8;font-size:13px}
td:first-child,th:first-child{text-align:left}tr.selected{background:#e8f4fa}.pass{color:#00635a}.risk{color:#ae4523}
img{width:100%;display:block}figure{margin:0 auto;max-width:960px}
button{border:1px solid #bdcbd4;border-radius:6px;background:#fff;font:inherit;padding:6px 13px;cursor:pointer}
summary{cursor:pointer;font-weight:bold;margin:24px 0 8px}code{overflow-wrap:anywhere}section{overflow-x:auto}
</style>""" + f"""<title>{label} | 보류 평가</title>
<nav><strong>Sim2PhysicalAI　/　HELD-OUT TEST</strong><span>
<a href="results.csv">CSV</a>　<a href="results.json">원본 지표 JSON</a></span></nav>
<h1>{label}</h1><p>NeDO 10회 + DAT와 LiNE 5회 비교　·　RTX 3070 Laptop GPU　·　300 Hz　·　{steps:,} 스텝</p>
<div class="stats"><span>장면별 p95 단축률 중앙값<b>{speed:.1f}%</b></span>
<span>p95 20% 이상 단축<b>{pairs} / 9</b></span><span>검사한 모든 경로·자세 무관통<b>{zero} / 9</b></span>
<span>사각 천 최종 4겹 지점<b>{sheet['probes_with_expected_layers']} / {sheet['probe_count']}</b></span></div>
<h2>장면별 비교</h2><p>장면명을 누르면 아래에서 동기화된 GIF를 볼 수 있습니다. 화살표는 NeDO → LiNE 순서입니다.</p>
<section><table><thead><tr><th>장면</th><th>스텝 p95 (ms)</th><th>단축률</th><th>경로 무관통률</th>
<th>자기 / 로봇 / 작업대</th><th>초기화 / 갱신</th><th>RMSE (mm)</th><th>잔떨림 (mm)</th><th>전체 교차</th></tr></thead>
<tbody>{table}</tbody></table></section>
<p><small>위험 경로 수는 LiNE의 영역별 최댓값입니다. — 표시는 해당 검사가 없는 경우입니다.
경로 무관통률은 확정된 프레임 사이를 검사합니다. 초기화 / 갱신은 매 스텝의 초기 변위와 5회 신경망 갱신 중 자기교차 위험이 검출된 경로 수입니다.
전체 교차에는 저장 자세와 초기화·갱신까지 포함합니다.</small></p>
<figure id="viewer"><header><h2 id="scene">비교 GIF</h2><div>
<button id="prev">← 이전</button> <button id="next">다음 →</button>　<a id="original">GIF 열기</a></div></header>
<img id="gif" alt="NeDO와 LiNE를 같은 카메라와 시각으로 비교한 영상"></figure>
<details open><summary>스텝 지연시간과 위험 경로 비율</summary>
<img loading="lazy" src="p95.png" alt="스텝 p95"><img loading="lazy" src="unsafe.png" alt="위험 경로 비율"></details>
<h2>측정 기준</h2><ul>
<li>메시, 그립 명령, 로봇 충돌체의 해시를 기존 9개 장면과 대조했습니다. 준비 운동 90스텝 이후 3회 측정한 p95의 중앙값입니다.</li>
<li>자유 정점 RMSE는 전체 궤적의 NeDO 대비 위치 차이입니다. 잔떨림은 정지 구간의 20 Hz 기준 변위 RMS입니다.</li>
<li>IPC 0 mm 검사에서 한 구간에 여러 교차가 생기면 한 번만 세고, 재생 중 가장 낮은 무관통률을 표시합니다. 작업대는 티셔츠에서만 검사합니다.</li>
<li>한 점 매달기와 사각 천 접기는 일반 재생 3회, 그 외에는 1회입니다. LiNE는 내부 변위를 기록한 재생을 한 번 더 검사합니다.
GIF는 한 번의 재생을 보여주므로 반복 중 최악의 수치와 다를 수 있습니다.</li>
<li>무관통 여부와 조작 성공 여부는 별도로 해석합니다. 사각 천 접기는 고정된 양팔 경로를 사용합니다.</li></ul>
<small>체크포인트 SHA-256　<code>{sel['sha256']}</code></small>""" + """
<script>
const links=[...document.querySelectorAll("a[data-i]")], el=id=>document.getElementById(id)
let index=0
function show(i){
  index=(i+links.length)%links.length
  const link=links[index]
  links.forEach(a=>a.closest('tr').classList.toggle('selected',a===link))
  el('gif').src=el('original').href=link.href
  el('scene').textContent=(index+1)+' / 9　'+link.textContent
}
links.forEach((a,i)=>a.onclick=e=>{ e.preventDefault();show(i);el('viewer').scrollIntoView({block:'center'}) })
el('prev').onclick=()=>show(index-1)
el('next').onclick=()=>show(index+1)
show(0)
</script></html>"""


if __name__ == "__main__":
    main()
