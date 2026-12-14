# Sim2PhysicalAI

**LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation**

로봇이 천을 집고, 들고, 접을 때 천의 움직임을 예측하는 경량 그래프 신경망이다. **LiNE v0.19B · 500스텝**은 물리 스텝마다 같은 GNN을 **5회** 호출한다. 추론에 교사 모델이나 별도 충돌 보정기를 사용하지 않는다.

[학습 설정](docs/line-training.md) · [검증 기록](docs/line-v0.19b.md) · [결과 CSV](docs/benchmarks/v0.19b-500/results.csv) · [전체 지표 JSON](docs/benchmarks/v0.19b-500/results.json) · [릴리즈 노트](docs/releases.md) · [NeDO 원본](https://github.com/zhojyu/nedo)

![LiNE 시각 초록. 같은 양팔 접기에서 LiNE, NeDO, VBD의 변형과 4겹 지점, 위험 구간, 스텝 p95를 비교한다.](docs/assets/line-v019b-abstract-ko.png)

[영문 시각 초록](docs/assets/line-v019b-abstract.png) · [논문용 Figure 1 PDF](docs/assets/line-v019b-abstract-figure1.pdf) · [그림 해설과 CVPR 사례 조사](docs/line-visual-abstract.md)

## LiNE vs. NeDO · LiNE vs. VBD

양팔 접기에서 LiNE의 스텝 p95는 **NeDO 대비 43.1%, VBD 대비 35.7%** 낮았다. 최종 4겹 지점은 LiNE 45곳, NeDO 46곳, VBD 49곳이었다.

![동일 시각의 LiNE, NeDO, VBD 양팔 사각 접기와 누적 위험 구간](docs/assets/line-v019b-fold-comparison.gif)

| 솔버 | 반복 / 스텝 | p95 중앙값 (ms) | 3회 범위 (ms) | 4겹 지점 | 자기 / 로봇 위험 구간 | 위험 구간 합집합 |
|---|---|---:|---:|---:|---:|---:|
| LiNE | 5 | **15.82** | 13.99–16.06 | 45/49 | 675 / 1,344 | 1,455/1,800 |
| NeDO | 10 + DAT | **27.83** | 27.73–29.43 | 46/49 | 47 / 1,349 | 1,358/1,800 |
| VBD | 5 + DAT | **24.60** | 22.25–25.43 | 49/49 | 30 / 1,382 | 1,384/1,800 |

- **양팔 사각 천 접기 한 장면**에서 1,089개 정점, 300 Hz, 동일 그립과 MuJoCo 충돌체를 사용했다. 3회 계측마다 실행 순서를 바꿨다. VBD는 Newton의 정점 해법에 NeDO 접촉 탐색과 DAT를 결합했다.
- 최종 겹 수와 관통은 각 방법의 첫 번째 별도 재생 기준이다. 두 종류의 교차가 겹친 구간은 합집합에서 한 번만 센다. [측정 조건과 해석](docs/line-visual-abstract.md#양팔-접기-비교) · [3자 비교 원자료](docs/benchmarks/v0.19b-500/fold-comparison.json)

## 기존 보류 9개 장면 · LiNE vs. NeDO

아래는 별도 세션에서 측정한 기존 9개 장면 결과다. VBD를 포함한 위 실험과 계측 시점이 다르다.

- **속도** — 9개 장면 모두 NeDO 10회 + DAT 대비 물리 스텝 p95가 **31.7~53.4%** 줄었다. 장면별 단축률 중앙값은 **37.5%**다.
- **모델 크기** — 파라미터 **29,142개**로 NeDO 113,574개 대비 **74.3%** 줄었다.
- **무관통** — 확정 프레임 사이 교차가 없었던 장면은 **3/9개**다. 저장 자세와 내부 변위까지 모두 통과한 장면은 **2/9개**로 한 점 매달기와 티셔츠 목둘레 들기다.
- **한계** — 양팔 접기에서 49곳 중 45곳이 4겹이 됐지만, 1,800구간 중 1,455구간에 자기 또는 로봇 교차가 남았다. 한 점 매달기의 NeDO 대비 최종 위치 RMSE는 96.89 mm다.

## 동일 시각의 NeDO와 LiNE

### 티셔츠 목둘레 들기·당기기

![작업대에서 티셔츠를 150 mm 들고 45 mm 당기는 모습](docs/benchmarks/v0.19b-500/suite/robot-tshirt-neck-lift/gt_pred.gif)

### 한 점 매달기

![천의 한 점을 잡고 매단 뒤 정지하는 모습](docs/benchmarks/v0.19b-500/evaluation/robot-dangle/gt_pred.gif)

[양팔 사각 천 접기 · 기존 2자 비교 GIF](docs/benchmarks/v0.19b-500/evaluation/robot-square/gt_pred.gif)

## 보류 9개 장면 평가

![물리 스텝 지연시간 p95 비교](docs/benchmarks/v0.19b-500/p95.png)

![프레임 사이 위험 경로 비율 비교](docs/benchmarks/v0.19b-500/unsafe.png)

| 장면 | 정점 | 스텝 p95 (ms) NeDO → LiNE | 경로 무관통률 NeDO → LiNE | LiNE 위험 구간 자기 / 로봇 / 작업대 | 비교 |
|---|---:|---:|---:|---:|---|
| 대각선 접기·밀기 | 289 | 23.98 → 16.15 | 100.00% → 47.03% | 294 / — / — | [GIF](docs/benchmarks/v0.19b-500/suite/diagonal_slide/gt_pred.gif) |
| 두 점 시차 비틀기 | 625 | 31.67 → 14.75 | 100.00% → 61.98% | 211 / — / — | [GIF](docs/benchmarks/v0.19b-500/suite/delayed_twist/gt_pred.gif) |
| 펼쳤다 다시 접기 | 441 | 26.56 → 12.83 | 100.00% → 35.86% | 356 / — / — | [GIF](docs/benchmarks/v0.19b-500/suite/reopen_refold/gt_pred.gif) |
| 깃발 교차축 접기 | 723 | 23.43 → 12.46 | 100.00% → 80.03% | 142 / — / — | [GIF](docs/benchmarks/v0.19b-500/suite/diffcloth-flag-cross/gt_pred.gif) |
| 깃발 비대칭 접기 | 949 | 25.24 → 15.19 | 100.00% → 100.00% | 0 / — / — | [GIF](docs/benchmarks/v0.19b-500/suite/diffcloth-flag-offset/gt_pred.gif) |
| 한 점 매달기 | 625 | 28.77 → 18.60 | 100.00% → 100.00% | 0 / 0 / — | [GIF](docs/benchmarks/v0.19b-500/evaluation/robot-dangle/gt_pred.gif) |
| 스커트 들기·정지 | 735 | 31.93 → 20.11 | 10.92% → 16.75% | 0 / 999 / — | [GIF](docs/benchmarks/v0.19b-500/suite/robot-skirt/gt_pred.gif) |
| 양팔 사각 천 접기 | 1,089 | 33.01 → 22.54 | 23.67% → 19.17% | 675 / 1,344 / — | [GIF](docs/benchmarks/v0.19b-500/evaluation/robot-square/gt_pred.gif) |
| 티셔츠 목둘레 들기·당기기 | 750 | 29.43 → 18.39 | 100.00% → 100.00% | 0 / 0 / 0 | [GIF](docs/benchmarks/v0.19b-500/suite/robot-tshirt-neck-lift/gt_pred.gif) |

- 300 Hz 물리 스텝, 동일 메시·그립 명령·로봇 충돌체를 사용했다. 90스텝 예열 후 3회 측정한 p95의 중앙값이다. 접촉 탐색, 추론, 상태 확정을 포함하며 렌더링과 오프라인 충돌 검사는 분리했다.
- 0 mm IPC 검사에서 위험 구간의 합집합으로 무관통률을 구한 뒤 재생 중 최저값을 표시했다. 분류별 건수는 각 재생의 최댓값이다. 작업대는 티셔츠만 검사했다. GIF는 한 번의 재생을 보여준다.
- **깃발 비대칭 접기**는 확정 경로 무관통률이 100%지만 310번째 스텝의 초기화 경로에서 자기교차 위험이 1건 검출됐다.

### 위치 오차와 떨림

| 장면 | 계산 시간 (s) NeDO → LiNE | LiNE 자유 정점 RMSE (mm) 전체 / 최종 | 정착 변위 RMS (μm) NeDO → LiNE |
|---|---:|---:|---:|
| 대각선 접기·밀기 | 7.94 → 3.96 | 38.80 / 53.01 | 13.29 → 15.05 |
| 두 점 시차 비틀기 | 8.92 → 4.05 | 5.58 / 5.17 | 14.10 → 0.74 |
| 펼쳤다 다시 접기 | 8.43 → 3.94 | 27.58 / 31.12 | 28.27 → 8.20 |
| 깃발 교차축 접기 | 10.39 → 5.21 | 0.96 / 0.82 | 10.11 → 9.66 |
| 깃발 비대칭 접기 | 11.80 → 6.18 | 1.14 / 0.66 | 8.91 → 9.46 |
| 한 점 매달기 | 17.26 → 9.86 | 81.17 / 96.89 | 0.88 → 0.59 |
| 스커트 들기·정지 | 22.29 → 13.27 | 41.42 / 37.33 | 69.72 → 65.05 |
| 양팔 사각 천 접기 | 34.76 → 21.89 | 22.27 / 35.01 | 1384.43 → 765.61 |
| 티셔츠 목둘레 들기·당기기 | 17.15 → 10.27 | 38.79 / 45.14 | 5.92 → 7.54 |

- RMSE는 같은 시각의 NeDO 자유 정점 위치를 기준으로 계산했다. 실제 천에 대한 실측 오차는 확인하지 않았다. 정착 RMS는 정지 구간의 20 Hz 고역통과 변위다.
- 한 점 매달기와 양팔 사각 접기를 각각 3회 재생한 결과 LiNE의 최종 위치·방향 최대 반복 편차는 **0 mm·0°**였다. 양팔 접기의 4겹 지점은 LiNE 45·45·45곳, NeDO 46·36·47곳이었다.
- 별도 고정 명령 연속 접기 검증에서는 B팔이 파지에 실패했다. [검증 조건과 한계](docs/line-v0.19b.md)

## 학습과 추론 과정

![LiNE의 무증류 학습, 물리 스텝당 5회 반복 추론, 독립 충돌 검사](docs/assets/line-v019b-workflow.svg)

## 코드 구성

- **데이터셋** — [로봇 조작 생성](scripts/build_line_v014c_robot.py) · [메시·초기 교차 검사](scripts/prepare_line_v014c_stability.py) · [공개·자체 데이터 통합](scripts/line_mixed_data.py) · [작업대 생성](scripts/line_v019.py)
- **학습** — [무증류 학습](scripts/train_line_v017b.py) · [v0.19B 외력·변형 손실](scripts/line_v019b.py) · [물리·접촉 손실](scripts/train_line_v014c.py) · [공유 모델 5회 추론](scripts/nedo_compact.py)
- **성능 평가** — [속도·떨림·IPC 평가](scripts/benchmark_nedo_mixed.py) · [README 지표·그래프 집계](scripts/report_line_holdout.py) · [학습 대시보드](dashboard/server.py)
- **로봇팔 연동** — MuJoCo의 손끝과 충돌 형상을 천에 전달한다. [티셔츠 목둘레](scripts/run_nedo_robot_tshirt_lift.py) · [스커트](scripts/run_nedo_robot_skirt.py) · [충돌체와 독립 CCD](scripts/robot_cloth_contact.py)

## 개발 환경과 원본

- GPU 학습·추론은 Windows WSL2 Ubuntu 24.04.5, NVIDIA RTX 3070 Laptop GPU, Python 3.14.8, PyTorch 2.14.1+cu126, Triton 3.8.0, Warp 1.18.0+cu12에서 검증했다. [하드웨어·라이브러리 전체](docs/line-training.md#환경과-라이브러리)
- 독립 CCD는 IPC Toolkit 1.6.1을 사용한다. 로봇 재생과 렌더링은 Windows Python 3.13.12, MuJoCo 3.3.7, PyVista 0.47.1·VTK 9.6.0, FFmpeg 7.0.1을 사용한다.
- NeDO 물리 연산은 `df8f894`, 학습 방식은 `5f9e94f`를 참조했다. [NeDO 원본 저장소](https://github.com/zhojyu/nedo) · [공개 학습 코드](https://github.com/zhojyu/nedo/commit/5f9e94f583e08d7ce4c195ea3aca3c5883dafaa4) · [NeDO Apache License 2.0](https://github.com/zhojyu/nedo/blob/df8f8945dabcc45cb35e5b664cddb71f00b40c61/LICENSE)
- Franka Panda 모델은 MuJoCo Menagerie 자산을 사용한다. [Panda Apache License 2.0](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda/LICENSE) · [XPBD 연구](docs/xpbd-readme.md)
