# Sim2PhysicalAI

**LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation**

로봇이 천을 집고, 들고, 접을 때 천의 움직임을 예측하는 경량 그래프 신경망이다. **LiNE v0.19B · 500스텝**은 물리 스텝마다 같은 GNN을 **5회** 호출한다. 추론에 교사 모델이나 별도 충돌 보정기를 사용하지 않는다.

[학습 설정](docs/line-training.md) · [검증 기록](docs/line-v0.19b.md) · [3자 비교 CSV](docs/benchmarks/v0.19b-500/suite-comparison.csv) · [지표 JSON](docs/benchmarks/v0.19b-500/suite-comparison.json) · [스텝별 시간 NPZ](docs/benchmarks/v0.19b-500/suite-timings-ms.npz) · [릴리즈 노트](docs/releases.md) · [NeDO 원본](https://github.com/zhojyu/nedo)

![LiNE 시각 초록. 양팔 접기의 두 파지점 궤적과 최종 형상, 보류 9개 장면의 p95 단축률과 무관통 장면 수](docs/assets/line-v019b-teaser-ko.png)

[영문 시각 초록](docs/assets/line-v019b-teaser.png) · [논문용 Figure 1 PDF](docs/assets/line-v019b-teaser-figure1.pdf) · [9개 장면 상세 도판](docs/assets/line-v019b-abstract-ko.png) · [그림 해설과 CVPR 사례 조사](docs/line-visual-abstract.md)

## NeDO · VBD · LiNE 비교

- **속도** — 보류 9개 장면에서 LiNE의 스텝 p95 단축률 중앙값은 **NeDO 대비 45.8%, VBD 대비 33.1%**다. 20% 이상 단축한 장면은 NeDO 대비 **9/9개**, VBD 대비 **8/9개**다.
- **관통** — 한 번의 별도 재생에서 저장 자세와 확정 프레임 사이 경로에 교차가 없던 장면은 NeDO 7개, VBD 6개, LiNE 3개다. LiNE는 자기교차와 로봇 관통이 남아 무관통 목표를 달성하지 못했다.
- **모델 크기** — LiNE 29,142개, NeDO 113,574개로 학습 파라미터가 74.3% 적다. VBD는 [Newton 정점 해법에 NeDO 접촉 처리와 DAT를 결합한 구현](scripts/cloth_benchmark/shared_vbd.py)이다.

| 솔버 | 반복 / 스텝 | 장면 p95 중앙값 (ms) | 9개 장면 합계 (s) | 위험 구간 / 전체 | 자세·경로 교차 0건 |
|---|---|---:|---:|---:|---:|
| NeDO | 10회 + DAT | 23.65 | 129.04 | 2,434 / 8,127 | 7/9 |
| VBD | 5회 + DAT | 20.07 | 113.28 | 2,664 / 8,127 | 6/9 |
| LiNE | 5회 | 12.82 | 71.43 | 3,457 / 8,127 | 3/9 |

## 장면별 스텝 지연시간

![3회 측정한 p95 중앙값과 최솟값–최댓값. 스텝 단위 밀리초](docs/benchmarks/v0.19b-500/suite-p95.png)

| 장면 | 정점 | NeDO (ms) | VBD (ms) | LiNE (ms) | NeDO 대비 단축 | VBD 대비 단축 | 동시 재생 |
|---|---:|---:|---:|---:|---:|---:|---|
| 대각선 접기·밀기 | 289 | 23.65 | 13.82 | **12.82** | 45.8% | 7.2% | [GIF](docs/benchmarks/v0.19b-500/three-way/diagonal_slide.gif) |
| 두 점 시차 비틀기 | 625 | 24.65 | 15.43 | **11.91** | 51.7% | 22.8% | [GIF](docs/benchmarks/v0.19b-500/three-way/delayed_twist.gif) |
| 펼쳤다 다시 접기 | 441 | 19.38 | 11.62 | **7.32** | 62.2% | 37.0% | [GIF](docs/benchmarks/v0.19b-500/three-way/reopen_refold.gif) |
| 깃발 교차축 접기 | 723 | 22.81 | 20.07 | **13.66** | 40.1% | 31.9% | [GIF](docs/benchmarks/v0.19b-500/three-way/diffcloth-flag-cross.gif) |
| 깃발 비대칭 접기 | 949 | 21.88 | 17.60 | **10.67** | 51.2% | 39.4% | [GIF](docs/benchmarks/v0.19b-500/three-way/diffcloth-flag-offset.gif) |
| 한 점 매달기 | 625 | 27.59 | 20.85 | **12.64** | 54.2% | 39.4% | [GIF](docs/benchmarks/v0.19b-500/three-way/robot-dangle.gif) |
| 스커트 들기·정지 | 735 | 30.07 | 27.56 | **18.43** | 38.7% | 33.1% | [GIF](docs/benchmarks/v0.19b-500/three-way/robot-skirt.gif) |
| 양팔 사각 천 접기 | 1,089 | 27.83 | 24.60 | **15.82** | 43.1% | 35.7% | [GIF](docs/assets/line-v019b-fold-comparison.gif) |
| 티셔츠 목둘레 당기기 | 750 | 22.14 | 22.76 | **16.48** | 25.6% | 27.6% | [GIF](docs/benchmarks/v0.19b-500/three-way/robot-tshirt-neck-lift.gif) |

- **동일 조건** — RTX 3070 Laptop GPU에서 메시·그립 명령을 고정하고 로봇 장면은 같은 MuJoCo 자세·충돌체를 사용했다. 물리 스텝은 1/300초다. 양팔 사각 접기는 기존 3자 측정을 유지하고 나머지 8개는 세 솔버를 모두 재측정했다.
- **계측** — 각 솔버를 90스텝 예열하고 3라운드 동안 실행 순서를 순환했다. 접촉 탐색부터 상태 확정·GPU 동기화까지 포함한다. 렌더링과 오프라인 IPC 검사는 별도로 진행했다.
- **집계** — 각 장면에서 3회 측정한 p95와 총시간의 중앙값을 각각 사용했다. 단축률은 장면마다 `1 − LiNE p95 / 기준 p95`로 계산한 뒤 9개 값의 중앙값을 취했다. 그래프의 세로선은 3회 범위다.

## 장면별 관통 검사

![확정 프레임 사이 위험 구간 비율. 낮을수록 양호](docs/benchmarks/v0.19b-500/suite-unsafe.png)

| 장면 | 전체 구간 | NeDO 위험 | VBD 위험 | LiNE 위험 | 자기교차 N / V / L | 로봇 관통 N / V / L |
|---|---:|---:|---:|---:|---:|---:|
| 대각선 접기·밀기 | 555 | 0 | 0 | 294 | 0 / 0 / 294 | — / — / — |
| 두 점 시차 비틀기 | 555 | 0 | 0 | 211 | 0 / 0 / 211 | — / — / — |
| 펼쳤다 다시 접기 | 555 | 0 | 0 | 356 | 0 / 0 / 356 | — / — / — |
| 깃발 교차축 접기 | 711 | 0 | 0 | 142 | 0 / 0 / 142 | — / — / — |
| 깃발 비대칭 접기 | 771 | 0 | 0 | 0 | 0 / 0 / 0 | — / — / — |
| 한 점 매달기 | 990 | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 스커트 들기·정지 | 1,200 | 1,076 | 1,065 | 999 | 0 / 0 / 0 | 1076 / 1065 / 999 |
| 양팔 사각 천 접기 | 1,800 | 1,358 | 1,384 | 1,455 | 47 / 30 / 675 | 1349 / 1382 / 1344 |
| 티셔츠 목둘레 당기기 | 990 | 0 | 215 | 0 | 0 / 0 / 0 | 0 / 192 / 0 |

- **N / V / L**은 NeDO / VBD / LiNE 순이다. 각 방법을 한 번씩 별도 재생해 0 mm IPC 검사를 수행했다. 같은 구간에서 검출된 자기·로봇·작업대 교차는 합집합으로 한 번만 센다. 작업대는 티셔츠 장면에서만 검사했다. VBD는 로봇 192구간과 작업대 25구간 중 2구간이 겹쳐 총 215구간이었다. NeDO와 LiNE는 이 장면에서 교차가 없었다.
- **실패 양상** — 스커트에서는 세 솔버의 자기교차가 모두 0건이었지만 로봇 관통은 1,200구간 중 1,076 / 1,065 / 999구간이었다. 양팔 접기에서는 LiNE의 자기교차가 675구간으로 NeDO 47구간, VBD 30구간보다 많았다.
- **내부 경로** — LiNE의 별도 [초기화·내부 갱신 검사](docs/benchmarks/v0.19b-500/results.json)까지 통과한 장면은 한 점 매달기와 티셔츠 목둘레 들기다. 깃발 비대칭 접기는 초기화 단계에서 자기교차 위험이 1건 발생했다. 이 추가 검사는 3자 비교 표에서 제외했다.

### 계산 시간 · 위치 오차 · 떨림

| 장면 | 시간 (s) N / V / L | VBD RMSE (mm) 전체 / 최종 | LiNE RMSE (mm) 전체 / 최종 | 정착 RMS (μm) N / V / L |
|---|---:|---:|---:|---:|
| 대각선 접기·밀기 | 7.64 / 5.09 / 3.60 | 17.01 / 17.07 | 40.98 / 59.25 | 13.45 / 55.62 / 15.05 |
| 두 점 시차 비틀기 | 7.86 / 5.33 / 3.76 | 10.55 / 3.20 | 5.98 / 6.78 | 21.27 / 1.37 / 0.74 |
| 펼쳤다 다시 접기 | 7.59 / 5.15 / 3.47 | 33.15 / 58.13 | 27.54 / 31.26 | 46.25 / 89.19 / 8.20 |
| 깃발 교차축 접기 | 10.04 / 8.36 / 5.16 | 2.12 / 1.22 | 0.98 / 0.83 | 10.09 / 5.55 / 9.66 |
| 깃발 비대칭 접기 | 10.55 / 8.44 / 5.41 | 3.12 / 0.67 | 1.05 / 0.66 | 9.00 / 3.99 / 9.46 |
| 한 점 매달기 | 16.39 / 12.60 / 8.88 | 86.05 / 96.98 | 83.58 / 96.82 | 1.30 / 3.12 / 0.59 |
| 스커트 들기·정지 | 21.12 / 22.53 / 12.11 | 72.14 / 53.63 | 41.96 / 39.13 | 70.91 / 627.22 / 65.05 |
| 양팔 사각 천 접기 | 31.78 / 29.90 / 19.43 | 23.48 / 34.85 | 22.27 / 35.01 | 1384.43 / 1346.24 / 765.61 |
| 티셔츠 목둘레 당기기 | 16.06 / 15.88 / 9.60 | 194.21 / 232.66 | 24.19 / 23.78 | 3.41 / 1155.21 / 7.54 |

- 자유 정점 RMSE는 같은 시각의 NeDO 궤적과의 차이다. 실제 천과의 오차는 측정하지 않았다. 동일 입력에서 NeDO 궤적도 재생마다 차이가 있었다. [재생 간 차이](docs/line-visual-abstract.md#재생-간-차이)를 함께 확인할 수 있다. 정착 RMS는 정지 구간에서 20 Hz 고역통과 필터로 분리한 변위다.
- [별도 반복 평가](docs/line-v0.19b.md)에서 한 점 매달기와 양팔 사각 접기를 3회 재생했을 때 LiNE의 최종 위치·방향 최대 편차는 0 mm·0°였다. 고정 명령 연속 접기 검증에서는 B팔이 파지에 실패했다.

## 동일 시각의 세 솔버

각 GIF는 같은 카메라와 시뮬레이션 시각을 사용한다. 빨간 띠는 교차가 발생한 구간이다.

### 양팔 사각 천 접기

6초 후 목표 영역 49곳 중 4겹이 된 지점은 NeDO 46곳, VBD 49곳, LiNE 45곳이었다. [겹 수와 시간별 교차 기록](docs/benchmarks/v0.19b-500/fold-comparison.json)

![양팔 사각 접기 3자 비교](docs/assets/line-v019b-fold-comparison.gif)

### 티셔츠 목둘레 들기·당기기

![티셔츠 목둘레 들기와 당기기 3자 비교](docs/benchmarks/v0.19b-500/three-way/robot-tshirt-neck-lift.gif)

### 한 점 매달기

![천 한 점을 들어 올린 뒤 정지하는 3자 비교](docs/benchmarks/v0.19b-500/three-way/robot-dangle.gif)

## 학습과 추론 과정

![LiNE의 무증류 학습, 물리 스텝당 5회 반복 추론, 독립 충돌 검사](docs/assets/line-v019b-workflow.svg)

## 코드 구성

- **데이터셋** — [로봇 조작 생성](scripts/build_line_v014c_robot.py) · [메시·초기 교차 검사](scripts/prepare_line_v014c_stability.py) · [공개·자체 데이터 통합](scripts/line_mixed_data.py) · [작업대 생성](scripts/line_v019.py)
- **학습** — [무증류 학습](scripts/train_line_v017b.py) · [v0.19B 외력·변형 손실](scripts/line_v019b.py) · [물리·접촉 손실](scripts/train_line_v014c.py) · [공유 모델 5회 추론](scripts/nedo_compact.py)
- **성능 평가** — [속도·떨림·IPC 평가](scripts/benchmark_nedo_mixed.py) · [3자 교차 계측](scripts/benchmark_line_visual_vbd.py) · [지표·그래프 집계](scripts/report_line_three_way.py) · [동기화 GIF](scripts/render_line_fold_comparison.py) · [학습 대시보드](dashboard/server.py)
- **로봇팔 연동** — MuJoCo의 손끝과 충돌 형상을 천에 전달한다. [티셔츠 목둘레](scripts/run_nedo_robot_tshirt_lift.py) · [스커트](scripts/run_nedo_robot_skirt.py) · [충돌체와 독립 CCD](scripts/robot_cloth_contact.py)

## 개발 환경과 원본

- GPU 학습·추론은 Windows WSL2 Ubuntu 24.04.5, NVIDIA RTX 3070 Laptop GPU, Python 3.14.8, PyTorch 2.14.1+cu126, Triton 3.8.0, Warp 1.18.0+cu12에서 검증했다. [하드웨어·라이브러리 전체](docs/line-training.md#환경과-라이브러리)
- 독립 CCD는 IPC Toolkit 1.6.1을 사용한다. 로봇 재생과 렌더링은 Windows Python 3.13.12, MuJoCo 3.3.7, PyVista 0.47.1·VTK 9.6.0, FFmpeg 7.0.1을 사용한다.
- NeDO 물리 연산은 `df8f894`, 학습 방식은 `5f9e94f`를 참조했다. [NeDO 원본 저장소](https://github.com/zhojyu/nedo) · [공개 학습 코드](https://github.com/zhojyu/nedo/commit/5f9e94f583e08d7ce4c195ea3aca3c5883dafaa4) · [NeDO Apache License 2.0](https://github.com/zhojyu/nedo/blob/df8f8945dabcc45cb35e5b664cddb71f00b40c61/LICENSE)
- Franka Panda 모델은 MuJoCo Menagerie 자산을 사용한다. [Panda Apache License 2.0](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda/LICENSE) · [XPBD 연구](docs/xpbd-readme.md)
