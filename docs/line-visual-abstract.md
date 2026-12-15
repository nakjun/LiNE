# LiNE 시각 초록과 논문용 대표 그림

**LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation**

[국문 PNG](assets/line-v019b-teaser-ko.png) · [국문 PDF](assets/line-v019b-teaser-ko.pdf) · [영문 PNG](assets/line-v019b-teaser.png) · [영문 PDF](assets/line-v019b-teaser.pdf) · [논문 Figure 1 PDF](assets/line-v019b-teaser-figure1.pdf)

![두 번의 접기와 최종 형상, 9개 장면의 스텝 p95 단축률과 교차가 없던 장면 수](assets/line-v019b-teaser-ko.png)

- **상단** — 같은 GNN을 물리 스텝마다 다섯 번 호출한다. 가운데 세 그림은 시뮬레이션의 서로 다른 시점이다.
- **양팔 접기** — 고정된 v0.19B 500회 모델의 1.2초, 4.2초, 6.0초 천 형상을 같은 카메라 각도와 축척으로 투영했다. 주황색 점은 각 팔의 파지 정점이며, 실선은 지나온 경로, 점선은 파지를 해제할 때까지의 남은 경로다. 그리퍼와 기준면은 설명용으로 단순화했다.
- **최종 형상** — 목표 영역을 7×7 지점에서 검사했다. 파란 점은 네 겹, 주황색은 다른 겹 수로, 49곳 중 45곳이 네 겹이었다. 이 값으로 교차 여부를 판단할 수 없다.
- **하단** — 왼쪽은 장면별 p95 단축률의 중앙값이다. 오른쪽 점 하나는 [장면별 실험 표](line-v0.19b-results.md#장면별-스텝-지연시간)의 한 장면이며 왼쪽부터 표와 같은 순서다. 별도 재생의 저장 자세와 확정 경로에서 교차가 없으면 솔버 색, 교차가 검출되면 회색으로 표시했다.

## Figure 1 영문 캡션

**LiNE for simulated robotic cloth manipulation.** LiNE applies a shared graph neural network five times per physics step. The sequence shows two successive grasps and the final cloth shape. Solid and dashed curves trace the held vertex before and after each snapshot. The grippers are schematic. At 6 s, 45 of 49 probe sites have four layers. Across nine held-out scenes, the median reduction in p95 step latency was 45.8% relative to NeDO and 33.1% relative to shared-contact VBD. Colored dots mark scenes with no detected crossings at stored poses or along committed frame transitions in one separate rollout per solver.

## 9개 장면 상세 도판

[국문 PNG](assets/line-v019b-abstract-ko.png) · [국문 PDF](assets/line-v019b-abstract-ko.pdf) · [영문 PNG](assets/line-v019b-abstract.png) · [영문 PDF](assets/line-v019b-abstract.pdf) · [상세 비교 PDF](assets/line-v019b-abstract-figure1.pdf)

![9개 장면에서 측정한 세 솔버의 지연시간과 위험 구간, 양팔 접기 4겹 비교](assets/line-v019b-abstract-ko.png)

## CVPR 논문의 대표 그림 조사

CVPR 2023~2025의 의복 동역학·로봇 조작 논문 4편에서 독자가 연구 내용을 처음 접하는 대표 그림과 저자 프로젝트 페이지의 결과 구성을 살폈다. 아래는 각 논문의 Figure 1 또는 정성 결과 그림이다. CVPR에 별도 시각 초록 제출 형식이 있다는 의미는 아니다.

| 논문 | 대표 그림에서 읽히는 정보 | LiNE에 반영한 점 |
|---|---|---|
| [HOOD · CVPR 2023, Fig. 1](https://openaccess.thecvf.com/content/CVPR2023/papers/Grigorev_HOOD_Hierarchical_Graphs_for_Generalized_Modelling_of_Clothing_Dynamics_CVPR_2023_paper.pdf#page=1) · [프로젝트](https://rtur.io/hood/) | 무채색 인체에 색이 다른 의복을 입히고, 의복과 자세의 다양성을 가로로 펼쳤다. | 회색 로봇과 주황·청록·분홍·파랑 천으로 조작 대상을 구분했다. |
| [UniGarmentManip · CVPR 2024, Fig. 1](https://openaccess.thecvf.com/content/CVPR2024/papers/Wu_UniGarmentManip_A_Unified_Framework_for_Category-Level_Garment_Manipulation_via_Dense_CVPR_2024_paper.pdf#page=2) · [정성 결과](https://warshallrho.github.io/unigarmentmanip/) | 변형된 옷에서도 대응점과 조작 결과를 연결한다. [Fig. 5](https://openaccess.thecvf.com/content/CVPR2024/papers/Wu_UniGarmentManip_A_Unified_Framework_for_Category-Level_Garment_Manipulation_via_Dense_CVPR_2024_paper.pdf#page=7)에서는 다른 접기 동작을 나란히 제시한다. | 조작 예시와 세 솔버의 정량 비교를 분리하고 같은 시간축에서 위험 구간을 표시했다. |
| [GarmentPile · CVPR 2025, Fig. 1](https://openaccess.thecvf.com/content/CVPR2025/papers/Wu_GarmentPile_Point-Level_Visual_Affordance_Guided_Retrieval_and_Adaptation_for_Cluttered_CVPR_2025_paper.pdf#page=1) · [프로젝트](https://garmentpile.github.io/) | 가능한 파지와 실패하는 파지를 대조하고, 실패가 생기는 영역에 표시를 붙인다. | 자기교차와 로봇 교차가 발생한 구간을 시간축에 표시해 최종 자세만으로 놓치는 실패를 드러냈다. |
| [PGC · CVPR 2025, Fig. 1](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_PGC_Physics-Based_Gaussian_Cloth_from_a_Single_Pose_CVPR_2025_paper.pdf#page=1) · [프로젝트](https://phys-gaussian-cloth.github.io/) | 전체 옷과 국소 확대를 연결해 작은 형상과 표면의 차이를 확인할 수 있게 한다. | 접힌 천의 전경에 7×7 내부 측정 격자를 병치했다. 파란 점은 4겹, 주황색 점은 다른 겹 수를 나타낸다. |

## 9개 장면에서 측정한 결과

- **스텝 p95** — 각 장면에서 LiNE의 단축률을 따로 계산한 뒤 중앙값을 구했다. NeDO 대비 **45.8%**, VBD 대비 **33.1%**다. NeDO 대비 20% 이상 단축한 장면은 9개다.
- **공통 교차 검사** — 솔버마다 8,127개 확정 구간을 검사했다. 위험 구간은 NeDO 2,434개, VBD 2,664개, LiNE 3,457개다. 시간 단축률은 장면별 중앙값이고, 구간 수는 각 장면의 길이를 그대로 반영한 합계다.
- **데이터** — [9개 장면 표](line-v0.19b-results.md) · [동기화 GIF](../readme.md#로봇-조작) · [세 방법의 측정 결과 CSV](benchmarks/v0.19b-500/suite-comparison.csv) · [실행 순서·입력 해시·교차 구간 JSON](benchmarks/v0.19b-500/suite-comparison.json) · [스텝별 시간 NPZ](benchmarks/v0.19b-500/suite-timings-ms.npz)
- **실험 구성** — 289~1,089개 정점, 300 Hz, RTX 3070 Laptop GPU, PyTorch 2.14.1+cu126, Warp 1.18.0을 사용했다. 양팔 사각 접기는 기존 3자 결과를 유지하고, 나머지 8개는 세 솔버를 다시 실행했다. 메시·그립 명령과 로봇의 관절 자세·충돌체를 대조했다. 솔버 비교는 각 장면 안에서 같은 세션으로 진행했다.
- **솔버** — NeDO는 GNN 10회 + DAT, VBD는 1 서브스텝에 5회 순회 + DAT, LiNE는 GNN 5회다. [통합 VBD](../scripts/cloth_benchmark/shared_vbd.py)는 Newton 정점 해법과 NeDO의 접촉 탐색·상태 전이를 조합했다. Newton 단독 실행 및 학습용 고정밀 VBD와 설정이 다르다.
- **계측** — 솔버별 90스텝 예열 후 NeDO → VBD → LiNE, VBD → LiNE → NeDO, LiNE → NeDO → VBD 순으로 측정했다. 매 스텝 준비부터 상태 확정과 GPU 동기화까지 시간을 쟀다. 장면별 단축률은 1 − LiNE의 3회 p95 중앙값 / 비교 솔버의 3회 p95 중앙값이다. NPZ의 각 키는 장면명과 솔버 키를 점으로 연결한 값이며 배열의 각 행은 한 라운드의 스텝별 시간(ms)이다.
- **재생과 검사** — 솔버별로 속도 측정과 별개로 한 번 재생했다. 0 mm IPC로 저장 자세와 확정 프레임 사이 경로를 검사했다. 자기·로봇·작업대 교차가 겹치면 해당 구간을 한 번만 센다. 작업대는 티셔츠에서만 검사했다. 한 번의 재생으로 실패 확률을 추정할 수 없으며 여러 재생 중 최저 무관통률을 기록한 [초기 2자 평가](line-v0.19b.md)와 구분한다.

## 재생 간 차이

최초 2자 평가의 일반 재생과 이번 재생의 자유 정점 위치를 같은 솔버끼리 비교했다. 양팔 사각 접기는 기존 3자 궤적을 유지했고, 나머지 8개 장면의 VBD는 이전 3자 비교 궤적이 없어 제외했다. 두 번의 재생에서 발생한 차이로, 표준편차를 추정한 값은 아니다.

| 장면 | NeDO 재생 간 RMSE (mm) | LiNE 재생 간 RMSE (mm) |
|---|---:|---:|
| 대각선 접기·밀기 | 16.841 | 0.000 |
| 두 점 시차 비틀기 | 2.727 | 0.000 |
| 펼쳤다 다시 접기 | 2.963 | 0.000 |
| 깃발 교차축 접기 | 0.253 | 0.000 |
| 깃발 비대칭 접기 | 0.387 | 0.000 |
| 한 점 매달기 | 17.200 | 0.000 |
| 스커트 들기·정지 | 13.583 | 0.000 |
| 티셔츠 목둘레 들기 | 19.405 | 0.000 |

동일한 입력에도 NeDO의 궤적이 달라질 수 있다. [실험 결과표](line-v0.19b-results.md)의 방법 간 RMSE는 각 장면의 3자 비교에 쓰인 NeDO 재생을 기준으로 다시 계산했다. 따라서 기존 2자 평가와의 RMSE 차이를 LiNE 모델 변경 효과로 해석할 수 없다.

## 양팔 접기 상세 비교

양팔 접기에서 LiNE의 스텝 p95는 **NeDO 대비 43.1%, VBD 대비 35.7%** 낮았다. 최종 4겹 지점은 LiNE 45곳, NeDO 46곳, VBD 49곳이었다.

![양팔 사각 천 접기 세 솔버 동기화 재생](assets/line-v019b-fold-comparison.gif)

| 솔버 | 반복 / 스텝 | p95 중앙값 (ms) | 3회 범위 (ms) | 4겹 지점 | 자기 / 로봇 위험 구간 | 위험 구간 합집합 |
|---|---|---:|---:|---:|---:|---:|
| LiNE | 5 | **15.82** | 13.99–16.06 | 45/49 | 675 / 1,344 | 1,455/1,800 |
| NeDO | 10 + DAT | **27.83** | 27.73–29.43 | 46/49 | 47 / 1,349 | 1,358/1,800 |
| VBD | 5 + DAT | **24.60** | 22.25–25.43 | 49/49 | 30 / 1,382 | 1,384/1,800 |

- 정점 1,089개와 6초간의 제어 명령을 고정했다. [양팔 접기 JSON](benchmarks/v0.19b-500/fold-comparison.json)에서 동일한 계측과 일반 재생 1번을 가져왔다. 4겹 지점 수는 목표 영역 내부의 7×7 수직선에서 계산한 국소 형상 지표다.
- **해석** — 이 조건에서는 LiNE의 p95가 가장 낮았고, VBD의 4겹 지점이 가장 많았으며, NeDO의 위험 구간 합집합이 가장 작았다. LiNE의 자기교차는 675구간으로 두 기준보다 많았다.

## 상세 도판을 읽는 법

- **상단** — LiNE v0.19B 추가 500회 모델의 시뮬레이션이다. 왼쪽부터 티셔츠 1.65초, 매달기 1.50초, 스커트 3.50초, 사각 접기 1.10초다.
- **중앙** — 왼쪽 막대 길이는 스텝 p95와 비례한다. 오른쪽 띠는 각 장면의 시작부터 끝까지를 같은 폭으로 표시한다. 빨간 부분이 위험 구간이며 숫자는 전체 구간에서 차지하는 비율(%)이다. 장면마다 총 길이가 다르므로 띠의 폭만으로 절대 시간을 비교할 수 없다.
- **하단** — 동일한 카메라와 배율로 6.0초의 양팔 접기 결과를 표시했다. [기존 시간별 상세 도판](https://github.com/nakjun/Sim2PhysicalAI/blob/3cb84fe/docs/assets/line-v019b-abstract-ko.png)에서 중간 시점을 확인할 수 있다.

## 상세 도판 영문 캡션

**LiNE for simulated robotic cloth manipulation.** The top row shows four LiNE rollouts with five shared graph network updates per physics step. Across nine held-out scenes, the median scene-wise reduction in p95 step latency was 45.8% relative to NeDO and 33.1% relative to VBD with shared contact handling. Latencies are medians of three runs per scene. Red segments mark intervals with cloth self-intersection or penetration of the robot or worktop in one separate rollout. LiNE had more unsafe intervals overall. In the bimanual fold at 6 s, NeDO, VBD and LiNE reached four layers at 46, 49 and 45 of 49 probe sites, respectively.

## 제작 근거

- 모든 그림은 자체 시뮬레이션의 천 정점·면과 MuJoCo 관절 상태에서 다시 렌더링했다. 참고 논문의 그림 및 영상 프레임은 포함하지 않았다.
- [세 솔버 계측](../scripts/benchmark_line_visual_vbd.py) · [9개 장면 집계](../scripts/report_line_three_way.py) · [양팔 접기 검증](../scripts/line_visual_comparison.py) · [비교 GIF](../scripts/render_line_fold_comparison.py)
- [요약 도판 코드](../scripts/render_line_teaser.py) · [상세 도판 코드](../scripts/render_line_visual_abstract.py) · [평가 원자료](benchmarks/v0.19b-500/suite-comparison.json) · [장면별 GIF](../readme.md#로봇-조작) · [정량 지표](line-v0.19b-results.md) · [파지·학습 설정](line-v0.19b.md)
- 도판은 PyVista·VTK, MuJoCo, ReportLab, PyMuPDF, fontTools와 Brotli로 제작했다. 저장된 궤적과 원본 로봇 자산은 로컬 실험 파일이다. [Pretendard 라이선스](../dashboard/fonts/OFL-Pretendard.txt) · [Franka Panda 자산](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda)
