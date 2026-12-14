# LiNE 시각 초록과 논문용 대표 그림

**LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation**

[국문 PNG](assets/line-v019b-abstract-ko.png) · [국문 PDF](assets/line-v019b-abstract-ko.pdf) · [영문 PNG](assets/line-v019b-abstract.png) · [영문 PDF](assets/line-v019b-abstract.pdf) · [논문 Figure 1 PDF](assets/line-v019b-abstract-figure1.pdf)

![로봇 조작 네 장면, 양팔 접기 세 솔버의 시간별 형상·교차·속도 및 9개 장면 평가를 담은 LiNE 시각 초록](assets/line-v019b-abstract-ko.png)

## CVPR 논문의 대표 그림 조사

CVPR 2023~2025의 의복 동역학·로봇 조작 논문 4편에서 독자가 연구 내용을 처음 접하는 대표 그림과 저자 프로젝트 페이지의 결과 구성을 살폈다. 아래는 각 논문의 Figure 1 또는 정성 결과 그림이다. CVPR에 별도 시각 초록 제출 형식이 있다는 의미는 아니다.

| 논문 | 대표 그림에서 읽히는 정보 | LiNE에 반영한 점 |
|---|---|---|
| [HOOD · CVPR 2023, Fig. 1](https://openaccess.thecvf.com/content/CVPR2023/papers/Grigorev_HOOD_Hierarchical_Graphs_for_Generalized_Modelling_of_Clothing_Dynamics_CVPR_2023_paper.pdf#page=1) · [프로젝트](https://rtur.io/hood/) | 무채색 인체에 색이 다른 의복을 입히고, 의복과 자세의 다양성을 가로로 펼쳤다. | 회색 로봇과 주황·청록·분홍·파랑 천으로 조작 대상을 구분했다. |
| [UniGarmentManip · CVPR 2024, Fig. 1](https://openaccess.thecvf.com/content/CVPR2024/papers/Wu_UniGarmentManip_A_Unified_Framework_for_Category-Level_Garment_Manipulation_via_Dense_CVPR_2024_paper.pdf#page=2) · [정성 결과](https://warshallrho.github.io/unigarmentmanip/) | 변형된 옷에서도 대응점과 조작 결과를 연결한다. [Fig. 5](https://openaccess.thecvf.com/content/CVPR2024/papers/Wu_UniGarmentManip_A_Unified_Framework_for_Category-Level_Garment_Manipulation_via_Dense_CVPR_2024_paper.pdf#page=7)에서는 다른 접기 동작을 나란히 제시한다. | 조작 종류를 보여주는 행과 단일 궤적을 시간순으로 보여주는 행을 분리했다. |
| [GarmentPile · CVPR 2025, Fig. 1](https://openaccess.thecvf.com/content/CVPR2025/papers/Wu_GarmentPile_Point-Level_Visual_Affordance_Guided_Retrieval_and_Adaptation_for_Cluttered_CVPR_2025_paper.pdf#page=1) · [프로젝트](https://garmentpile.github.io/) | 가능한 파지와 실패하는 파지를 대조하고, 실패가 생기는 영역에 표시를 붙인다. | 자기교차와 로봇 교차가 발생한 구간을 시간축에 표시해 최종 자세만으로 놓치는 실패를 드러냈다. |
| [PGC · CVPR 2025, Fig. 1](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_PGC_Physics-Based_Gaussian_Cloth_from_a_Single_Pose_CVPR_2025_paper.pdf#page=1) · [프로젝트](https://phys-gaussian-cloth.github.io/) | 전체 옷과 국소 확대를 연결해 작은 형상과 표면의 차이를 확인할 수 있게 한다. | 접힌 천의 전경에 7×7 내부 측정 격자를 병치했다. 파란 점은 4겹, 주황색 점은 다른 겹 수를 나타낸다. |

## 양팔 접기 비교

양팔 접기에서 LiNE의 스텝 p95는 **NeDO 대비 43.1%, VBD 대비 35.7%** 낮았다. 최종 4겹 지점은 LiNE 45곳, NeDO 46곳, VBD 49곳이었다.

![양팔 사각 천 접기 세 솔버 동기화 재생](assets/line-v019b-fold-comparison.gif)

| 솔버 | 반복 / 스텝 | p95 중앙값 (ms) | 3회 범위 (ms) | 4겹 지점 | 자기 / 로봇 위험 구간 | 위험 구간 합집합 |
|---|---|---:|---:|---:|---:|---:|
| LiNE | 5 | **15.82** | 13.99–16.06 | 45/49 | 675 / 1,344 | 1,455/1,800 |
| NeDO | 10 + DAT | **27.83** | 27.73–29.43 | 46/49 | 47 / 1,349 | 1,358/1,800 |
| VBD | 5 + DAT | **24.60** | 22.25–25.43 | 49/49 | 30 / 1,382 | 1,384/1,800 |

- **대상** — 고정된 양팔 사각 접기 한 장면이다. 1,089개 정점과 6초간의 제어 명령, 그립, MuJoCo 관절 자세와 충돌체 정점·면을 대조했다. 입력 해시는 [비교 JSON](benchmarks/v0.19b-500/fold-comparison.json)에 기록했다.
- **설정** — LiNE는 GNN 5회, NeDO는 GNN 10회 + DAT, VBD는 색상 순회 5회 + DAT다. [통합 VBD](../scripts/cloth_benchmark/shared_vbd.py)는 Newton 정점 해법과 NeDO의 접촉 탐색·상태 전이를 공유한다. Newton 단독 실행 또는 학습용 고정밀 VBD와는 설정이 다르다.
- **계측** — RTX 3070 Laptop GPU, PyTorch 2.14.1+cu126, Warp 1.18.0. 솔버별 90스텝 예열 후 총 3라운드를 실행했다. 순서는 NeDO → VBD → LiNE, VBD → LiNE → NeDO, LiNE → NeDO → VBD다. 매 스텝 시작부터 상태 확정과 GPU 동기화까지 시간을 쟀다. 1,800스텝의 p95를 각 라운드에서 구하고 중앙값과 최솟값–최댓값을 표시했다. 그림의 단축률은 1 − LiNE 중앙값 / 비교 대상 중앙값이다.
- **별도 재생** — 렌더링과 IPC 검사는 속도 측정에서 분리했다. LiNE와 NeDO는 기존 일반 재생 1번을 사용했고 VBD는 같은 입력을 한 번 재생했다. 다른 두 방법의 반복 중 최저 무관통률을 사용하는 기존 9장면 표와 구분한다. 세 솔버의 속도·겹 수·교차 결과는 이 장면에 한정된다.

- **세션 간 차이** — 기존 9장면 평가의 양팔 접기는 NeDO 33.01 ms, LiNE 22.54 ms였다. 이번 비교 전 VBD만 따로 계측한 값은 22.87 ms였다. 그래프에는 한 세션 내에서 순서를 순환한 세 솔버의 결과만 사용했다. 다른 세션의 수치를 섞어 단축률을 계산하지 않았다.
- **해석** — 이 조건에서는 LiNE의 p95가 가장 낮았고, VBD의 4겹 지점이 가장 많았으며, NeDO의 위험 구간 합집합이 가장 작았다. LiNE의 자기교차는 675구간으로 두 기준보다 많았다.

## 그림을 읽는 법

- **상단** — LiNE v0.19B 추가 500회 모델의 시뮬레이션이다. 왼쪽부터 티셔츠 1.65초, 매달기 1.50초, 스커트 3.50초, 사각 접기 1.10초다.
- **중앙** — 같은 카메라와 배율로 1.5·3.0·4.5·6.0초의 천을 표시했다. 최종 목표 영역의 7×7 수직선으로 겹 수를 계산했다. 4겹 지점 비율은 국소 형상 지표이며 조작 성공률로 해석하지 않는다.
- **위험 구간** — 빨간 띠는 0~6초의 확정 프레임 사이에서 0 mm IPC로 자기교차 또는 로봇 교차가 검출된 구간이다. LiNE의 675개 자기교차와 1,344개 로봇 교차 중 564개는 같은 구간이다. 이 장면에서는 작업대 교차를 따로 검사하지 않았다.
- **맨 아래** — 기존 [보류 9개 장면](benchmarks/v0.19b-500/results.json)의 LiNE와 NeDO만 비교한다. 전체 무관통은 저장 자세·확정 경로와 초기화·내부 갱신까지 모두 통과해야 한다. [이전 LiNE 단일 궤적 상세 도판](https://github.com/nakjun/Sim2PhysicalAI/blob/31bf43bc8a5bd0cf1ddc9905056a922e17c9f7fb/docs/assets/line-v019b-abstract-ko.png)

## Figure 1 영문 캡션

**LiNE for simulated robotic cloth manipulation.** A single graph neural network performs five updates per physics step. The top row shows four LiNE rollouts. In a bimanual fold with identical gripper commands, LiNE reduces p95 step latency by 43.1% relative to NeDO and by 35.7% relative to VBD with shared contact handling and DAT. LiNE reaches four layers at 45 of 49 sites, compared with 46 for NeDO and 49 for VBD. Red intervals indicate cloth self-intersection or robot penetration. The footer reports a separate nine-scene evaluation of LiNE and NeDO.

## 제작 근거

- 모든 그림은 자체 시뮬레이션의 천 정점·면과 MuJoCo 관절 상태에서 다시 렌더링했다. 참고 논문의 그림 및 영상 프레임은 포함하지 않았다.
- [세 솔버 계측](../scripts/benchmark_line_visual_vbd.py) · [지표 대조](../scripts/line_visual_comparison.py) · [비교 GIF](../scripts/render_line_fold_comparison.py)
- [렌더링과 조판 코드](../scripts/render_line_visual_abstract.py) · [평가 원자료](benchmarks/v0.19b-500/results.json) · [장면별 GIF와 수치](../readme.md) · [파지·학습 설정](line-v0.19b.md)
- 도판은 PyVista·VTK, MuJoCo, ReportLab, PyMuPDF, fontTools와 Brotli로 제작했다. 저장된 궤적과 원본 로봇 자산은 로컬 실험 파일이다. [Pretendard 라이선스](../dashboard/fonts/OFL-Pretendard.txt) · [Franka Panda 자산](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda)
