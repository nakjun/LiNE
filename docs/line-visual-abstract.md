# LiNE 시각 초록과 논문용 대표 그림

**LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation**

[국문 PNG](assets/line-v019b-abstract-ko.png) · [국문 PDF](assets/line-v019b-abstract-ko.pdf) · [영문 PNG](assets/line-v019b-abstract.png) · [영문 PDF](assets/line-v019b-abstract.pdf) · [논문 Figure 1 PDF](assets/line-v019b-abstract-figure1.pdf)

![로봇 조작 네 장면, 양팔 접기의 시간별 교차와 최종 겹 수, 9개 장면 평가를 담은 LiNE 시각 초록](assets/line-v019b-abstract-ko.png)

## CVPR 논문의 대표 그림 조사

CVPR 2023~2025의 의복 동역학·로봇 조작 논문 4편에서 독자가 연구 내용을 처음 접하는 대표 그림과 저자 프로젝트 페이지의 결과 구성을 살폈다. 아래는 각 논문의 Figure 1 또는 정성 결과 그림이다. CVPR에 별도 시각 초록 제출 형식이 있다는 의미는 아니다.

| 논문 | 대표 그림에서 읽히는 정보 | LiNE에 반영한 점 |
|---|---|---|
| [HOOD · CVPR 2023, Fig. 1](https://openaccess.thecvf.com/content/CVPR2023/papers/Grigorev_HOOD_Hierarchical_Graphs_for_Generalized_Modelling_of_Clothing_Dynamics_CVPR_2023_paper.pdf#page=1) · [프로젝트](https://rtur.io/hood/) | 무채색 인체에 색이 다른 의복을 입히고, 의복과 자세의 다양성을 가로로 펼쳤다. | 회색 로봇과 주황·청록·분홍·파랑 천으로 조작 대상을 구분했다. |
| [UniGarmentManip · CVPR 2024, Fig. 1](https://openaccess.thecvf.com/content/CVPR2024/papers/Wu_UniGarmentManip_A_Unified_Framework_for_Category-Level_Garment_Manipulation_via_Dense_CVPR_2024_paper.pdf#page=2) · [정성 결과](https://warshallrho.github.io/unigarmentmanip/) | 변형된 옷에서도 대응점과 조작 결과를 연결한다. [Fig. 5](https://openaccess.thecvf.com/content/CVPR2024/papers/Wu_UniGarmentManip_A_Unified_Framework_for_Category-Level_Garment_Manipulation_via_Dense_CVPR_2024_paper.pdf#page=7)에서는 다른 접기 동작을 나란히 제시한다. | 조작 종류를 보여주는 행과 단일 궤적을 시간순으로 보여주는 행을 분리했다. |
| [GarmentPile · CVPR 2025, Fig. 1](https://openaccess.thecvf.com/content/CVPR2025/papers/Wu_GarmentPile_Point-Level_Visual_Affordance_Guided_Retrieval_and_Adaptation_for_Cluttered_CVPR_2025_paper.pdf#page=1) · [프로젝트](https://garmentpile.github.io/) | 가능한 파지와 실패하는 파지를 대조하고, 실패가 생기는 영역에 표시를 붙인다. | 자기교차와 로봇 교차가 발생한 구간을 시간축에 표시해 최종 자세만으로 놓치는 실패를 드러냈다. |
| [PGC · CVPR 2025, Fig. 1](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_PGC_Physics-Based_Gaussian_Cloth_from_a_Single_Pose_CVPR_2025_paper.pdf#page=1) · [프로젝트](https://phys-gaussian-cloth.github.io/) | 전체 옷과 국소 확대를 연결해 작은 형상과 표면의 차이를 확인할 수 있게 한다. | 접힌 천의 전경에 7×7 내부 측정 격자를 병치했다. 숫자는 각 측정선이 천을 통과한 높이의 개수다. |

## 그림을 읽는 법

- **상단** — LiNE v0.19B 추가 500회 모델이 예측한 독립 시뮬레이션 네 장면이다. 왼쪽부터 티셔츠 1.65초, 매달기 1.50초, 스커트 3.50초, 사각 접기 1.10초다. 실물 로봇 촬영과 구분한다.
- **하단 왼쪽** — 한 번의 사각 천 접기에서 1.5초 간격으로 추출한 다섯 자세다. 로봇과 작업대를 숨기고 동일 카메라와 배율을 적용했다. 아래 띠는 300 Hz에서 검사한 1,800개 프레임 사이 구간이다. 자기교차 675개와 로봇 교차 1,344개 중 564개가 겹쳐 위험 구간의 합집합은 1,455개다.
- **하단 오른쪽** — 최종 6초 시점의 목표 영역에서 수직으로 측정했다. 49곳 중 45곳은 4겹, 1곳은 3겹, 2곳은 5겹, 1곳은 9겹으로 측정됐다. 이는 국소 겹 수이며 조작 성공률이 아니다.
- **비교 기준** — RTX 3070 Laptop GPU, 동일 메시·그립·충돌체, NeDO 10회 + DAT와 LiNE 5회. p95 단축률은 장면별 3회 측정한 p95 중앙값으로 비율을 구한 뒤 9개 장면의 중앙값을 취했다. 무관통은 저장 자세와 확정 경로 및 초기화·내부 갱신 자기교차를 모두 검사한 결과다.

## Figure 1 영문 캡션

**LiNE for simulated robotic cloth manipulation.** A shared graph neural network predicts five successive vertex updates per physics step. The top row shows four simulated manipulation tasks. Below, a six-second bimanual fold reaches four layers at 45 of 49 sampled sites, yet continuous collision checks flag 1,455 of 1,800 frame intervals. Across nine held-out scenes, LiNE uses 74.3% fewer parameters than NeDO and reduces median scene-wise p95 step latency by 37.5%. Two scenes pass all tested crossing checks.

## 제작 근거

- 모든 그림은 자체 시뮬레이션의 천 정점·면과 MuJoCo 관절 상태에서 다시 렌더링했다. 참고 논문의 그림 및 영상 프레임은 포함하지 않았다.
- [렌더링과 조판 코드](../scripts/render_line_visual_abstract.py) · [평가 원자료](benchmarks/v0.19b-500/results.json) · [장면별 GIF와 수치](../readme.md) · [파지·학습 설정](line-v0.19b.md)
- 도판은 PyVista·VTK, MuJoCo, ReportLab, PyMuPDF, fontTools와 Brotli로 제작했다. 저장된 궤적과 원본 로봇 자산은 로컬 실험 파일이다. [Pretendard 라이선스](../dashboard/fonts/OFL-Pretendard.txt) · [Franka Panda 자산](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda)
