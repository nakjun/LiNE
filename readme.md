# Sim2PhysicalAI

**LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation**

LiNE는 로봇이 천을 집고, 들고, 접을 때의 움직임을 예측하는 경량 그래프 신경망이다. **파라미터 29,142개**를 공유해 물리 스텝마다 **5회** 호출하며, 추론에 교사 모델이나 별도 충돌 보정기를 사용하지 않는다.

[실험 결과 전체](docs/line-v0.19b-results.md) · [학습 설정](docs/line-training.md) · [논문용 Figure 1](docs/assets/line-v019b-teaser-figure1.pdf) · [릴리즈 노트](docs/releases.md) · [NeDO 원본](https://github.com/zhojyu/nedo)

![LiNE 시각 초록. 양팔 접기의 두 파지점 궤적과 최종 형상, 보류 9개 장면의 p95 단축률과 무관통 장면 수](docs/assets/line-v019b-teaser-ko.png)

**LiNE v0.19B · 추가 학습 500회**를 고정해 보류 9개 장면에서 비교했다.

- **속도** — LiNE의 스텝 p95가 9개 장면 모두에서 가장 낮았다. 장면별 단축률 중앙값은 **NeDO 대비 45.8%, VBD 대비 33.1%**다.
- **관통** — 저장 자세와 확정 경로에서 교차가 없던 장면은 NeDO **7/9**, VBD **6/9**, LiNE **3/9**다. LiNE는 자기교차와 로봇 관통이 남아 무관통 목표를 달성하지 못했다.

[로봇 조작 4장면](#로봇-조작) · [천과 깃발 5장면](#천과-깃발) · [비교 그래프](#정량-비교) · [학습과 추론 과정](#학습과-추론-과정) · [영문 도판](#영문-도판)

## 로봇 조작

모든 GIF는 왼쪽부터 **LiNE · NeDO · VBD** 순이다. 같은 카메라와 시뮬레이션 시각에서 비교하며, 빨간 띠는 교차가 검출된 구간이다.

### 양팔 사각 천 접기

![양팔 사각 천 접기에서 LiNE, NeDO, VBD의 움직임과 누적 위험 구간 비교](docs/assets/line-v019b-fold-comparison.gif)

### 티셔츠 목둘레 당기기

![티셔츠 목둘레 당기기에서 LiNE, NeDO, VBD의 움직임과 누적 위험 구간 비교](docs/benchmarks/v0.19b-500/three-way/robot-tshirt-neck-lift.gif)

### 한 점 매달기

![한 점 매달기에서 LiNE, NeDO, VBD의 움직임과 누적 위험 구간 비교](docs/benchmarks/v0.19b-500/three-way/robot-dangle.gif)

### 스커트 들기·정지

![스커트 들기·정지에서 LiNE, NeDO, VBD의 움직임과 누적 위험 구간 비교](docs/benchmarks/v0.19b-500/three-way/robot-skirt.gif)

## 천과 깃발

### 대각선 접기·밀기

![대각선 접기·밀기에서 LiNE, NeDO, VBD의 움직임과 누적 위험 구간 비교](docs/benchmarks/v0.19b-500/three-way/diagonal_slide.gif)

### 두 점 시차 비틀기

![두 점 시차 비틀기에서 LiNE, NeDO, VBD의 움직임과 누적 위험 구간 비교](docs/benchmarks/v0.19b-500/three-way/delayed_twist.gif)

### 펼쳤다 다시 접기

![펼쳤다 다시 접기에서 LiNE, NeDO, VBD의 움직임과 누적 위험 구간 비교](docs/benchmarks/v0.19b-500/three-way/reopen_refold.gif)

### 깃발 교차축 접기

![깃발 교차축 접기에서 LiNE, NeDO, VBD의 움직임과 누적 위험 구간 비교](docs/benchmarks/v0.19b-500/three-way/diffcloth-flag-cross.gif)

### 깃발 비대칭 접기

![깃발 비대칭 접기에서 LiNE, NeDO, VBD의 움직임과 누적 위험 구간 비교](docs/benchmarks/v0.19b-500/three-way/diffcloth-flag-offset.gif)

## 정량 비교

[장면별 실험 표와 측정 조건](docs/line-v0.19b-results.md) · [수치 CSV](docs/benchmarks/v0.19b-500/suite-comparison.csv) · [시각 초록 해설](docs/line-visual-abstract.md)

![9개 장면에서 측정한 세 솔버의 스텝 p95, 교차 발생 시점과 양팔 접기 최종 형상](docs/assets/line-v019b-abstract-ko.png)

### 스텝 지연시간

세로선은 솔버별 3회 측정 범위이며 점은 p95 중앙값이다.

![9개 장면의 NeDO, VBD, LiNE 스텝 지연시간 p95 비교](docs/benchmarks/v0.19b-500/suite-p95.png)

### 위험 구간 비율

속도 측정과 별개로 한 번씩 재생해 검사했다. 자기·로봇·작업대 교차가 같은 구간에 겹치면 한 번만 센다.

![확정 프레임 사이에서 교차가 검출된 구간의 비율. 낮을수록 양호](docs/benchmarks/v0.19b-500/suite-unsafe.png)

## 학습과 추론 과정

![LiNE의 무증류 학습, 물리 스텝당 5회 반복 추론, 독립 충돌 검사](docs/assets/line-v019b-workflow.svg)

[학습 환경과 모델 구조](docs/line-training.md) · [체크포인트 선택과 검증](docs/line-v0.19b.md)

## 영문 도판

| [Visual abstract · PDF](docs/assets/line-v019b-teaser.pdf) | [Nine-scene comparison · PDF](docs/assets/line-v019b-abstract.pdf) |
|:---:|:---:|
| [![LiNE visual abstract](docs/assets/line-v019b-teaser.png)](docs/assets/line-v019b-teaser.png) | [![NeDO, VBD and LiNE across nine scenes](docs/assets/line-v019b-abstract.png)](docs/assets/line-v019b-abstract.png) |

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
