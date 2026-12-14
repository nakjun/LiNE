# LiNE v0.19B · 최종 학습 설정

**LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation**

[선택과 평가](line-v0.19b.md) · [9개 장면 3자 비교](benchmarks/v0.19b-500/suite-comparison.json) · [실행 설정 JSON](benchmarks/v0.19b-500/config.json) · [체크포인트 기록](benchmarks/v0.19b-500/selection.json) · [이전 v0.14C 설정](line-v0.14c-training.md)

## 환경과 라이브러리

| 구성 | 확인한 환경 |
| --- | --- |
| 하드웨어 | NVIDIA RTX 3070 Laptop GPU 8 GiB, Intel Core i7-11800H, 시스템 RAM 15.7 GiB |
| 학습·추론 | Windows WSL2 Ubuntu 24.04.5, Python 3.14.8, PyTorch 2.14.1+cu126, Triton 3.8.0 |
| 물리·과학 계산 | Warp 1.18.0+cu12, NumPy 2.5.3, SciPy 1.18.1 |
| IPC·자산 | IPC Toolkit 1.6.1, Trimesh 5.1.1, fast-simplification 0.2.0 |
| 로봇 재생·렌더링 | Windows Python 3.13.12, MuJoCo 3.3.7, PyVista 0.47.1, VTK 9.6.0, FFmpeg 7.0.1 |

## 데이터와 분할

- [통합 데이터 정책](training-data-policy.md)에 따라 업데이트마다 공개 2창과 자체 2창을 누적했다. 정기 검증과 9개 보류 시험 궤적은 학습에서 제외했다.
- **공개** — HOOD 7종과 ContourCraft 8종, VTO 인체 동작 55개와 SMPL 접촉. 선택 시점에 총 1,000창을 학습했다.
- **자체** — 로봇 조작 원천 9개, 절차적 접촉 18개, 작업대 15개. 총 1,000창 중 형상 500창에는 접촉과 수렴 검사를 통과한 Newton VBD 구간을 사용했다. 나머지는 작업대 125, 외력 125, 일반 105, 자기접촉 88, 로봇 57창이다.
- 학습 매니페스트 SHA-256은 `6d0d5a3d7b7b5060f6055690ad8e0b37c3743ddbb9430546db913df5a80cd5e5`이다. 데이터·가중치는 저장소에 포함하지 않는다.

## 아키텍처와 학습 설정

| 항목 | LiNE v0.19B |
|---|---|
| 입력 | 현재 에너지 gradient, 직전 gradient, 직전 정점 변위의 XYZ 9채널. 고정 정점 마스킹 |
| 네트워크 | `9 → 48 → 48` SiLU 인코더, 엣지 이웃 평균·LayerNorm·잔차 연결을 쓰는 그래프 블록 1개, `48 → 192 → 48` GELU MLP |
| 출력 | 정점별 XYZ 변위 방향과 전체 노드 평균을 입력받는 XYZ 로그 스텝 크기 |
| 추론 | 29,142개 가중치 공유, 300 Hz 물리 스텝당 5회, 관성 혼합 1.0, 초기 스텝 크기 0.1 mm, 최대 스케일 1.5 mm |
| 수치 설정 | FP32, 결정론적 에너지 계산, 확정된 자세에서 로봇 접촉 질의 |
| 학습 | 무증류, 1단계 8스텝 창, 선행 예측 0, 창 4개 누적, 시드 19020 |
| 옵티마이저 | AdamW, weight decay 1e-6, 창별 gradient norm 상한 1, 누적 상한 0.5 |
| 학습률 | 10,000회 계획의 코사인 감쇠 5e-8 → 5e-9 중 처음 500회만 사용 |
| 손실 | 물리 에너지, 자기·로봇 접촉, 위치·이동, 작업대, 손가락 경로, 국소 과변형과 외력 반응 |

- [공유 GNN](../scripts/nedo_compact.py)은 정점별 변위와 스텝 크기를 예측한다. 그립은 경계 조건으로 유지한다. NeDO 가중치·출력은 학습에 사용하지 않았다. LiNE 추론에는 DAT·XPBD·추가 충돌 보정이 없다.
- [학습 루프](../scripts/train_line_v017b.py) · [목적함수](../scripts/line_v019b.py) · [세부 손실 가중치](line-v0.19b.md#훈련-설계)

## 체크포인트 선택

- 결정론적 v0.14C에서 시작한 v0.19의 250번째 가중치를 이어받아 AdamW를 새로 초기화했다. 보류 평가 전에 **v0.19B 추가 500회**를 고정했다. 555회 복구 저장본은 평가에 쓰지 않았다. 2·3단계는 진행하지 않았다.
- `step-000500.pt`와 `selected.pt`의 SHA-256은 `1377d812ff30adb62f0d15eaced79b406160870a5bd05b8459b028c3410912e2`이다. [3자 비교 원자료](benchmarks/v0.19b-500/suite-comparison.json)에 NeDO·LiNE 모델 및 공통 메시·제어 입력·로봇 충돌체 해시가 있다. VBD 비교에는 학습 목표를 생성할 때와 다른 [공유 접촉 설정](line-visual-abstract.md)을 썼다.
