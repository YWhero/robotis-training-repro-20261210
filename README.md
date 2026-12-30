# AI Worker SH5 · GR00T N1.7 학습

같은 포장의 물품이 밀집한 상자에서 로봇이 지시받은 물품을 집으려면 영상에서 구분한 위치가 실제 손의 궤적에도 반영돼야 한다. 이 저장소는 오른손·왼손 파지 시연을 하나의 정책으로 학습하는 방법을 다룬다.

| 단계 | 입력 | 학습 방법 | 결과 |
|---|---|---|---|
| 1. [Vision Tuning](vision_tuning/train.sh) | 헤드 RGB, 지시문, 목표 마스크 | 지시문과 목표 영역 사이의 Attention을 KL 손실로 학습 | 전체 VLM 가중치 |
| 2. [Action Expert](action_training/scripts/sh5_config.py) | 헤드와 양 손목 RGB, 지시문, 관절 상태, 양손 촉각 | VLM을 동결하고 Flow Matching, TTG, Latent MI로 공동 학습 | 40개 시점의 양팔·양손 명령과 남은 프레임 수를 예측하는 정책 |

## 읽는 순서

1. [모델 구조](docs/model_architecture.md)에서 시각 정보가 행동 토큰으로 전달되는 경로와 세 손실의 역할을 살펴본다.
2. [데이터 구성](docs/dataset.md)에서 지시문, 카메라, 관절 순서, 마스크와 TTG 레이블을 확인한다.
3. [학습 실행](docs/training.md)에 따라 입력 검사, 비전 학습, 한 스텝 검증, 행동 학습을 진행한다.

## 구현을 찾는 곳

| 주요 연산 | 소스 |
|---|---|
| 목표 마스크와 Attention 분포 비교 | [Attention supervision](vision_tuning/gr00t/model/modules/attn_supervision.py) |
| 1단계 가중치 전달 | [VLM 추출](vision_tuning/tools/extract_vlm.py) · [가중치 로드](action_training/gr00t/model/modules/vision_overlay.py) |
| 카메라와 손가락 압력 입력 | [SH5 모달리티](action_training/configs/sh5_action.py) · [촉각 인코더](action_training/gr00t/model/modules/tactile_encoders.py) |
| Latent Conditioning, TTG, MI 손실 | [Action Expert](action_training/gr00t/model/gr00t_n1d7/gr00t_n1d7.py) |
| 동결 확인, 기울기 검사, 체크포인트 저장 | [학습기](action_training/scripts/train.py) |
| 행동과 TTG 반환 | [SH5 정책](action_training/gr00t/policy/gr00t_policy.py) |

두 단계의 데이터 처리와 모델 구현이 달라 각 폴더에 해당 단계의 GR00T 소스를 둔다. [run.sh](run.sh)가 실행할 단계에 맞춰 모듈 경로를 선택한다. 원본 시연과 모델 가중치는 별도로 준비한다. 이 브랜치의 35,000스텝은 학습 설정이며 실기 평가 결과는 포함하지 않는다.

## 라이선스와 출처

GR00T N1.7 기반 코드는 단계별로 원본 라이선스와 저작권 고지를 포함한다.

- Vision Tuning · [LICENSE](vision_tuning/LICENSE) · [ATTRIBUTIONS](vision_tuning/ATTRIBUTIONS.md)
- Action Expert · [LICENSE](action_training/LICENSE) · [ATTRIBUTIONS](action_training/ATTRIBUTIONS.md)
