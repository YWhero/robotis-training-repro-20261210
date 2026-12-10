# 홀더 위치 반영을 위한 GR00T 비교 학습

사용자 관찰: 726–729와 730/732/733 모델 모두 홀더를 이동해도 접근 목표를
바꾸지 않는다. 실제 v2.1 데이터에는 다양한 관절 목표가 있지만 반복된 초기
자세와 배치별 군집이 있다. 시각 조건을 강화하는 학습 비교를 위한 전용 코드다.
개선 효과는 아직 측정하지 않았다. 전체 CUDA 학습은 GPU 사용 조건 확인 후 진행한다.

## 데이터와 비교 조건

두 목표는 각각 유지한다: `726_729`는 삽입형, `730_732_733`은 낙하형이다.
한 수집 Task 전체를 held-out으로 두어 배치/수집 조건 전이를 평가한다.
실측 위치 거리별 일반화를 증명하는 split은 아니다.

| 데이터 | 학습 | 검증 | 통째로 뺀 Task |
| --- | --- | --- | --- |
| 726_729 | 287개 / 61,486프레임 | 97개 / 19,863프레임 | 728 |
| 730_732_733 | 221개 / 42,162프레임 | 102개 / 17,672프레임 | 732 |

입력은 `hero/groot_workspace/datasets/holder_adaptation/`에 있다. 같은 데이터
쌍을 모든 프로필이 공유하며 영상은 hardlink, Parquet는 인덱스 재매핑한 사본이다.
정규화는 학습 데이터에서만 계산했다. 검증 메타데이터의 stats도 그 값을 사용한다.
selector.json/receipt.json에 source와 episode 대응이 있다. 원본이나 연결된
영상 payload는 수정하지 않는다. whole episode만 선택해 제외 구간 경계를
가로지르는 action horizon은 만들지 않는다.

## 네 프로필

| profile | state dropout | 영상 | 비전 학습 | 목적 |
| --- | ---: | ---: | --- | --- |
| baseline | 0.1 | 256 | 고정 | 같은 split/budget의 대조군 |
| state_dropout | 0.3 | 256 | 고정 | 상태 단서 의존 완화 후보 |
| vision_tail | 0.3 | 256 | 마지막4개+main merger | 공간 특징 적응; 우선 후보 |
| vision_tail_384 | 0.3 | 384 | 마지막4개+main merger | 얇은 축과 정렬 해상도 비교 |

`vision_tail` 대 `state_dropout`, `vision_tail_384` 대 `vision_tail` 순으로
비교하면 바뀌는 요인을 구분할 수 있다. 마지막4개는 실제24층 중20–23이며
main merger를 합쳐 약75.6M parameter다. LLM/이전 비전 블록은 고정한다.
행동 head/projector/VL norm은 기존 방식으로 학습한다.

공통 pilot: foundation GR00T N1.7에서 시작, action LR1e-4, vision LR1e-5,
cosine/warmup5%/WD1e-5, seed42, microbatch1×accumulation32=**유효batch32**,
2,000 optimizer step, workers1. 원본의20k×batch96과 동일 학습량은 아니다.
2,000 step은 후보 선별용이며 수렴/성공률 보장은 없다. 같은 실험 간에는
데이터·seed·batch·학습량을 맞춘다.

세 카메라(left head/left wrist/right wrist), 양팔 state16D, 오른팔 절대 action8D,
유효 horizon24와 모델 capacity40×132를 유지한다. 예측24와 실제 실행 개수는
별개다. 기존 ColorJitter(B0.3/C0.4/S0.5/H0.08)를 유지한다. 해상도는 이 코드가
실제 transform을 재구성하고 저장해 적용한다.

## 준비와 실행

아래 명령은 `intern_team`에서 실행한다. 기본/`--dry-run`은 GPU를 초기화하거나
모델 가중치를 읽지 않는다.

```bash
source hero/site.sh

# 이미 준비된 입력은 같은 selector일 때 재사용한다.
"$PYTHON_BIN" hero/holder_adaptation/prepare_data.py
"$PYTHON_BIN" hero/holder_adaptation/validate_data.py

# 네 프로필 중 하나의 전체 실행 설정을 확인한다.
bash hero/groot_workspace/train_holder_adaptation.sh \
  --dataset 730_732_733 --profile vision_tail --dry-run
```

GPU가 배정되고 사용 조건이 정해지면 **먼저2-step 검증**을 한다.

```bash
CUDA_VISIBLE_DEVICES='<할당된 GPU/MIG UUID>' \
bash hero/groot_workspace/train_holder_adaptation.sh \
  --dataset 730_732_733 --profile vision_tail --smoke --run
```

smoke는 batch1, accumulation1, optimizer2step이며 가중치를 저장하지 않는다.
`first_step_gradient_audit.json`, `cuda_memory.json`과 native 로그로 실제
gradient/메모리를 확인한다. 384 프로필도 별도로 smoke를 해야 한다.

그다음 pilot:

```bash
CUDA_VISIBLE_DEVICES='<할당된 GPU/MIG UUID>' \
bash hero/groot_workspace/train_holder_adaptation.sh \
  --dataset 730_732_733 --profile vision_tail --run
```

`--dataset 726_729`로 삽입형을 선택한다. `--profile baseline`,
`state_dropout`, `vision_tail_384`로 비교한다. `--max-steps`, `--micro-batch`,
`--effective-batch`, `--action-lr`, `--vision-lr`, `--seed`, `--workers`,
`--output`을 명시할 수 있다. 두 dataset을 자동 병합하거나 네 프로필을
동시에 실행하는 명령은 제공하지 않는다.

학습 기록은 자동 KST timestamp의
`hero/groot_workspace/checkpoints/holder_adaptation/`에 저장한다. 현재 pilot은
최종 model+processor 하나만 저장해 **optimizer/scheduler/RNG 재개 상태는 없다**.
Foundation에서 시작하는 비교가 기본이다. `--base-model`로 학습 가중치를
쓰면 새 optimizer를 사용하는 warm start이며, 정규화 변경의 영향을 별도로
검토해야 한다. 이번에 과거 두 모델 가중치는 다운로드하지 않았다.

전체 FP32 가중치 크기 상한은 약12.87GiB이고 기본 저장 guard는 그 값+8GiB
여유를 요구한다. 네 모델을 한꺼번에 보존할 공간을 가정하지 않는다.
기존 출력에 덮어쓰기/자동 재개는 하지 않으므로 항상 새 output을 사용한다.

## 비구동 검증

학습 후 출력 경로를 넣는다. 먼저 계획을 확인한다.

```bash
"$PYTHON_BIN" hero/holder_adaptation/evaluate.py \
  --model '<학습 출력 경로>' --dataset 730_732_733 --dry-run

CUDA_VISIBLE_DEVICES='<할당된 GPU/MIG UUID>' \
"$PYTHON_BIN" hero/holder_adaptation/evaluate.py \
  --model '<학습 출력 경로>' --dataset 730_732_733 \
  --traj-ids 0 34 68 --seeds 42 43 44 --execution-steps 4 --run
```

검증 episode ID는 파생 검증셋 안의 인덱스다. 원본 대응은 receipt에서 찾는다.
평가는 native policy로 기록된 관측을 replay하며 로봇을 연결하지 않는다.
각 seed/episode의 arm MAE7개, gripper MAE, 낮은 gripper 명령 시점 차이와
예측/정답 배열·그림을 저장한다. gripper threshold0.5/0.1은 명령 proxy다.
접촉·release·안착 성공률을 의미하지 않는다. native 전체8D MSE는 서로 다른
단위를 섞으므로 단독 선정 기준으로 쓰지 않는다. `--execution-steps 4`도
실제 로봇 실행 window를 변경하는 옵션이 아니다.

정말 필요한 최종 평가는 실제 holder-only 이동 관측에서 목표점이 따라가는지,
위치별 정렬/조기 release/안착 성공과 기존 위치 성능이 유지되는지다.
새로운 홀더 위치와 회복 시연은 이런 관측 기반 행동을 학습시키는 주요 데이터다.

## 코드 검증과 현재 한계

```bash
"$PYTHON_BIN" hero/holder_adaptation/test_extensions.py
```

CPU 테스트7개 통과: 실제 작은 Qwen3-VL와 native flow-matching head에서 frozen LLM을
통과하는 선택 비전 gradient와 optimizer update, frozen parameter 유지, 별도 learning rate,
실제256/384 transform과64/144 영상 token, processor 저장/재로드,
batch/horizon 설정과 offline 지표. 네 데이터 view의 native loader와 총24개
카메라 프레임 디코딩 검증도 통과했다. Full-size CUDA step/성능은 미검증이다.

`extensions.py`는 이 전용 프로세스의 pipeline/trainer를 등록한다. 과거 실행
프로필은 그대로 사용할 수 있다. offline tokenizer의 외부 metadata 조회는
이미 복원된 로컬 Cosmos assets로 해결하면서 저장된 model ID는 canonical로
유지한다. 전체 체크포인트는 표준 GR00T 가중치/processor 형식이고 배포 때는
동일한 source/토크나이저/해상도/카메라 계약을 확인해야 한다.

설계 판단·추가 데이터·grounding 확장안:
[상세 한국어 기록](../docs/KR/2026-10-06_14-17-26_holder_adaptation_experiments.md).
