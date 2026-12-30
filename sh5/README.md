# 6개 Task, 카메라 3대의 Vision Tuning + TTG + Latent MI

이 문서는 통합 학습을 실행하기 위한 구성이다. 6개 작업 전체에 대한 학습 완료나 실기 성능을 주장하지 않는다.

[모델 구조와 설계 배경](model_architecture.md)에서 Vision Tuning으로 학습한 정보가 행동에 전달되는 경로, TTG 토큰과 Latent MI의 역할, 학습과 추론의 차이를 설명한다.

```mermaid
flowchart TD
    H["Head RGB · 지시문 · 프레임 마스크"] --> K["Vision tower · 15번 층 attention KL"]
    K --> V["전체 VLM 추출 후 동결"]
    C["Head + L/R wrist RGB · 지시문"] --> V
    V --> E["Action Expert · 40-step chunk"]
    V --> Z["유효 토큰 평균 → 32차원 z"]
    Z -->|각 action token에 주입| E
    S["팔·손 상태 54차원 + 양손 촉각"] --> E
    E --> A["Flow matching"]
    E --> T["TTG query · 남은 프레임"]
    E --> M["한 단계로 예측한 최종 동작 → z 복원"]
    Z -->|stop gradient| M
```

## 왜 두 단계인가

같은 포장의 물품이 밀집하면 특징만으로 목표와 이웃을 구분하기 어렵다. 먼저 작업 영역의 마스크가 차지하는 비율을 이미지 토큰별로 정규화하고 언어 쿼리의 attention과 비교한다. [KL 계산](../hand_intern/sw_tuning/Isaac-GR00T/gr00t/model/modules/attn_supervision.py)과 [비전 실행 설정](../hand_intern/sw_tuning/tools/pipeline.py)은 별도 소스에 있다. 시각 학습은 헤드 RGB와 그 시점의 마스크로 진행한다. 세 카메라는 행동 학습 및 추론 입력이다.

두 번째 단계에서는 [전체 VLM](../hand_intern/sw_tuning/tools/extract_vlm.py)을 불러와 고정하고 Action Expert를 학습한다. 행동 청크마다 VLM의 유효 토큰을 평균하고 고정 투영과 정규화를 거친 뒤 표준편차 0.25의 노이즈를 더해 32차원 조건 z를 만든다. 한 청크의 모든 denoising step에서 같은 z를 쓴다.

| 항목 | 실제 연산 |
|---|---|
| Vision KL | 1,000 업데이트, 15번 층, KL(mask 분포 ∥ attention 분포), 가중치 1 |
| Flow matching | 유효한 행동 차원과 시점에 대해 예측 속도와 목표 속도의 제곱 오차를 계산 |
| TTG | 별도 토큰에서 `(N−1−i)/1000`을 Smooth L1로 회귀한다. β는 0.1 |
| Latent MI | `x̂ = xₜ + (1−t)v̂`에 행동 마스크를 적용하고 복원기가 z를 예측한다. 손실은 `0.5 × MSE(ẑ, stopgrad(z))` |
| 공동 손실 | `L_FM + 0.1 × L_TTG + 0.1 × L_MI`. KL은 앞 단계에서만 사용 |
| 학습 계획 | AdamW, LR 2e−5, BF16, 배치 128, 35,000 업데이트, 매 5,000스텝 평가·저장 |

MI 항은 행동에서 조건을 복원하도록 유도하는 보조 손실이다. 상호정보량을 직접 측정한 수치나 정확한 개별 물체 선택의 증거로 해석할 수 없다.

## 입력 계약

[작업별 지시문](tasks.json)은 905·943, 1059·1060, 1071·1072의 오른손·왼손 시연을 묶는다. 원래 지시문의 철자를 유지한다. 한 손씩 수행한 시연에서도 양팔과 양손을 같은 출력 순서로 기록한다. 실행 시 지시문을 바꾸어 한쪽 손의 물품을 유지한 채 다음 파지를 진행한다. 데이터 분할은 에피소드 단위로 하고 동일 원본을 서로 다른 분할에 넣지 않는다.

- 비전 입력은 학습 분할에서만 만든 `ffw_sh5_rev1` LeRobot 디렉터리다. 프레임별 헤드 마스크, 지시문, 채널 순서와 마스크 검토 기록을 확인한다. 마스크는 추론에 넣지 않는다.
- 행동 입력은 `$SH5_DATA/{train,validation}` 아래의 LeRobot v2.1이다. 각 분할에 `meta/{info.json,episodes.jsonl,tasks.jsonl,modality.json,stats.json}`, Parquet과 동기화된 영상이 필요하다. `task_index`는 지시문 인덱스다. 프로젝트 Task ID와 구분한다.
- 각 에피소드의 Parquet에 `time_to_goal`을 N−1부터 0까지 기록한다. 원본 손목 영상과 제어 기록의 주기가 다르면 먼저 타임스탬프로 동기화하고 초기 누락을 검토한다. 검사기는 30 Hz의 동기화된 사본을 받는다.
- [모달리티](../Isaac-GR00T-robotis/examples/CYCLO/ffw_sh5_rev1/ffw_sh5_rev1_config.py)는 head, left wrist, right wrist 순으로 RGB를 읽는다. 팔 7+7, 손 20+20의 각 그룹은 실제 Parquet 배치에 맞춰 매핑한다. 양손 촉각 2×5×9는 finger MLP를 통해 32차원으로 인코딩한다. 비전과 행동 데이터의 원본 채널 배치가 다를 수 있으므로 modality 파일을 일괄 덮어쓰지 않는다.

## 실행 순서

저장소 루트에서 시작한다. [비전 환경](../reproduction/sw_tuning_python_versions.txt)과 [행동 환경](../reproduction/direct_action_python_versions.txt)을 구분하고 해당 단계의 Python 환경을 활성화한다. 모델과 Cosmos 백본을 미리 로컬 캐시에 준비한다. [실행 스크립트](run.sh)는 외부 체크포인트 업로드와 W&B 전송을 끈다.

```bash
# 1. 비전 환경에서 학습용 마스크를 확인하고 전체 VLM을 추출한다.
export VISION_DATA=/data/masked/train
export VISION_NAME=order_vision_001
bash sh5/run.sh vision-check
bash sh5/run.sh vision
export SH5_VLM="$PWD/hand_intern/sw_tuning/checkpoints/vision/$VISION_NAME-vlm.safetensors"

# 2. 행동 학습 환경으로 전환한 뒤 별도 경로에 검증된 소스를 준비한다.
export SH5_TRAINER=/data/runs/order-trainer-001
export SH5_DATA=/data/six-task
export GROOT_BASE=/models/GR00T-N1.7-3B
export GROOT_COSMOS=/models/Cosmos-Reason2-2B
python3 sh5/prepare.py "$SH5_TRAINER"
bash sh5/run.sh check
SH5_RUN=/data/runs/order-probe-001 bash sh5/run.sh probe
SH5_RUN=/data/runs/order-train-001 bash sh5/run.sh train
```

여러 비전 데이터 경로는 콜론으로 구분한다. `probe`는 GPU에서 실제 한 스텝을 수행하고 체크포인트를 저장한다. 전체 실행 전 GPU 메모리와 저장 공간을 확인한다. 세 카메라에서 배치가 맞지 않으면 실행 배치를 조정하고 실험 기록에 남긴다. 학습 환경의 내부 검증은 에피소드별 처음·중간·마지막 프레임을 사용하므로 전체 시퀀스 성능과 구분한다.

## 코드 추적과 검증

[prepare.py](prepare.py)는 지정 ZIP의 [94개 파일 해시](source-lock.json)를 확인한다. 현재 저장소와 과거 실행본이 다른 12개 파일은 [archive](archive/)에서 가져온다. 새 실행 사본에서 헤드 단독 제한을 제거하고 데이터·모델 경로를 환경변수로 받는다. 원본 ZIP의 SHA-256은 `66032d3ed6127e2e6870aaa92598f99ac4c27b619de52de324542778e4185844`다.

1. [데이터 검사](check_data.py)와 [에피소드 로더](archive/gr00t/data/dataset/lerobot_episode_loader.py)에서 TTG, 카메라, 지시문, 촉각을 확인한다.
2. [행동 학습](archive/scripts/masked_sequence/action.py)의 `old.config(True)`, `--latent-mode`, `--mi-weight 0.1`이 함께 적용되는지 확인한다.
3. [모델 본체](archive/gr00t/model/gr00t_n1d7/gr00t_n1d7.py)의 `sample_mode`, `_join_expert_tokens`, `mode_recovery`, `ttg_decoder`를 따라간다.
4. `vlm_load.json`, `gradient_verification.json`, `freeze_verified.json`, `best.json`, `completion.json`으로 가중치 로드, 기울기, VLM 불변, 체크포인트와 학습 종료를 확인한다.
5. [정책](archive/gr00t/policy/gr00t_policy.py)에서 `use_tactile=True`로 로드하고 세 카메라와 양손 촉각을 제공한다. `time_to_goal`은 프레임 단위다. 동일한 데이터 분할에서 TTG만 사용한 경우, latent 조건을 추가한 경우, MI까지 적용한 경우의 선택 정확도·오파지·조기 전환을 비교한다.
