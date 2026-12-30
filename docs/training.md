# SH5 학습 실행

모든 명령은 저장소 루트에서 실행한다. [입력 형식](dataset.md)에 맞춘 시연, 목표 마스크, 모델 가중치는 별도로 준비한다. 두 단계의 학습 모듈은 [run.sh](../run.sh)가 선택한다.

## 실행 환경

학습 환경은 Linux, Python 3.12, CUDA 12.8, BF16을 지원하는 GPU 1대를 기준으로 한다. 영상 디코딩에는 FFmpeg 공유 라이브러리가 필요하다. 단계별로 가상환경을 나누고 같은 PyTorch 조합을 설치한다.

```bash
for stage in vision action; do
  python3.12 -m venv ".venv/$stage"
  py=".venv/$stage/bin/python"
  "$py" -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
  "$py" -m pip install -r "environments/${stage}_requirements.txt"
  "$py" -m pip check
done
```

[비전 환경](../environments/vision_requirements.txt)과 [행동 환경](../environments/action_requirements.txt)은 학습 당시의 주요 패키지 버전을 기준으로 정리했다. FlashAttention 2.8.3을 사용하려면 해당 GPU와 PyTorch 빌드에 맞춰 설치한다. 설치하지 않은 경우 백본은 PyTorch의 SDPA를 사용한다.

실행 스크립트는 오프라인 모드로 동작한다. 모델 접근 권한이 있는 환경에서 다음 명령으로 두 모델을 Hugging Face 캐시에 미리 준비한다. 이미 캐시가 있다면 같은 모델의 로컬 스냅샷 경로를 사용한다.

```bash
source .venv/vision/bin/activate
export GROOT_BASE="$(hf download nvidia/GR00T-N1.7-3B)"
export GROOT_COSMOS="$(hf download nvidia/Cosmos-Reason2-2B)"
```

## 1. Vision Tuning

`VISION_DATA`는 마스크가 있는 학습 분할의 절대 경로다. 여러 경로를 사용할 때는 콜론으로 구분한다. 출력 위치와 실행 이름은 기존 결과와 겹치지 않게 정한다.

```bash
source .venv/vision/bin/activate
export VISION_DATA=/data/vision/train
export VISION_OUTPUT=/data/runs/vision
export VISION_NAME=sh5_vision
bash run.sh vision-check
bash run.sh vision
export SH5_VLM="$VISION_OUTPUT/$VISION_NAME-vlm.safetensors"
```

[비전 실행 설정](../vision_tuning/train.sh)은 배치 8, 기울기 누적 8회, 학습률 1e-5로 1,000회 업데이트한다. 마지막 체크포인트에서 시각·언어 가중치를 모두 추출한다. 다음 단계의 `SH5_VLM`에는 이 파일을 지정한다.

## 2. Action Expert

같은 셸에서 행동 학습 환경으로 전환한다. `SH5_DATA` 아래에 `train/`과 `validation/`을 둔다. 다른 셸에서 시작한다면 `GROOT_BASE`, `GROOT_COSMOS`, `SH5_VLM`을 다시 지정한다.

```bash
source .venv/action/bin/activate
export SH5_DATA=/data/action
bash run.sh check
SH5_RUN=/data/runs/sh5_probe bash run.sh probe
SH5_RUN=/data/runs/sh5_train bash run.sh train
```

| 명령 | 수행 내용 |
|---|---|
| `check` | 두 분할의 시연, 세 카메라, 촉각, TTG와 모델 설정, VLM 파일의 키를 검사한다. |
| `probe` | 배치 1로 워밍업 없이 실제 한 스텝을 수행한다. 가중치를 로드하고 기울기, VLM 동결, 행동 가중치 갱신, 저장을 검사한다. |
| `train` | 새 디렉터리에서 35,000스텝 학습한다. 5,000스텝마다 검증·저장하고 완료된 체크포인트 중 최신과 검증 손실이 가장 낮은 것을 유지한다. |

[행동 학습 설정](../action_training/scripts/sh5_config.py)은 AdamW, 학습률 2e-5, BF16, 배치 128을 사용한다. 메모리에 맞춰 배치를 줄이려면 `SH5_BATCH=32`처럼 2의 거듭제곱을 지정한다. 학습기는 체크포인트를 저장하기 전에 여유 공간이 28 GiB 이상인지 검사한다.

## 결과 확인

- `vlm_load.json`과 `gradient_verification.json`에서 전체 VLM 로딩과 각 학습 모듈의 기울기를 확인한다.
- `freeze_verified.json`에서 동결된 VLM이 유지되고 행동 가중치가 갱신됐는지 확인한다.
- `completion.json`, `best.json`, `latest_checkpoint.json`에서 완료 스텝과 저장 위치를 확인한다.

검증 손실은 에피소드의 처음·중간·마지막 프레임을 대상으로 계산한다. 실제 파지 성공률과 조기 전환율은 로봇에서 별도로 평가한다. 추론에는 [SH5 정책](../action_training/gr00t/policy/gr00t_policy.py)을 사용하며, 촉각을 활성화하고 세 카메라와 양손 상태를 입력한다.

[모델 구조](model_architecture.md) · [입력 형식](dataset.md)
