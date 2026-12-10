# 905·943 GR00T 액션 attention 전달 실험

이 디렉터리의 `run.sh`가 전용 진입점이다. 기존 B·C 런과 별도로 TTG 트레이너와 NVIDIA 기본 모델을 로드하고 VisionKL 체크포인트 1000을 적용한다. 액션·촉각·TTG는 처음부터 미세 튜닝한다. VLM 파라미터는 고정한다. 데이터는 기존 905·943 학습 156개, 검증 18개 에피소드다. 런마다 작은 메타데이터만 복사하고 RGB와 시연은 기존 파일을 참조한다.

| 모드 | 액션 학습 및 추론 |
| --- | --- |
| `floor` (기본) | 보정 전 KL로 학습한다. 학습·추론 모두 뒤쪽 두 이미지 블록에서 중요 영역의 비중 하한을 적용한다. |
| `kl` | 같은 KL로 학습한다. 추론에서 액션이 계산한 비중을 사용한다. |
| `baseline` | 기존 액션과 TTG 손실로 학습하고 기본 attention 연산으로 행동을 생성한다. 동일한 진단 지표를 측정한다. |

교사 분포는 LLM 15번 레이어의 마지막 유효 프롬프트 토큰에서 이미지 키로 향하는 조건부 softmax의 head 평균이다. 각 샘플마다 누적 80%에 도달하는 최소 토큰 집합 R을 정한다. 액션 블록 26·30에서 각 유효 액션 query의 head 평균을 교사와 비교한다. KL 가중치는 첫 1,000 업데이트 동안 0.01까지 선형 증가한다. `floor`는 head마다 R에 할당한 비중이 교사보다 작을 때 두 영역의 비중을 조정한 뒤 value를 읽는다. TTG·상태 query와 패딩된 액션 query는 보정 대상에서 제외한다. 80%와 0.01은 비교 실험의 초기값이다.

## 실행

```bash
cd /NHNHOME/WORKSPACE/26motir001_D/intern_team/hand_intern/sw_tuning/yw_tuning/attention_transfer
bash run.sh --dry-run
bash run.sh --smoke                           # 실제 업데이트 1회와 두 작업 추론, 로컬 기록
tmux new-session -d -s yw-attn-floor 'bash run.sh --mode floor --name trial02-b32 --batch 32'
tmux attach -t yw-attn-floor
```

본학습은 200,000 optimizer step, LR 2e-5, 유효 배치 128이다. 기본 마이크로배치 8 × 누적 16을 사용한다. `--batch 128`로 기존 TTG와 동일한 128 × 1을 선택할 수 있다. 비교 런은 `--mode kl` 또는 `--mode baseline`을 지정한다. 한 GPU에서 비교할 때는 순서대로 실행한다. 런 이름은 각 모드 안에서 고유해야 한다.

`../runs/attention_transfer/yw-floor-trial01/progress.json`과 tmux의 `[progress]` 로그에서 ETA를 확인한다. W&B 프로젝트는 `sh5-yw-attention-transfer`이고 실제 링크는 런의 `wandb.json`에 기록된다. 기본 entity는 기존 TTG의 `donggunkim-kyung-hee-university`이며 실행 전 `YW_WANDB_ENTITY`로 지정할 수 있다.

`yw/kl`, `yw/raw_R`, `yw/used_R`, `yw/teacher_R`은 선택된 두 블록의 값이다. 검증에서는 SAM 패드·작업 손·배경 비중을 교사, 액션 보정 전·후로 나누어 기록한다. 패드와 손이 겹친 픽셀은 양쪽 개별 지표에 포함한다. SAM 마스크는 진단용이고 추론 입력은 기존 RGB·지시문·관절·촉각이다. 검증 18개 에피소드는 액션 학습에서는 홀드아웃이고 앞선 VLM 튜닝에는 포함됐다.

## 체크포인트와 재개

본학습 시 공개 모델 저장소 `RobotisSW/Task905-943-GR00T-YW-Attention`에 연결한다. 각 런은 자신의 이름 아래에 20,000스텝 단위 전체 체크포인트와 현재 best를 보존한다. 10스텝에서 처음 평가한 뒤 매 2,000스텝과 마지막에 평가한다. Best는 18개 에피소드에서 처음·중간·마지막 54개 샘플을 사용한 기존 액션 flow MSE + 0.1 × TTG SmoothL1의 평균으로 선정한다. `<런 이름>/best.json`이 해당 체크포인트와 검증된 revision을 가리킨다. 정기 저장과 best가 겹치면 같은 파일을 사용한다.

업로드한 파일의 목록·크기·해시를 확인한 후 로컬 체크포인트를 삭제한다. 업로드가 중단돼 해당 런에 완성된 로컬 체크포인트가 하나 남으면 같은 설정에 `--recover-archive`를 추가해 업로드와 검증을 마무리한다. 재개는 해당 런의 `latest_checkpoint.json`에 기록된 revision에서 체크포인트 파일을 별도 폴더에 복원하고 아래처럼 실행한다. 복원 폴더에는 체크포인트의 파일들만 있어야 한다.

```bash
bash run.sh --mode floor --name trial01 --recover-archive
bash run.sh --mode floor --name trial01 --resume-from /path/to/checkpoint-20000
```

추론은 같은 TTG Python 환경에서 이 실험의 로더를 사용한다. `transfer.py`는 체크포인트에도 함께 저장된다. 로더는 저장된 모드와 비중을 복원해 `get_action`의 각 denoising 단계에 적용한다.

```python
import torch
from transfer import load_for_inference
model = load_for_inference(checkpoint_directory).to("cuda")
# inputs는 체크포인트 processor로 준비한 기존 GR00T 입력이다.
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    actions = model.get_action(inputs=inputs)["action_pred"]
```

