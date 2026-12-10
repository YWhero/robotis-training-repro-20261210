# GR00T N1.7 학습 · 시각화

최상위 `.sh`는 아래 일곱 개입니다. 이 서버에서는 레포 내부의 Conda 환경 `.conda/envs/tuning`을 사용합니다. 실행기와 `source scripts/activate-conda.sh`가 해당 환경을 활성화합니다.

| 실행기 | 용도 | 기본값 |
|---|---|---|
| `action-train.sh` | 튜닝된 VLM 동결 + SH5 촉각 액션 학습 | 100000스텝, 배치64 |
| `groot-train.sh` | 원본 baseline: 비전·LLM 동결, 액션헤드 학습 | 100000스텝, 배치64 |
| `vision-kl.sh` | 비전타워 전체만 학습, LLM index15 attention KL | 1000스텝, 배치8 × 누적8 |
| `vision-hybrid.sh` | 비전타워 전체만 학습, feature hybrid + anchor + 상단 배경 attention 억제 | 1000스텝, 배치8 × 누적8 |
| `attention-map.sh` | 실제 LLM attention 히트맵 MP4 | 기본 LLM index15(16번째 층) |
| `cosine-map.sh` | 이미지·instruction feature cosine 히트맵 MP4 | 최종 VLM feature |
| `start_labeling.sh` | 통합 세그멘테이션 라벨링툴 실행 | 헤드·양쪽 손목캠, 포트8770 |

두 비전 실행기는 LLM·액션 모듈을 동결합니다. Hybrid는 마지막 두 블록만 학습하는 과거 실험과 다릅니다. 새 학습은 모두 **letterbox=false**입니다. 시각화는 지정한 체크포인트에 저장된 전처리를 유지합니다.

## Task 905·943: 비전 KL → 촉각 액션 학습

현재 `vision-kl.sh`와 최상위 `action-train.sh`는 두 Task를 함께 학습하도록 연결되어 있습니다. `data/task905_943/`의 작은 입력 뷰가 원본 시연·영상을 참조하고, 최신 완료 SAM 작업의 패드+작업 손 합집합 마스크를 하드링크합니다. 원본 데이터·포인트·마스크는 수정하지 않습니다. 두 Task 각각 87개, 총 174개 에피소드/77,860프레임이며 별도 검증 분할은 없습니다. 기존 task 지시문을 유지합니다. 작업 ID와 출처는 `data/task905_943/input_receipt.json`에 기록됩니다. SAM 생성 완료는 정식 시각 검토 승인을 뜻하지 않으며 기존 `ALLOW_LEGACY_MASKS=1`을 유지합니다.

```bash
./vision-kl.sh --check
./vision-kl.sh --background
# 비전 학습 완료 및 VLM export 생성 후:
./action-train.sh --check
./action-train.sh --background
```

비전 기본값은 원본 N1.7, LLM15 KL, 1000스텝, 배치8×누적8, LR1e-5입니다. 비전 타워만 학습하고 액션·LLM은 동결합니다. 결과는 `checkpoints/vision/task905_943_vision_kl-vlm.safetensors`이며 액션 실행기의 기본 입력과 일치합니다. 비전 입력의 action offset은 `[0]`이라 에피소드 끝 프레임도 사용 가능합니다.

액션 단계는 VLM 전체를 동결하고 양팔·양손 54개 관절과 기존 `finger_mlp` 촉각 인코더를 학습합니다. 촉각은 왼손→오른손, 손당 센서5개×압력9개 순서이며 90개 값을 정규화한 뒤 32차원으로 인코딩합니다. 관절54차원과 촉각32차원은 기존 132차원 state adapter의 슬롯을 사용하므로 사전학습 adapter의 크기를 바꾸지 않습니다. 인코더 구현을 재사용하며 이전 실험의 학습된 촉각 가중치를 가져오지는 않습니다. 원본 압력에 새 baseline 보정은 하지 않습니다. 액션 기본값은 100000스텝, 배치64, LR1e-4, 기존 action horizon16 및 state dropout0.2이며 두 단계 모두 letterbox=False입니다.

촉각 모듈은 공유 `../../Isaac-GR00T/gr00t/model/modules/tactile_encoders.py`를 그대로 가져왔으며, 전처리와 모델의 촉각 결합·저장·복원도 같은 구현을 사용합니다. KL 경로에는 촉각 인코더를 생성하지 않습니다. `scripts/activate-conda.sh`는 Conda 본체가 없는 경우에도 기존 로컬 Python 환경을 사용하며 `PYTHONNOUSERSITE=1`로 사용자 전역 패키지 간섭을 차단합니다. 누락된 학습 의존성은 프로젝트 고정 버전 `wandb==0.23.0`, `flash-attn==2.8.3`(Torch2.9/CUDA12/cp312 공식 휠)만 보완했습니다. 단일 GPU에서는 DeepSpeed를 사용하지 않습니다.

기본 실험명은 서로 연결된 고정 이름이며 기존 출력 덮어쓰기를 거부합니다. 새 이름으로 실행할 때는 비전에 `--name <이름>`, 액션에 `--vlm-weights checkpoints/vision/<이름>-vlm.safetensors`를 함께 지정합니다. 실제 액션 실행은 VLM 파일이 생성된 뒤 가능합니다. 각 실행기는 한 단계만 담당하며, 두 단계를 자동으로 이어 실행하려면 아래 명령을 사용합니다.

### 자동 연속 실행과 Hugging Face 체크포인트 보존

기존 학습 설정을 유지하며, 사용자 지정 저장 주기는 비전 500스텝·액션 20000스텝입니다. 두 실행기의 기본 업로드 대상은 공개 모델 저장소 [RobotisSW/Task905-943-GR00T-VisionKL-Tactile](https://huggingface.co/RobotisSW/Task905-943-GR00T-VisionKL-Tactile)입니다. 기존 credential store의 `sw` 토큰을 메모리에서 읽어 RobotisSW 계정을 확인합니다. 토큰 값은 코드·로그·체크포인트에 저장하지 않습니다. 아래 명령은 실제 학습을 시작하므로 새 실행에 사용합니다.

```bash
cd /NHNHOME/WORKSPACE/26motir001_D/intern_team/hand_intern/sw_tuning
tmux new-session -d -s task905_943_two_stage -c "$PWD" \
  'bash ./vision-kl.sh --foreground && bash ./action-train.sh --foreground'
```

바깥 tmux가 접속 종료 후에도 실행을 유지하고, 내부의 `--foreground`와 `&&`가 순서를 보장합니다. 비전 1000스텝 학습·HF 업로드 검증·전체 VLM 추출이 모두 성공해야 액션을 시작합니다. 액션은 그 최종 VLM을 불러와 비전·LLM 전체를 고정하고 액션 모듈과 촉각 인코더를 학습합니다. 비전 실패·중단·업로드/검증/추출 실패 시 액션으로 넘어가지 않습니다. 별도 검증 분할이 없으므로 중간 결과를 자동으로 'best'로 선정하지 않습니다. 기본값인 1000스텝은 학습 완료 지점이지 검증으로 입증된 최적 지점은 아닙니다.

| 단계 | HF에 모두 보존할 optimizer step | 로컬 저장 경로 (`sw_tuning/` 기준) |
|---|---|---|
| 비전 | 500, 1000 | `checkpoints/vision_runs/task905_943_vision_kl/checkpoint-<step>/` |
| 액션 | 20000, 40000, 60000, 80000, 100000 | `checkpoints/groot/task905_943_vlm_action/checkpoint-<step>/` |

각 체크포인트는 전체 모델 가중치, 설정·전처리·통계, optimizer/scheduler/RNG 및 Trainer 상태를 함께 저장하므로 비교와 학습 재개에 사용할 수 있습니다. 마지막 모델은 각 실험 루트에도 저장되고, 비전 최종 결과는 `checkpoints/vision/task905_943_vision_kl-vlm.safetensors`와 출처 JSON으로 추가 추출됩니다. 원본 N1.7은 기존 캐시를 비교 기준으로 사용하며 별도 step-0 사본을 만들 필요가 없습니다.

HF 경로는 `<실험명>/checkpoint-<step>/`입니다. 저장 callback이 전처리 파일까지 복사한 직후 동기 업로드하므로 업로드 중에는 학습이 대기합니다. 각 파일의 크기와 LFS SHA-256 또는 Git blob 해시를 고정된 원격 commit에서 검증한 뒤, 같은 실험의 이전 로컬 체크포인트만 삭제합니다. 단계별 최신 1개는 재개·VLM 추출용으로 남깁니다. 검증 기록과 파일별 SHA-256은 실험 폴더의 `hf_archive/checkpoint-<step>.json`, 원격 체크포인트의 `archive_manifest.json`에 보존합니다. 업로드 실패·해시 불일치·원격 경로 충돌 시 학습을 중단하고 로컬 파일을 유지합니다.

HF 보관 모드에서는 Trainer의 선행 자동 삭제를 막기 위해 실제 `save_total_limit=0`을 사용하며, 보존/정리는 위 검증 절차가 담당합니다. 비전 2개·액션 5개는 HF에 계속 남습니다. 로컬에는 최신 체크포인트 2개와 기존 최종 모델 사본·VLM 추출본이 남아 FP32 기준 약 73 GiB, 다음 액션 체크포인트 저장 중에는 약 98 GiB로 추정됩니다(실제 크기는 첫 저장에서 확인). 기존 캐시·데이터·다른 실험은 정리 대상이 아닙니다. `HF_CHECKPOINT_REPO=''`를 명시하면 업로드·검증 삭제를 비활성화하고 일반 `SAVE_TOTAL_LIMIT` 보존 정책을 사용합니다.

학습 재개는 해당 단계에 `RESUME=1`을 지정하고 최초 실행과 같은 저장 옵션 및 학습 설정을 유지합니다. 업로드 실패 후 재개 시 먼저 남은 체크포인트 업로드를 재시도합니다. 이미 최종 스텝에 도달했다면 추가 학습 없이 업로드·후속 처리만 수행합니다. 예를 들어 액션만 중단되었다면 완료된 비전을 다시 실행하지 않고 다음을 사용합니다.

```bash
RESUME=1 bash ./action-train.sh --background
```

첫 체크포인트 이전 중단은 재개할 상태가 없습니다. 진행 확인은 `tmux attach -t task905_943_two_stage`, 단계별 로그는 `logs/task905_943_vision_kl.log`와 `logs/task905_943_vlm_action.log`입니다.

2026-11-15 18:29 KST에 시작한 실제 연속 학습은 `logs/task905_943_two_stage/run.py`가 관리합니다. 정확한 환경·W&B ID·소스 해시는 같은 폴더의 `launch_manifest.json`, 소스 스냅샷은 `source_snapshot.tar.gz`, 현재 단계·완료/실패 상태는 `status.json`입니다. 실행 중 같은 세션을 중복 시작하지 마세요. 비전은 [W&B vision](https://wandb.ai/donggunkim-kyung-hee-university/sw-tuning-sh5-905-943/runs/adf39ca4), 액션은 이어서 생성되는 [W&B action](https://wandb.ai/donggunkim-kyung-hee-university/sw-tuning-sh5-905-943/runs/a510d8da)에 기록됩니다. `USE_WANDB=1`, `WANDB_MODE=online`으로 활성화하며 모델 파일은 HF에만 업로드합니다. tmux 진행 표시의 `[경과시간<남은시간, 초/스텝]`에서 해당 단계 ETA를 볼 수 있습니다. 초기 로딩·업로드 시간은 학습 속도 기반 ETA와 별개입니다.

이 실행에서는 비전 1000스텝 VLM 추출본의 출처·SHA-256 확인 후, HF 검증을 다시 거쳐 로컬 비전 체크포인트와 실험 루트의 중복 모델을 정리합니다. 액션 완료 후에는 루트 중복 모델만 정리합니다. 최종 액션 `checkpoint-100000`, 비전 VLM 추출본, 전처리·통계·로그·검증 기록은 남깁니다. 삭제 후보가 원격 검증 파일과 정확히 일치하지 않으면 정리를 중단합니다. 원본 데이터·SAM 결과·기존 캐시·다른 실험은 정리하지 않습니다. 최종 정리 내역은 각 실험의 `hf_archive/completed_cleanup.json`에 기록됩니다.

입력 재생성이 필요한 경우 새 출력 경로를 지정합니다(기존 출력 덮어쓰기 금지):

```bash
source scripts/activate-conda.sh
python tools/prepare_dataset.py \
  ../data/lerobot/Task_000905_SH5_head_tactile_lerobot_v21 \
  ../data/lerobot/Task_000943_SH5_head_tactile_lerobot_v21 \
  --sam-output data/task905_943_new --mask-scope target-and-hand
```

## 파일 상단에서 설정하기

다섯 실행기의 `여기서 설정하세요` 영역을 수정한 뒤 `./파일명.sh`로 실행합니다.
시각화는 `DATASET`, `EPISODES=(71 101)`, `CHECKPOINT`(또는 `VLM_WEIGHTS`), `OUT`을 설정하세요.
가중치 경로를 모두 비우면 원본 모델을 시각화합니다. 출력 폴더는 기존 결과와 겹치지 않게 지정합니다.
학습은 `DATASET`, `EXP_NAME`, 스텝·배치·누적·학습률·GPU를 설정합니다.
학습 환경변수와 기존 명령행 옵션도 지원하며, 명령행 옵션이 파일 설정보다 우선합니다.

## 학습

```bash
cd /path/to/sw_tuning
./groot-train.sh --dataset Refilling_Dispenser_merged_932_934_lerobot_v21 --name baseline-new --check
# 검사 후 --check를 --background 또는 --foreground로 바꾸어 실행
./vision-kl.sh --dataset /path/to/verified-mask-dataset --name vision-kl-new --check
./vision-hybrid.sh --dataset /path/to/verified-mask-dataset --name vision-hybrid-new --check

# 메모리를 줄이면서 유효 배치64 유지
GLOBAL_BATCH_SIZE=8 GRADIENT_ACCUMULATION_STEPS=8 ./groot-train.sh \
  --dataset Refilling_Dispenser_merged_932_934_lerobot_v21 --name baseline-new --background
```

SH5 데이터는 왼쪽 헤드캠 + 양팔·양손(`left_arm`/`right_arm`/`left_hand`/`right_hand`, `task`) 설정을 자동 선택하며 액션 단계에서 촉각을 추가합니다. 그 외 데이터의 기존 공통 recipe는 왼쪽 헤드캠 + 양팔(`arm_left`/`arm_right`, `sub_tasks`)입니다. 실행 중인 3카메라 실험은 해당 `logs/<실험>/` 전용 실행기와 설정을 유지합니다.

Task802 원본은 `data/802_mcap_lerobot_v21`입니다. 원본의 `left_arm`/`right_arm`, `task`, `object_1` 마스크는 검증된 전용 adapter/config가 필요하므로 공통 런처는 원본 경로의 직접 실행을 계속 차단합니다. `arr_0`는 물체+손 합집합이며 target-only 마스크로 사용하면 안 됩니다. 기존 802 실험 재현은 해당 로그 폴더의 전용 실행기를 사용합니다.

`MAX_STEPS`, `GLOBAL_BATCH_SIZE`, `GRADIENT_ACCUMULATION_STEPS`, `LEARNING_RATE`, `SAVE_STEPS`, `OUTPUT_DIR`, `GPU` 등 기존 환경변수를 지원합니다. 비전 기본 LR은 1e-5, 액션은 1e-4입니다. `--check`는 입력 검증만 수행합니다. 공통 런처는 다른 학습이 실행 중이면 신규 학습을 차단합니다.

## MP4 생성

```bash
./attention-map.sh \
  --checkpoint checkpoints/vision_runs/<실험>/checkpoint-1000 \
  --dataset /path/to/verified-dataset --episodes 71 101 \
  --out results/language_attention/<실험>_attention

./cosine-map.sh \
  --checkpoint checkpoints/vision_runs/<실험>/checkpoint-1000 \
  --dataset /path/to/verified-dataset --episodes 71 101 \
  --out results/language_attention/<실험>_cosine
```

`--out`은 새 폴더여야 합니다. 기본 모델은 `nvidia/GR00T-N1.7-3B`이며 `--base`로 바꿀 수 있습니다. 전체 체크포인트 대신 `--vlm-weights checkpoints/vision/<실험>-vlm.safetensors`도 지원합니다. 해당 모델/카메라에 맞는 데이터셋 입력을 지정합니다.

Task 943 시험 변환본(에피소드 0)을 기본 GR00T 모델로 확인할 때는 기존 실행기를 인자로 덮어씁니다. 이 경우 결과는 Task 943에 추가 학습하지 않은 기본 모델의 attention입니다.

```bash
./attention-map.sh --dataset ../workspaces/task000943/lerobot/Task_000943_SH5_pilot_lerobot_v21 \
  --episodes 0 --checkpoint '' --batch-size 1 \
  --out results/language_attention/task000943_base_attention
```

Attention은 마지막 유효 prompt query → image keys의 head별 image-conditional softmax 평균입니다. Cosine은 이미지 패치와 instruction feature의 방향 유사도로, `sigmoid(10*cosine)` 색상으로 표시합니다. 실제 attention 확률과는 다릅니다. 두 실행기 모두 기존 렌더러를 사용하고 MP4·NPZ·manifest를 저장합니다. 학습 실행기에서 영상을 자동 생성하지는 않습니다.

## 저장 · 보조 도구

```text
checkpoints/vision/<실험>-vlm.safetensors        VLM 전체 가중치
checkpoints/vision_runs/<실험>/checkpoint-<step>/   비전 재개용 전체 체크포인트
checkpoints/groot/<실험>/checkpoint-<step>/         액션 체크포인트
logs/<실험>.log                                  공통 학습 로그
scripts/activate-conda.sh                        수동 환경 활성화
action-train.sh                          튜닝된 비전으로 액션 학습
scripts/start_labeling.sh                        라벨링 서비스
scripts/legacy/                                 과거 Q/K·last2 실험 실행기
```

수동 환경 설정은 `source scripts/activate-conda.sh`입니다. 보조 액션 학습은 환경 활성화 후 `action-train.sh --dataset ... --name ... --vlm-weights ...`로 실행합니다. 과거 실험 스크립트는 기존 저수준 CLI를 유지합니다. 재개는 동일 설정에 `RESUME=1`을 지정하며 기존 실험/가중치를 덮어쓰지 않습니다.

공통 코드는 `tools/pipeline.py`, 시각화는 `tools/language_attention_videos.py`입니다. `Isaac-GR00T/`는 독립 upstream 체크아웃에 로컬 학습 기능 수정이 포함되어 있으므로 새 clone만으로 기능이 복구되지는 않습니다. 데이터·체크포인트·결과는 이번 정리에서 이동하거나 삭제하지 않았습니다. 이전 셸/문서는 `backups/shell_cleanup_*/`에 보존했습니다.

## Task 905·943 헤드캠 라벨링: 기존 통합 UI

현재 8770은 기존 통합 라벨링 화면에서 왼쪽 헤드캠만 보여줍니다. Task 선택, 여러 라벨, Include/Exclude, 저장, SAM 생성 흐름은 그대로 사용합니다. 두 Task의 **학습용 LeRobot 변환본**을 직접 읽으므로 포인트와 마스크가 해당 변환본에 저장되며 별도 프레임 대응 작업이 필요하지 않습니다. 원본 단일 카메라 화면인 `tools/labeling_page.html`은 이 모드에서 열지 않습니다.

```bash
cd /NHNHOME/WORKSPACE/26motir001_D/intern_team/hand_intern/sw_tuning
bash scripts/start_task_labeling.sh --catalog configs/labeling_head_training.json
# 종료: 저장 및 SAM 완료 후 아래 명령 실행
# bash scripts/start_task_labeling.sh --catalog configs/labeling_head_training.json --stop
```

VS Code에서 8770 포트를 전달하고 <http://localhost:8770/>를 새로고침합니다. Task 943이 기본으로 열리며 상단 선택창에서 Task 905로 바꿀 수 있습니다. 카메라별 서비스는 8774·8771이며 8770 화면에는 헤드캠 한 장만 표시됩니다. 이전의 세 카메라 라벨링 데이터와 저장된 작업은 보존됩니다.

## 세 카메라 데이터용 기존 실행기

`start_labeling.sh`는 원본 실행 흐름대로 데이터셋 하나를 받는 `scripts/start_labeling.sh`를 호출합니다. 인자 없이 실행하면 `DATASET` 환경변수 또는 파일 상단 기본값인 `data/Refilling_Dispenser_lerobot_v21`을 사용합니다.

```bash
cd /NHNHOME/WORKSPACE/26motir001_D/intern_team/hand_intern/sw_tuning
source scripts/activate-conda.sh

# 현재 Task 선택 화면에서 이 실행기로 전환할 때 한 번 실행합니다.
# 브라우저에서 포인트를 저장하고 SAM 작업이 모두 끝난 뒤 실행하세요.
bash scripts/start_task_labeling.sh --catalog configs/labeling_head_training.json --stop

# Task 943: 왼손, 에피소드 0–86
bash start_labeling.sh ../workspaces/labeling_905_943/task000943

# 이후 Task 905로 바꿀 때: 저장 → SAM 완료 → 종료 → 재실행
# bash start_labeling.sh --stop
# bash start_labeling.sh ../workspaces/labeling_905_943/task000905
```

VS Code에서 **8770** 포트를 전달하고 <http://localhost:8770/>를 엽니다. 데이터셋을 바꾼 뒤에는 페이지를 새로고침합니다. 기존 실행기로는 지정한 데이터셋 하나의 에피소드와 세 카메라가 표시됩니다. Task 943은 `target_pad_package`, `left_gripper`, Task 905는 `target_pad_package`, `right_gripper`를 직접 추가해 사용합니다. 새 데이터셋에서도 기본 `water bottle` 라벨이 보이면 원하는 라벨을 추가해 선택하세요.

직접 준비한 데이터셋은 `bash start_labeling.sh /절대/경로/데이터셋`으로 지정합니다. `DATASET=/절대/경로/데이터셋 bash start_labeling.sh`도 동일하게 동작합니다. 데이터셋 경로 인자가 환경변수와 파일 기본값보다 우선합니다. Hugging Face URL이나 원본 MCAP 폴더가 아니라 아래 형식의 로컬 변환본 경로가 필요합니다.

- 왼쪽 헤드캠·양쪽 손목캠을 한 페이지에서 공통 Include / Exclude / 되돌리기 / 저장 버튼으로 작업합니다.
- `저장 → 다음 에피소드` 또는 좌우 화살표로 이동합니다. 미저장 변경은 이동 전에 확인합니다.
- 카메라마다 한 프레임에 예시 포인트를 저장하고, `SAM 마스크 생성` 버튼으로 현재 에피소드의 저장된 예시를 전파합니다. 카메라별 진행 상태와 완료 여부를 표시하며, 완료 후 직접 마스크 검토를 진행합니다. 검토용 MP4는 생성하지 않습니다.
- 화면: `tools/refilling_labeling_page.html`; 기존 서버: `tools/refilling_labeling_dashboard.py`; 실행: `scripts/start_labeling.sh`.
- 로그: `logs/labeling_refilling_dashboard.log`, `logs/labeling_refilling_cam_*.log`.

기존 실행기의 내부 카메라 서비스는 8766–8768이며 브라우저에는 8770만 전달합니다. 모든 SAM 생성 요청은 하나의 공용 모델에서 순서대로 처리합니다.

추가했던 두 Task 선택 기능은 별도 실행기 `bash scripts/start_task_labeling.sh`로만 실행할 수 있으며, 최상위 `start_labeling.sh`에는 연결하지 않습니다. 이 모드는 `configs/labeling_tasks.json`을 사용하며 Task별 내부 포트는 8771–8776입니다. 해당 모드의 종료는 `bash scripts/start_task_labeling.sh --stop`을 사용합니다. 실행기 간 전환 전에는 포인트를 저장하고 SAM 완료를 기다린 뒤, 현재 모드에 맞는 종료 명령을 실행하세요. 스크립트 복원만으로 이미 실행 중인 서비스가 전환되지는 않습니다.

라벨링 전용 영상/메타데이터는 `../workspaces/labeling_905_943/task000{905,943}`에 있습니다. 기존 헤드캠 영상은 프레임 정렬이 같으면 하드링크로 재사용하고, 손목캠은 원본 타임스탬프를 사용해 30Hz의 세 카메라 공통 구간으로 맞춥니다. 이 디렉터리는 **영상 라벨링 전용이며 학습 데이터셋으로 직접 사용하지 않습니다.** 원본과 기존 학습용 변환본은 보존합니다. 각 `_labeling/episode_*_alignment.parquet`에 원본 프레임 대응이 있습니다.

기존 Task 943 시험본의 에피소드 0은 영상·프레임 번호를 그대로 재사용합니다. 세 카메라의 작업 폴더는 기존 `Task_000943_SH5_pilot_lerobot_v21/labels/sam2_semantic/jobs/episode_000000_*`에 연결되어 저장된 포인트와 작업 이력이 유지됩니다. 다른 에피소드의 결과는 각 Task 디렉터리의 `labels/sam2_semantic`에 따로 저장합니다.

영상 준비를 재현하려면 Conda 환경에서 `python tools/prepare_sh5_labeling.py --output ../workspaces/labeling_905_943 --workers 2`를 실행합니다. 이 준비에는 `av`, NumPy 1.26과 호환되는 `pyarrow==19.0.1`이 필요합니다. 완료한 영상과 에피소드 기록은 재사용합니다.

여러 라벨은 `새 라벨 이름` → `+ 라벨 추가`로 만들고 `작업 라벨`에서 선택합니다. 각 라벨에 Include/Exclude 포인트를 따로 지정한 뒤 저장·SAM 생성을 실행합니다. 카메라별 한 예시 프레임에 여러 라벨을 지정할 수 있으며, 대상이 없는 카메라에는 해당 라벨 포인트를 작성하지 않아도 됩니다. `선택 라벨만 표시`로 결과를 분리해 확인합니다. 라벨별 결과는 작업 폴더의 `object_masks.npz`(객체 ID 키)와 `annotations.json`(ID·이름 대응)에 보존됩니다. `masks.npz`의 `arr_0`는 모든 라벨의 합집합이므로 특정 라벨 학습에는 객체별 배열을 선택해야 합니다.

`선택 라벨 제거`는 현재 에피소드의 세 카메라에서 해당 라벨의 예시 포인트를 제거합니다. 확인 후 `저장`으로 반영하며, 저장 전 `되돌리기`로 복구할 수 있습니다. 마지막 라벨까지 제거할 수 있으며 빈 예시는 SAM 생성 대상에서 제외됩니다. 남은 라벨의 마스크는 SAM을 다시 생성하세요. 기존 작업 이력 파일은 보존됩니다.

단일 데이터셋 실행은 상대 경로도 지원합니다. LeRobot v2.1 형식의 `meta/info.json`, `meta/episodes.jsonl`, 왼쪽 헤드캠 및 양쪽 손목캠 영상이 필요합니다. `meta/modality.json`의 video original_key를 사용하며 없으면 기본 카메라 키를 사용합니다. 마스크와 예시는 지정한 데이터셋의 `labels/sam2_semantic`에 저장됩니다.

### SAM 모델 수명

`scripts/start_labeling.sh <데이터셋>` 실행 시 통합 서버가 SAM 모델 하나를 GPU에 미리 로드하며 준비 완료 후 접속 주소를 출력합니다. 세 카메라 작업은 이 모델을 공유하여 순차 처리합니다. 모델은 작업이 끝나도 유지되며, 각 작업의 영상 추출·추론 상태는 새로 생성됩니다. 로그는 `logs/labeling_sam.log`입니다.

종료 및 SAM GPU 메모리 해제: `bash start_labeling.sh --stop`. 실행 중인 마스크 작업도 중단되므로 저장된 예시로 다시 생성해야 합니다. 브라우저 탭을 닫는 것만으로는 서버를 종료하지 않습니다. 학습 세션은 유지됩니다.

### 기존 마스크를 보존하며 보완하기 (현재 동작)

- 변경 없는 라벨의 `object_masks.npz` 배열은 그대로 복사합니다. 새 라벨과 포인트가 바뀐 라벨만 SAM으로 전체 프레임에 전파합니다. `incremental.json`에 재사용·생성·삭제된 객체 ID가 기록됩니다.
- 프레임 슬라이더로 이동해도 기존 포인트를 유지합니다. 놓친 프레임에서 작업 라벨을 선택하고 Include/Exclude 포인트를 추가한 뒤 `SAM 마스크 생성`을 누르면 됩니다. 같은 라벨의 여러 프레임 포인트를 함께 사용합니다.
- `편집 이미지`에서 카메라를 선택하고 `이 이미지의 라벨 제거`를 누르면 그 카메라의 해당 라벨만 제거합니다. `현재 프레임 포인트 제거`는 다른 프레임의 보완 포인트를 유지합니다. 이미지 클릭 시 편집 이미지도 해당 카메라로 선택됩니다.
- 삭제/수정은 저장 전 되돌릴 수 있습니다. 저장 후 생성하면 변경된 결과가 별도 작업 폴더에 기록되며 이전 작업 이력은 보존됩니다. 다른 라벨은 유지되지만, 직접 보완한 라벨 자체는 전체 영상에서 다시 계산됩니다.
- 위 동작은 기존의 ‘카메라마다 한 프레임만 지정’ 방식과 ‘세 카메라 전체 라벨 삭제’ 기본 동작을 대체합니다.



### Hybrid 상단 배경 억제 기본값

`vision-hybrid.sh`는 `UPPER_BACKGROUND_ATTENTION_WEIGHT=0.1`을 기본으로 사용합니다. LLM index15의 실제 image-conditional attention에 상단1→하단0 선형 위치 가중치를 곱하고 target 마스크와 전혀 겹치지 않는 패치만 억제합니다. 파일 상단에서 계수를 조절하고, 0으로 두면 기존 hybrid loss만 사용합니다. tmux 실행에도 전달되며 실제 계수는 run manifest와 모델 config에 기록됩니다. KL/baseline 실행기의 손실은 변경하지 않습니다.

## 바로 실행할 수 있는 기본 경로

- Baseline: 병합 Refilling 데이터, 원본 GR00T.
- KL: 위 905·943 입력과 기본 설정.
- Hybrid의 기존 기본값: `logs/refilling_visual_hybrid_upperbg_nopad_1000_20261111/inputs/head`의 물병+오른손 마스크 snapshot, 헤드캠 단독 recipe. 현재 사용 승인된 마스크를 사용하도록 `ALLOW_LEGACY_MASKS=1`; 정식 시각 검토 완료를 의미하지 않습니다.
- Attention/Cosine: 원본 Refilling 데이터, 에피소드0/1, 완료된 Refilling KL no-padding checkpoint1000. CHECKPOINT를 비우면 지정된 VLM_WEIGHTS 사용; 둘 다 비우면 원본 모델. CLI 가중치를 지정하면 파일의 가중치 기본값을 생략합니다.
- 라벨링: 인자 없이 실행하면 원본 Refilling 데이터.

905·943 KL/액션의 기본 실험명은 위 고정 이름을 사용하고, 나머지 실행기와 영상 출력 폴더는 실행 시각을 붙여 생성합니다. 재개할 때는 기존 EXP_NAME을 명시하세요. 새 기본값은 진행 중인 학습에 적용되지 않습니다.

## VLM 전체 저장 및 액션 학습

KL/hybrid 완료 시 `tools/extract_vlm.py`로 `backbone.*` 전체(비전 인코더·merger·LLM 및 백본에 포함된 출력 모듈)를 `checkpoints/vision/<실험>-vlm.safetensors`에 저장합니다. 액션헤드는 제외합니다. 학습 재개용 전체 체크포인트는 그대로 보존합니다. LLM이 동결된 실험도 LLM 가중치를 함께 저장합니다. 학습 대상 레이어 자체는 변경하지 않습니다.

```bash
./action-train.sh --check
./action-train.sh --vlm-weights checkpoints/vision/<실험>-vlm.safetensors --background
```

액션 학습은 원본 GR00T에 VLM 전체를 엄격하게 로드하고 backbone 전체를 freeze/eval하여 액션헤드만 학습합니다. 기본 데이터는 905·943, 기본 VLM은 위 KL 단계의 출력입니다. 공통 recipe는 헤드캠이며 3카메라 전용 실험과 구분됩니다. `groot-train.sh`는 계속 원본 baseline입니다.

새 VLM 파일에는 `--vlm-weights`를 사용합니다. 기존 비전 전용 파일과 `tools/extract_vision.py`는 과거 실험 재현용으로 보존합니다. 시각화는 기존 `--vision-weights`도 지원하지만 새 VLM 액션 학습에 비전 전용 파일을 주면 전체 백본 키 검증에서 거부합니다. 상위 공통 런처의 옛 `--vision-weights` 옵션 이름은 `--vlm-weights`의 호환 별칭입니다.

### 비전튜닝 시작 모델 고정

`vision-kl.sh`와 `vision-hybrid.sh`는 원본 사전학습 `nvidia/GR00T-N1.7-3B`에서 시작합니다. 셸의 BASE_MODEL_PATH는 이 값으로 고정하며, 공통 런처는 다른 `--base`와 기존 튜닝 VLM/비전 overlay를 거부합니다. 명시적 동일 실험 재개(`RESUME=1`)는 기존 동작을 유지합니다. 액션 학습의 VLM 이식 경로는 유지합니다.
