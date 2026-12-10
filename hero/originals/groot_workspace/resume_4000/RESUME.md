# 다른 서버에서 4000 step 이후 학습 재개

이 체크포인트는 **복구 재학습으로 생성한 4000 step 상태**입니다. 최초 실행은 실행 중 종료 제어를 추가하는 과정에서 3836 step에 비정상 종료되었고, 저장 주기가 10000 step이라 당시의 상태는 복구되지 않았습니다. 복구 실행은 동일한 베이스 모델, 필터링된 Tasks 726–729 데이터와 학습 설정을 사용합니다.

저장 항목은 모델 가중치, DeepSpeed ZeRO-2 optimizer 상태 두 조각, scheduler, trainer의 global step, 두 rank의 RNG 상태, processor와 데이터 통계입니다. 모델 가중치만 불러오는 새 fine-tuning과 달리, 아래 실행 파일은 Trainer의 체크포인트 복원 경로를 사용합니다.

## 1. 공개 체크포인트 다운로드

Hugging Face 업로드가 완료된 뒤 새 서버에서 실행합니다. 공개 저장소이므로 읽기용 로그인은 필요 없습니다. 전체 체크포인트에는 모델과 optimizer가 포함되어 수십 GB의 디스크 공간이 필요합니다.

```bash
hf download RobotisSW/Groot-n17-PaperTowelRoll-Tasks726-729-RightArmOnly-Filtered \
  --local-dir "$PWD/checkpoint-4000"
```

업로드 검증 결과 파일 `groot_n17_726_729_step4000_hf_verified.json`의 `repo_revision`을 `--revision` 인자로 지정하면 검증한 동일한 버전을 받습니다.

## 2. 원본 학습 데이터 이동

공개 모델 저장소에는 데이터셋을 포함하지 않습니다. 기존 서버의 다음 디렉터리 전체를 새 서버에 복사해야 합니다. `data`, `videos`, `annotations`, `meta` 모두 필요합니다. 기존 파일과 필터링 결과를 유지하세요.

```text
/root/groot_workspace/datasets/groot_paper_towel_roll_726_729/after_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot_right_arm_filtered
```

기존 서버에서 새 서버의 주소와 목적지를 채워 실행합니다.

```bash
rsync -a --info=progress2 \
  /root/groot_workspace/datasets/groot_paper_towel_roll_726_729/after_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot_right_arm_filtered/ \
  USER@NEW_SERVER:/data/paper_towel_filtered/
```

기존 서버에 생성한 `groot_726_729_filtered_dataset.tar`를 복사해 압축 해제해도 됩니다. 데이터 전체 파일의 SHA-256 목록은 `dataset_manifest.json`에 있습니다. 재개 스크립트는 데이터나 통계 파일을 다시 생성하지 않습니다.

## 3. 학습 환경 준비

Linux x86_64, Python 3.10 기준이며 호스트에 NVIDIA 드라이버와 FFmpeg 공유 라이브러리가 필요합니다. GPU 종류에 맞는 드라이버를 설치해야 합니다. 정확한 현재 GR00T 소스와 설치 패키지 버전을 함께 제공합니다. 기존 서버의 로컬 수정이 포함되어 있으므로 GitHub 최신 코드로 대체하지 마세요.

`uv`를 설치한 뒤 다음을 실행합니다.

```bash
bash checkpoint-4000/resume/setup_environment.sh
```

Ubuntu 서버에 FFmpeg가 없다면 먼저 설치합니다. NVIDIA 드라이버는 서버 제공사의 GPU 이미지 또는 해당 GPU용 설치 절차를 사용합니다.

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg
```

기존에 같은 환경이 준비되어 있다면 소스만 풀고 재개 시 `GR00T_REPO`, `PYTHON_BIN`을 해당 경로로 지정할 수 있습니다.

```bash
cd checkpoint-4000/resume
tar -xzf gr00t_training_source.tar.gz
```

주요 버전: PyTorch 2.7.1+cu128, Transformers 4.57.3, DeepSpeed 0.17.6, Accelerate 1.13.0, flash-attn 2.7.4.post1, torchcodec 0.4.0.

## 4. GPU 2개로 학습 재개

현재 optimizer가 GPU rank 2개에 나뉘어 저장되어 있어 **일반 재개는 GPU 2개가 필요합니다**. GPU 종류는 바뀔 수 있지만 메모리와 소프트웨어 호환성이 필요합니다. GPU 개수가 다르면 native ZeRO optimizer 상태를 그대로 복원할 수 없으며 별도의 변환이 필요합니다.

```bash
DATASET_PATH=/data/paper_towel_filtered \
OUTPUT_DIR="$PWD/continued_training" \
CUDA_VISIBLE_DEVICES=0,1 \
bash checkpoint-4000/resume/resume_training.sh
```

`Current global step: 4000`, `Resuming from checkpoint`, DeepSpeed optimizer 로딩 로그를 확인합니다. 다음 optimizer update는 **4001 step**이며, 기본 목표는 총 **20000 step**입니다. 즉, 남은 학습은 16000 step입니다.

기존 learning rate 1e-4, cosine schedule의 총 길이 20000 step, warmup ratio 0.05, state dropout 0.1을 유지합니다. `MAX_STEPS=4000`으로 설정해 완료한 학습으로 인식시키지 마세요. 저장은 이후에도 1000 step마다 수행합니다.

GPU 메모리가 부족하면 micro batch를 줄이고 gradient accumulation으로 실효 batch 96을 유지합니다. 예를 들어 GPU당 8개씩 6회 누적합니다.

```bash
MICRO_BATCH_SIZE=8 \
DATASET_PATH=/data/paper_towel_filtered \
OUTPUT_DIR="$PWD/continued_training" \
CUDA_VISIBLE_DEVICES=0,1 \
bash checkpoint-4000/resume/resume_training.sh
```

지원 micro batch: 1, 2, 3, 4, 6, 8, 12, 16, 24, 48. 누적 방식 변경은 수치 결과에 영향을 줄 수 있습니다.

현재 GR00T iterable dataloader는 재개 시 데이터 seed를 global step만큼 바꿉니다. optimizer와 스케줄은 이어가지만 중단 없이 수행한 실행과 샘플 순서·결과가 완전히 같지는 않습니다.

원본 실행 오류 로그는 기존 서버의 `logs/groot_n17_726_729_right_arm_only_filtered_train.log`, 복구 실행 로그는 `logs/groot_n17_726_729_recovery_step4000.log`입니다.
