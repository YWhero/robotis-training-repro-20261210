# GR00T 환경 복원 기록

확인 시각: 2026-10-06T09:56:05.834125+09:00. 설치·수정·캐시·임시 파일·출력은 모두 `hero/` 내부에 두었습니다. 본 학습을 시작하거나 기존 작업을 중지하지 않았습니다.

## 검증된 결과

- 이전 파일 3,165개는 설치 전 SHA-256 검증을 통과했고, 원본 압축파일도 생산자 체크섬과 일치합니다. 원본 스크립트·패치·환경 명세는 보존했습니다.
- main/tune 소스는 고정 커밋 `626af89d3e914ec92eab5323e23b9ed44a7b26c8`의 독립 Git 저장소입니다. 상위 저장소의 Git 객체를 읽어 복원했으며, main 5개/tune 23개 수정 파일의 해시가 일치합니다. 외부 Git alternates에 의존하지 않습니다.
- Python 3.10.20, Torch 2.7.1+cu128, Transformers 4.57.3, DeepSpeed 0.17.6, FlashAttention 2.7.4.post1 및 원본 패키지 141개의 버전을 확인했습니다. Transformers 패치 2개도 일치합니다.
- 원본 목록에서 누락된 DeepSpeed 필수 의존성 `nvidia-ml-py==13.580.82` 하나를 대상 서버 보완 명세에 별도로 기록해 설치했습니다. 원본 버전은 변경하지 않았고 `pip check`와 NVML 초기화가 통과했습니다.
- GR00T 사전학습 모델 7개 파일과 Cosmos 10개 파일은 명세의 고정 리비전·크기·해시로 검증했습니다. Cosmos의 익명 다운로드는 접근 제한을 받았지만 기존 계정 캐시에 같은 리비전이 있어 검증 후 복사했습니다. 토큰은 복사하거나 출력하지 않았습니다.
- main/tune 학습 진입점 `--help`, 오프라인 Cosmos 프로세서, H.264 4프레임 디코딩, 작은 CUDA 행렬 연산 및 BF16 FlashAttention 순전파·역전파가 통과했습니다.
- 복원 도구 테스트 9개가 통과했습니다. 과거 배치 값은 유지했고 실제 학습은 실행하지 않았습니다.

## 공용 항목과 hero 전용 항목

Git·기존 Conda 설치 도구·시스템 FFmpeg·GPU 드라이버는 재사용합니다. 상위 저장소의 Git 객체, 기존 HF 다운로드 도구와 모델 캐시도 읽기 전용으로 활용했습니다. 별도 Conda bootstrap을 설치하지 않았습니다.

상위 Python 3.12/Torch 2.9 환경은 원본과 달라 학습 환경으로 공유하지 않습니다. 두 커스텀 GR00T 소스, Python 3.10 런타임, venv, 패치, 모델 및 모든 쓰기 상태는 hero 안에 둡니다.

원본 Conda FFmpeg 8.0.1에는 libx264 인코더가 없습니다. 작은 검증 영상을 만들 때만 기존 시스템 `/usr/bin/ffmpeg`를 사용하고 해당 subprocess의 LD_LIBRARY_PATH를 제거했습니다. 디코딩은 복원 환경의 TorchCodec으로 검증했습니다. 시스템 패키지를 변경하지 않았습니다.

## 사용 방법

```bash
cd /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero
source ./site.sh
python --version
python -m pip check
python restore_tools/check_training.py --gpu
```

`site.sh`는 hero venv·캐시·임시 경로를 선택하며 GPU 프로세스 1개, 데이터 로더 worker 2개, OpenMP/MKL thread 4개, foreground 실행, WandB 비활성화를 기본값으로 둡니다. 학습 중 HF는 오프라인입니다. 새 셸에서 source하고, main/tune 소스 선택은 해당 실행 스크립트를 이용하세요.

실제 데이터셋 경로가 정해지면 먼저 학습 없이 명령을 확인합니다.

```bash
DATASET_PATH="$HERO_ROOT/data/YOUR_DATASET" \
  bash groot_workspace/train_groot_n17_3cam_mask_vlm.sh --dry-run
```

arms16 h20 기본 비전은 `grootn1.7_tune/train_groot_n17_3cam_arms16_h20_basevision.sh`를 사용합니다. 과거 배치 28/96의 MIG 적합성은 미검증이므로 실제 실행 전 작은 smoke 설정을 정해야 합니다. 배치와 gradient accumulation 의미는 원래 trainer 구현에 맞춰 확인해야 합니다.

환경 재검증:

```bash
python3 -B restore_tools/restore.py --components validate --require-gpu --execute
```

기존 도구를 활용한 복원 재현 명령:

```bash
python3 -B restore_tools/restore.py --components source,environment \
  --source-cache "$HERO_ROOT/../Isaac-GR00T" \
  --conda-executable /home/k_humanoid_3/miniconda3/bin/conda --execute
```

상위 환경에 `uv sync`를 실행하거나 원본 패키지를 임의로 최신화하지 마세요. 원본 `verify_hero.py`는 전달 당시 파일을 검사하므로 이번에 수정한 복원 도구 4개를 차이로 보고합니다. 이를 감추려고 원본 inventory를 갱신하지 않았습니다. 설치 전 검증 결과와 대상 서버 수정 해시는 각각 `logs/payload_verification_before_setup.json`, `logs/setup_receipt.json`에 있습니다. 원본 압축파일은 그대로 보존했습니다.

## 남은 입력과 검증 한계

실제 자원은 B200 MIG 4g.90gb 1개, 72 SM, 89GiB이고 컨테이너 RAM 상한 100GiB·CPU 시간 상한 4코어입니다. 기존 학습 작업이 함께 사용 중이며 중지하지 않았습니다. 기록 시점 공유 저장소 여유: 77.8 GiB. 여유량은 변할 수 있습니다.

학습 데이터, 전체 모델 추론, 학습 step, optimizer 재개, 원래 배치에서의 메모리는 검증하지 않았습니다. 다음 입력은 데이터셋과 학습 프로필입니다. Stage1vision은 제외된 initializer가 필요하고, 완전 재개는 원본 체크포인트·동일 데이터 및 2-rank optimizer 검토가 필요합니다. SAM2 선택 작업은 누락된 원본 소스를 별도로 받아야 합니다. 이러한 입력을 임의로 대체하지 않았습니다.

## 근거

- [설치 기록](../../logs/setup_receipt.json), [환경 검증](../../logs/environment_validation.json), [학습 진입점·영상·GPU 검증](../../logs/training_readiness.json), [모델 검증](../../logs/pretrained_models_restored.json).
- [원본 이관 안내](../../RESTORE_GUIDE.txt), [원본 환경 명세](../../manifests/environment_rebuild_manifest.json), [대상 의존성 보완](../../manifests/target_environment_additions.json).
- [NVIDIA 고정 소스](https://github.com/NVIDIA/Isaac-GR00T/tree/626af89d3e914ec92eab5323e23b9ed44a7b26c8), [GR00T 고정 모델](https://huggingface.co/nvidia/GR00T-N1.7-3B/tree/2fc962b973bccdd5d8ce4f67cc63b264d6886495), [Cosmos 고정 모델](https://huggingface.co/nvidia/Cosmos-Reason2-2B/tree/9ce19a195e423419c349abfc86fd07178b230561).

## 학습 설정 복원 후속 점검 (2026-10-06T10:16:44.149694+09:00)

여섯 실행 스크립트의 기본 명령과 실제 modality 등록을 모두 확인했습니다.
카메라·state·action 순서는 JSON 매핑과 일치합니다. GR00T 2개 shard와 Cosmos 1개 파일의
총 1,657개 tensor 헤더에서 형태·바이트 범위·shard index 일치를 확인했습니다.
가중치 전체를 로딩하거나 추론한 결과는 아닙니다.

| 프로필 | 실제 행동 스텝 | 실제 행동 차원 | 원본 batch 인자 | 누락 입력 |
| --- | --- | --- | --- | --- |
| three_cam | 24 | 16 | 28 | dataset |
| right_arm_730 | 24 | 8 | 96 | dataset |
| right_arm_726 | 24 | 8 | 96 | dataset |
| tune_h20_base | 20 | 16 | 28 | dataset |
| tune_h20_stage1 | 20 | 16 | 28 | dataset, stage1_initializer |
| tune_h40_stage1 | 40 | 16 | 28 | dataset, stage1_initializer |

모든 프로필은 state 16차원과 동일한 순서의 카메라 3개를 사용합니다.
모델은 40 x 132로 패딩하며 실제 horizon 20/24는 원본 설정입니다.
원본 trainer의 실효 batch는 global_batch_size * gradient_accumulation_steps이고,
GPU당 microbatch는 global_batch_size / num_gpus입니다. 원본 batch 인자는 바꾸지 않았습니다.

현재 tune/재개 안내는 hero 경로로 정리하고 복원 완료 항목과 제외된 입력을 구분했습니다.
재개용 환경 준비 스크립트도 기존 Conda/Git 도구를 재사용합니다.
원본 2-rank optimizer 재개 제약은 유지했고 1-GPU 변환은 하지 않았습니다.
원본 안내와 스크립트는 originals에 보존되어 있습니다.

hero에서 `python3 -B restore_tools/check_profiles.py`로 GPU 없이 다시 점검할 수 있습니다.
[프로필별 결과](../../logs/profile_readiness.json),
[후속 복원 기록](../../logs/restoration_followup_receipt.json)을 참조하세요.
이번 후속 작업에서는 데이터 다운로드·GPU 할당·기존 학습 변경을 하지 않았습니다.
