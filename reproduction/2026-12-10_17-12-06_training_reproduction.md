# Robotis 학습 재현용 소스 스냅샷

Robotis2에서 사용하던 작업 트리의 코드와 학습 설정을 기존 상대 경로로 보관했습니다. 원본 Git 커밋, 수정 파일 및 서브모듈 핀은 [source_provenance.json](source_provenance.json)에 있습니다. 원본 데이터셋, 영상, 모델 가중치, optimizer, 설치된 환경 및 인증정보는 포함하지 않습니다. 실행 기록에 담긴 processor 설정, 정규화 통계, 검증 분할 식별자 및 레시피는 설정 증거입니다. 새 서버에서 전체 학습을 다시 실행해 검증한 패키지는 아닙니다.

## Hero Holder 25k

- 실행기는 [run.sh](../hero/taskset_784_786_789_875_876/run.sh), 학습 코드는 [train.py](../hero/taskset_784_786_789_875_876/train.py), 입력 변환은 [prepare.py](../hero/taskset_784_786_789_875_876/prepare.py)입니다.
- 원본 실행의 [recipe.json](../hero/groot_workspace/checkpoints/taskset_784_786_789_875_876/holder_3view_b128_25k_no_letterbox_20261210/training/recipe.json)과 launch plan, processor 설정, 검증 설정을 보관했습니다. 784·786·789·875·876, 3뷰, 24-step chunk, effective/micro batch 128, LR 1e-4, 2,000 step마다 검증, 25,000 step, letterbox off, 오른팔 7축 및 그리퍼입니다. 한 episode·한 instruction을 사용하며 원본 구간 연결점을 넘는 24-step 타깃은 샘플링에서만 제외합니다.
- 오래된 Core 35k 및 Basket 35k 설정은 각각 [Core](../hero/taskset_803_820_825_826/)와 [Basket](../hero/taskset_906_907_912/)에 있습니다. 해당 실행의 기록은 각 taskset 이름을 따라 `hero/groot_workspace/checkpoints/`에서 찾을 수 있습니다.

복제 루트에서 환경 복구를 먼저 계획 모드로 확인합니다. `--execute`로 바꾸면 Python 3.10.20, Torch 2.7.1+cu128, FFmpeg와 의존성을 새로 설치합니다. `source`는 이미 복제한 소스를 덮거나 기존 Git 상태를 요구할 수 있으므로 선택하지 않습니다.

```bash
python3 hero/restore_tools/restore.py --target-root "$PWD/hero" --components environment --plan
```

`hero/manifests/download_manifest.json`에는 승인된 경로에서 별도로 받을 GR00T와 Cosmos의 모델 이름, 리비전과 설치 위치가 있습니다. 모델과 **기존에 사용한 동일 리비전의** 5개 데이터셋을 먼저 준비하십시오. 원본 파일과 download receipt는 `hero/data/taskset_784_786_789_875_876/raw/` 하위의 원래 task 이름에 둡니다. Win/네트워크 마운트에서 hardlink가 제한되면 동일한 Linux 볼륨으로 가져오십시오. 이 디렉터리의 `prepared`는 새로 생성합니다.

```bash
export GR00T_REPO="$PWD/hero/taskset_784_786_789_875_876/runtime"
source hero/site.sh
"$PYTHON_BIN" -Bu hero/taskset_784_786_789_875_876/prepare.py
"$PYTHON_BIN" -Bu hero/taskset_784_786_789_875_876/validate_prepared.py
```

`run.sh`는 명시된 W&B 계정의 별도 netrc가 있어야 실행되며 마지막에 기존 코드에 지정된 Hugging Face 저장소로 게시를 시도합니다. 재실행 전 [wandb_account.py](../hero/taskset_784_786_789_875_876/wandb_account.py)와 [publish.py](../hero/taskset_784_786_789_875_876/publish.py)의 계정·저장소가 새 실행에 맞는지 확인하세요. 기존 실행 기록이 있는 디렉터리에 쓰지 말고 `bash hero/taskset_784_786_789_875_876/run.sh "$HERO_ROOT/groot_workspace/checkpoints/repro/holder_new_run"`처럼 신규 경로를 지정합니다. 학습은 할당 GPU 1개와 데이터 준비 후 최소 90 GiB 여유 공간을 확인합니다. 기존 실행 상태를 이어가려면 이 스냅샷과 별도로 대응 체크포인트, optimizer 및 trainer 상태가 필요합니다.

## SW Tuning 비전과 Action Expert

- [sw_tuning README](../hand_intern/sw_tuning/README.md), [vision-kl.sh](../hand_intern/sw_tuning/vision-kl.sh), [vision-hybrid.sh](../hand_intern/sw_tuning/vision-hybrid.sh), [action-train.sh](../hand_intern/sw_tuning/action-train.sh), [yw_tuning](../hand_intern/sw_tuning/yw_tuning/)의 실제 작업 트리를 포함했습니다. [905·943 두 단계 실행](../historical/task905_943_two_stage/)은 과거 훈련 시점에 저장한 코드입니다. 현재 작업 트리와 혼용하지 마세요.
- `hand_intern/sw_tuning/.conda/envs/tuning`에 Linux x86-64 환경을 설치합니다. [Conda explicit](sw_tuning_linux64_conda_explicit.txt)은 Python 3.12.16과 네이티브 패키지를 고정합니다. [Python 버전 기록](sw_tuning_python_versions.txt)에는 실제 Torch 2.9.0+cu128, Transformers 4.57.3, FlashAttention 2.8.3, TorchCodec 0.8.0, W&B 0.23.0이 있습니다. Python 버전 기록 전체를 그대로 pip에 넘기지 마세요. 저장된 `hand_intern/sw_tuning/Isaac-GR00T/pyproject.toml` 및 `uv.lock`을 기준으로 CUDA 12.8에 맞는 빌드를 설치한 뒤 버전을 대조합니다. SAM2를 쓰는 전처리는 `cache/segmentation/sam2-source`를 참조하며 체크포인트는 별도로 준비해야 합니다.
- 동일 데이터 및 검증된 마스크, 원본 GR00T, Action Expert 입력에 사용할 비전 체크포인트를 준비합니다. 새 데이터·런 이름을 지정해 해당 런처의 `--check`를 통과한 뒤 `--background`를 사용합니다. W&B/HF는 새 서버에서 새로 인증하고 기존 업로드 대상으로 접근할 권한과 의도를 확인합니다.
- 별도 [Whitepad latent-MI direct / relative Action Expert 런처](../hand_intern/workspaces/task905_943_whitepad_direct_1203/) 및 그 런타임 소스 [Isaac-GR00T-robotis](../Isaac-GR00T-robotis/)도 보관했습니다. 이 변형은 위 Conda 경로와 다른 `Isaac-GR00T/.venv/bin/python`을 찾습니다. [Direct Python 버전 기록](direct_action_python_versions.txt)에 맞춰 해당 위치에 환경을 만들거나 `scripts/ttg_env.sh`의 경로를 새 환경으로 지정합니다. 렌더링·변환에 쓰이던 [sidecar 버전](direct_action_extra_python_versions.txt), `inputs`의 별도 VLM weights, 원래 데이터·모델 snapshot 위치를 확인합니다. `bash launch_action.sh --print-command`와 `bash launch_relative_action.sh --print-command`는 학습을 시작하지 않고 실제 인자를 보여줍니다. 이 변형은 원래 오프라인 모델 snapshot과 외부 리소스 경로를 전제로 하므로 새 서버에서 경로를 바인딩해야 합니다.

## 로컬 Git 번들

GitHub 연결 전에는 번들을 새 서버로 복사한 뒤 다음과 같이 소스를 꺼낼 수 있습니다.

```bash
git clone --branch main portable_training_20261210.bundle robotis-training-repro
```
