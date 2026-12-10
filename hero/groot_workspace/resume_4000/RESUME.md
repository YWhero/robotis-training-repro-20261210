# checkpoint-4000 재개: 새 서버 조건

원본 재개 이력과 명세는 `../../originals/groot_workspace/resume_4000/RESUME.md`,
이 폴더의 `recovery_context.json`과 `dataset_manifest.json`에 보존되어 있습니다.
이전 체크포인트는 최초 실행의 3836 step 상태를 되살린 것이 아니라,
같은 베이스 모델과 필터링된 Tasks726–729 데이터로 복구 재학습한 4000 step 상태입니다.

## 현재 복원된 것과 빠진 것

Python 3.10.20, Torch 2.7.1+cu128, 원본 GR00T 소스·패치, 재개 스크립트는 복원됐습니다.
별도 환경 설치나 시스템 패키지 설치가 필요하지 않습니다.
학습 데이터와 실제 checkpoint-4000 파일은 이번 이관에서 제외됐습니다.
공개 체크포인트 참조는 `../../manifests/download_manifest.json`의 비활성 이력에 있으며,
무작정 최신 revision을 내려받지 마세요. 원본 생산자 기록과 해시로 확인해야 합니다.

현재 할당은 GPU/MIG 1개입니다. 기존 native ZeRO-2 optimizer 체크포인트는
두 rank의 optimizer/RNG 상태를 포함하므로 현재 스크립트는 **2개 GPU rank를 요구**합니다.
한 MIG에서 두 프로세스를 띄우는 방식으로 충족했다고 간주하지 않습니다.
1-GPU 전환에는 별도의 변환·검증이 필요하며 이번 복원에서는 수행하지 않았습니다.
가중치만 읽어서 새 학습을 시작하는 것은 optimizer까지 이어가는 완전 재개와 다릅니다.

## 경로와 명령 검토

모든 데이터·체크포인트·출력은 hero 내부에 배치합니다. 아래는 파일을 수정하거나
학습하지 않는 명령 검토 예시이며 실제 GPU 2개가 있다는 뜻은 아닙니다.

```bash
cd /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero
source ./site.sh
NUM_GPUS=2 \
CHECKPOINT_DIR="$HERO_ROOT/checkpoints/checkpoint-4000" \
DATASET_PATH="$HERO_ROOT/data/paper_towel_filtered" \
OUTPUT_DIR="$HERO_ROOT/groot_workspace/checkpoints/continued_training" \
  bash groot_workspace/resume_4000/resume_training.sh --dry-run
```

실행 전 모델·optimizer 두 조각·scheduler·trainer global step·두 rank의 RNG·processor·통계,
동일한 필터링 데이터의 data/videos/annotations/meta 전체를 확인해야 합니다.
재개 스크립트는 데이터나 통계를 재생성하지 않습니다.

성공적으로 재개하면 다음 optimizer update는 4001 step, 목표는 총 20000 step입니다.
learning rate 1e-4, cosine 총 길이 20000, warmup ratio 0.05, state dropout 0.1,
저장 간격 1000 step을 유지합니다. `MAX_STEPS=4000`으로 바꾸지 마세요.

2-GPU 조건에서 `MICRO_BATCH_SIZE=8`이면 누적 6회로 실효 배치 96을 유지합니다.
지원 microbatch는 1, 2, 3, 4, 6, 8, 12, 16, 24, 48입니다.
누적 방식 변경은 수치 결과를 바꿀 수 있습니다. 기존 iterable dataloader는 재개 시
데이터 seed를 global step만큼 바꾸므로 중단 없는 실행과 샘플 순서까지 같지는 않습니다.

`recover_to_step4000.sh`는 stop-at-step 콜백을 사용하는 새 복구 학습이고,
이 `resume_training.sh`는 native 체크포인트 재개입니다. 둘을 혼동하지 마세요.
원본 서버 PID 기반 queue는 비활성화돼 있고 업로드도 자동 실행하지 않습니다.
