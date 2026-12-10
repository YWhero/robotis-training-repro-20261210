# SF 학습 복구 및 체크포인트 단계별 업로드

작성: 2026-11-02 03-30-08 KST. 이 문서는 완료 보고가 아닌 진행 중인 복구 기록입니다.

## 확인된 사실

- SF 첫 구간은 50,000 optimizer step을 완료했습니다. 이어 학습은 완전한 74,000-step 체크포인트까지 진행됐지만, 저장 함수가 범위 밖의 `args`를 참조해 `NameError`로 중단됐습니다. 이어 학습 로그에 동일 오류가 24회 있습니다. 예약된 두 카메라 학습 코드에도 같은 잠재 오류가 있었습니다.
- 요청한 60,000-step 보존본은 생성되지 않았습니다. 20,000·40,000-step 보존본은 완전하며, 44,000·74,000-step 완전 체크포인트를 검증한 뒤 `training/recovery_archive/`에 하드링크 롤백본으로 보존했습니다.
- 이전 74,000-step 체크포인트를 새 복구 결과로 잘못 판단하는 정리 조건 때문에 50,000-step 임시 재개본이 모델 로딩 전에 삭제됐습니다. 원래 44,000-step 첫 구간 체크포인트는 유효합니다.
- 두 학습 코드 모두 수정 후 실제 2-step 학습과 체크포인트 저장을 통과했습니다. GPU 예약 메모리 최고치는 SF 약 38.0 GiB, 두 카메라 약 36.0 GiB였습니다. 검증용 체크포인트는 확인 후 정리하고 로그는 남겼습니다.

## 복구 결정과 자동화

- 저장 함수는 전달받은 `smoke` 변수를 사용하도록 수정했고, 50,000-step 재개본은 새 60,000-step 마일스톤이 검증될 때까지 유지하도록 했습니다.
- 같은 실험에서 44,000부터 50,000까지 재구성한 뒤 두 번째 구간을 다시 진행해 실제 60,000-step 체크포인트를 만들고 100,000까지 진행합니다. 74,000 롤백본은 Trainer의 자동 회전 대상 밖에 유지합니다. 재개 시 iterable sampler가 다시 시드를 설정하므로 비트 단위 동일 재현은 아닙니다.
- `milestone_uploader.py`가 20k·40k·60k·100k 보존본이 생성되는 대로 각 파일 묶음을 `Dongkkka` 공개 저장소에 업로드하고 원격 크기·해시를 검증해 시점별 영수증을 남깁니다. 최종 게시에서는 final과 best validation을 추가하고 전체 업로드를 확인한 뒤 기존 정리 절차를 실행합니다. 예약된 두 카메라 학습은 SF 100k 완료·업로드·정리 영수증을 확인한 뒤에만 시작합니다.

## 근거와 미확인 사항

- 원본 로그: `groot_workspace/checkpoints/taskset_786_790_864_866_unified/2026-10-29_16-19-59_unified_sf50k/continuation_50k_to_100k.log`, 같은 실행 폴더의 `rebuild_44k_to_50k.log`, `milestone_upload.log`.
- 상태/영수증: `training/recovery_rewind.json`, `training/milestone_uploads/step_*.json`, `training/continuation_status.json`, 그리고 각 실험의 `extension_plan.json`·`queue_plan.json`.
- W&B: https://wandb.ai/youngwoong95-hanyang-university/hero-groot-paper-towel/runs/0e90f2f70d24
- 작성 시점에 학습과 업로드는 진행 중입니다. 단계별 원격 영수증, 100k final/best, 예약 학습 결과는 후속 확인이 필요합니다. 44k·74k 롤백 백업의 자동 삭제는 승인 검토에서 거절되어 보존 중입니다.
