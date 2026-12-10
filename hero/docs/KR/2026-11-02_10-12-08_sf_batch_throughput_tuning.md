# SF 학습 배치 처리속도 조정 — 2026-11-02_10-12-08 KST

검증 사실: Robotis의 `robotis-container`에서 수행했다. 할당 자원은 B200 MIG 4g.90gb(89 GiB) 1개, 컨테이너 RAM 한도 100 GiB, CPU 할당량 4코어다. SF 학습의 완전한 재개용 체크포인트는 53,000 step이며, 당시 best validation은 44,000 step이다. 53k 하드링크 롤백 사본을 `training/recovery_archive/performance_tuning/checkpoint-53000`에 보존했다. 관련 없는 프로세스는 종료하지 않았다.

SF 학습과 해당 자동 재시도 경로를 53k에서 멈췄다. 후속 Core 작업은 SF 최종 업로드·정리가 끝날 때까지 대기한다. 동일한 53k 모델·optimizer·scheduler·RNG에서 각각 60 optimizer step을 독립 시험하고 앞 10 step을 시간 측정에서 제외했다. 유효 batch 32, worker 0일 때 microbatch 2 × 누적 16은 측정한 50 step 평균 2.513205초/step, GPU 최대 예약 메모리 38.832 GiB였다. microbatch 4 × 누적 8은 1.698651초/step, 39.844 GiB였다. 양쪽 모두 실제 유효 batch, 유한한 loss와 gradient norm을 확인했다. step 시간은 32.41% 줄었지만 전체 종료 시간이 같은 비율로 줄어든다는 뜻은 아니다.

결정: 유효 batch 32, 세 카메라 입력, 고정 VGGT teacher, 모델·데이터·action/SF loss, optimizer와 2차 cosine scheduler를 유지하면서 4 × 8로 이어간다. 설치된 Transformers가 체크포인트의 `trainer_state.json`에서 batch를 복원하므로, 원본을 보존하고 `training/continuation_resume/micro4/checkpoint-53000` 하드링크 사본의 메타데이터와 recipe만 바꿨다. `batch_transition.json`에 변경 이력을 남겼다. 실제 재개 프로세스에서 4 × 8 = 32와 유한한 loss·gradient norm을 확인했다. W&B: https://wandb.ai/youngwoong95-hanyang-university/hero-groot-paper-towel/runs/0e90f2f70d24.

근거 파일: `groot_workspace/checkpoints/taskset_786_790_864_866_unified/2026-10-29_16-19-59_unified_sf50k/performance_bench/micro2/benchmark_result.json`, `performance_bench/micro4/benchmark_result.json`, `training/performance_tuning_decision.json`, `training/batch_runtime_verified.json`, `training/continuation_status.json`, `continuation_50k_to_100k.log`. 20k·40k 원격 업로드는 검증됐고 60k·100k·final·best 업로드는 아직 남았다. Core 학습은 SF 완료·원격 검증·정리 이후 시작하도록 예약 상태다. 약 22시간 ETA는 잠정치이며 업로드 시간은 별도다.

가정과 미해결 사항: microbatch 묶음이 바뀌면 부동소수점 계산이 조금 달라질 수 있고 iterable sampler는 재개 시 다시 시드를 설정한다. 따라서 비트 단위로 같은 학습은 아니다. 다음 54k 및 이후 체크포인트의 고정 검증 action loss로 품질을 감시해야 한다. 이 문서 작성 시점에는 전환 후 첫 54k 체크포인트가 아직 생성되지 않았다. 44k/53k/74k 롤백 사본은 삭제 승인 전까지 보존한다.

추가 확인, 2026-11-02 10:56 KST: 전환 후 첫 `checkpoint-54000`이 완전히 저장돼 재개 가능하며 모델·optimizer·scheduler·RNG·SF projector 파일을 확인했다. 고정 action 검증 손실은 53k의 0.0507716에서 54k의 0.0456367로 개선됐고, best는 44k의 0.0375969이다. 학습은 유한한 loss·gradient를 기록하며 계속됐다. 별도 `safety_snapshot.py` 감시기가 trainer의 선삭제 회전 및 phase-2 별칭 정리와 분리된 `training/safety_resume/`에 최신 완료 체크포인트 하나를 하드링크로 보존한다. 54k 별칭과 원본의 optimizer inode가 같고 디스크 여유는 111.59 GiB로 그대로임을 확인했다. 이후 재시도 시 `extend_100k.py`가 이 별칭을 재개 후보로 사용하고 다음 저장에 필요한 여유 용량을 계산하며, SF 학습 프로세스가 없을 때 표식 없는 불완전한 직접 저장본만 정리한다. 감시기의 첫 자동 55k 교체는 아직 검증 전이다. 최종 공개 업로드 검증 뒤에만 감시기 별칭을 정리한다. 기존 복구 보관본은 삭제하지 않았다.

추가 확인, 2026-11-02 11:07 KST: `checkpoint-55000`과 안전 별칭이 모두 완전하며 재개 가능하다. 감시기는 자신이 만든 54k 별칭만 제거했다. SF 학습 PID는 55k 이후에도 유한한 action/SF loss와 gradient norm을 기록하며 진행됐다. 55k 고정 검증 손실은 0.052148로 54k보다 높으므로 54k의 단일 개선만으로 최종 품질을 단정하지 않는다. 44k best는 보존 중이다. 보호본을 가진 상태의 저장 중 디스크 여유가 100 GiB 아래로 잠시 내려가자 기존 용량 복구 코드가 검증된 smoke 산출물 두 개를 정리했고, 이후 여유 공간은 156.52 GiB가 됐다. 후속 Core 작업은 SF 100k 업로드·정리 완료까지 대기한다.

1차 문서: https://huggingface.co/docs/transformers/main_classes/trainer (유효 batch와 재개 동작), https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html (GPU·데이터 로딩 성능 조정).
