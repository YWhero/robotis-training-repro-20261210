# Taskset 784/789/790/808/809 학습 재개

작성: 2026-10-16T17:09:49+09:00 (Asia/Seoul).

## 확인한 사실

기존 실행은 완료 기록 없이 16,000스텝 체크포인트 이후 중단됐다. 해당 체크포인트에는 모델 샤드, 프로세서, optimizer, scheduler, RNG와 trainer 상태가 있으며 목표는 총 50,000스텝이다. 저장된 소스 해시와 복구 데이터 영수증 해시가 기록과 일치한다. 복구 데이터는 학습 447개, 검증 50개 에피소드다. 16,000스텝의 주 검증 loss는 0.056366251334400166이며 로봇 성공률이 아닌 오프라인 지표다.

재개 직전 컨테이너에는 B200 MIG 3g.90gb(89GiB) 한 개가 보이고 GPU 작업은 없었다. 컨테이너 RAM 한도는 75GiB, CPU 할당은 3코어, 공유 디스크 여유는 97.68GiB였다. 앞선 학습 스모크 실행에서 GPU 예약량은 약 35.35GiB였다. 기존 실행 스크립트의 MIG UUID는 재부팅 후 달라졌다.

2026-10-16T17:09:49+09:00에 별도 tmux 세션에서 변경되지 않은 복구 809 학습 코드를 checkpoint-16000부터 시작했다. 로그가 16,000스텝 optimizer 상태 복원과 새 유한 loss를 보여준다. 기존 W&B 실행 ID 2ede09099398을 이어 쓴다. 시작 후 관찰값은 GPU 약 36GiB, 컨테이너 메모리 약 50GiB, 디스크 여유 97.7GiB이며 시간에 따라 달라진다.

## 결정

새 [실행 스크립트](../taskset_784_809/resume_from_16000.sh)는 할당된 MIG 한 개를 CUDA 장치 0으로 선택하고, 3코어 할당에 맞게 데이터 로더 1개와 OMP/MKL 스레드 1개를 사용한다. 마이크로배치 4, 유효 배치 32, 복구 데이터, 기존 정규화·optimizer 상태와 총 50,000스텝 목표는 유지한다. 기존 소스 스냅샷은 수정하지 않았다. tmux 소켓은 `hero/.tmux/taskset_resume_20261016.sock`, 세션은 `hero_pt_resume_16000`이다.

자동 승인 심사는 이번 요청에 공개 저장소 목적지와 정리 범위가 명시적으로 승인되지 않았다는 이유로 업로드·자료 정리가 연결된 실행을 거부했다. 새 스크립트에는 그 단계가 없고 학습과 체크포인트 저장만 진행한다. 게시와 정리는 별도 결정이 필요하다.

## 가정과 미해결 사항

컨테이너 파일 캐시는 회수 가능하지만, 다른 작업에 따라 RAM과 디스크 여유가 변할 수 있다. 최종 결과는 50,000스텝과 최종·최선 체크포인트 저장 후 판단해야 한다. 로봇 주행은 하지 않았다.

근거: [실행 로그](../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/pipeline.log), [상태](../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/pipeline_status.json), [레시피](../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/training/recipe.json), [데이터 전환](../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/training/dataset_transition.json).

## 추가 승인과 실시간 진행률 (2026-10-16T17:30:28+09:00)

사용자가 기존에 예약된 공개 [Dongkkka 저장소](https://huggingface.co/Dongkkka/GR00T-N1.7-PaperTowel-784-789-790-808-809-24x15-50k-20261015-110700)에 최종·best_validation 체크포인트를 올리고, 원격 검증 후 해당 로컬 체크포인트를 삭제하도록 명시적으로 승인했다. 이 결정은 위의 게시 보류 기록을 대체한다. 학습은 기존 `code_recovered_809`를 그대로 사용한다. 저장 개수 제한은 학습 중 best와 최신 체크포인트를 유지하며, 종료 시 각각 best와 final이 된다.

별도 [게시 제어 스크립트](../taskset_784_809/publish_after_training.sh)가 tmux `publisher` 창에서 50,000스텝 완료 기록과 학습 전용 파이프라인 종료를 기다린다. 별도 [게시 소스](../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/code_publish_20261016/publish.py)는 프로세서와 재개 상태를 포함한 final/best를 업로드하고 원격 파일마다 크기와 LFS SHA-256 또는 Git blob SHA-1을 검증한다. [정리 가드](../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/code_publish_20261016/cleanup_verified_checkpoints.py)는 고정된 원격 리비전을 다시 확인한 뒤 이 실행의 `checkpoint-*` 디렉터리와 `public_package` 임시 폴더만 삭제한다. 데이터셋, ZIP, 코드, 로그와 영수증은 남긴다. 업로드 실패 시 로컬 체크포인트를 유지한다.

[진행률 CLI](../taskset_784_809/progress.py)는 10스텝 간격의 로그에서 현재 스텝을 읽고 최근 재개 후 평균 속도로 ETA를 계산한다. tmux `progress` 창에서 자동 갱신된다. 17:29 KST 무렵 17,200/50,000스텝, 예상 종료 2026-10-17 03:10 KST를 표시했다. ETA는 처리 속도와 체크포인트 저장에 따라 바뀐다. 점검 당시 75GiB에 가까운 컨테이너 메모리 사용량은 대부분 회수 가능한 파일 캐시(파일 약 62GB, 익명 메모리 약 16.5GB)였고 OOM 이벤트는 없었다.
