# 단일 전체 작업 GR00T N1.7 + Spatial Forcing 학습 시작

## 확인된 사실

- 실행 환경은 `robotis-container`이며 GPU는 B200 `3g.90gb` MIG 하나다. 이번 작업에서 다른 프로세스는 종료하지 않았다.
- Task 786·790·864·866의 변환본은 405개 에피소드다. 시간 간격 이상 4개를 제외한 학습 입력은 train 360개, validation 41개다. 원본 녹화 단위로 분리했고 정확한 중복은 0개다. 24-step 시작점은 train 58,749개, validation 6,747개다. 대표 영상 72프레임 디코딩, 수치값·스키마·15fps·원본 시간 공백 검증을 통과했다. 영수증은 `../../data/taskset_786_790_864_866/prepared_unified/receipt.json`과 `validation.json`에 있다.
- 모든 프레임의 지시문은 “Insert the paper towel roll onto the holder spindle in one smooth attempt, release it, wait until it settles, and retreat the right arm safely.” 하나다. 실제 GR00T `language.task` 로더에서 확인했다. 입력 카메라는 `cam_left_head`, `cam_left_wrist`, `cam_right_wrist`이고, 상태·15fps 24-step 액션은 오른팔 관절 7개와 그리퍼의 8D absolute 값이다. 고정 왼팔은 제외했다.
- 새 run은 `../../groot_workspace/checkpoints/taskset_786_790_864_866_unified/2026-10-29_16-19-59_unified_sf50k`다. 2-step 전·역전파/저장 smoke와 3-step 체크포인트 재개 smoke가 통과했다. GPU peak reserved는 각각 38.00/37.68GiB였다. 50,000-step 본학습은 PID 615909로 시작했고 microbatch 2, effective batch 32, 검증·저장 간격 1,000 step이다. W&B가 `heroywkim@hanyang.ac.kr`에서 실행 중임을 원격 확인했다: https://wandb.ai/youngwoong95-hanyang-university/hero-groot-paper-towel/runs/0e90f2f70d24 .
- 기존 subtask 학습은 완료된 3,000-step 체크포인트에서 멈췄다. 새 run 활성 확인 후 기존 2,000/3,000-step 체크포인트와 smoke/임시 디렉터리를 삭제해 44.92GiB를 확보했다. 기존 로그·설정·W&B 주소와 데이터는 유지했다. `../../groot_workspace/checkpoints/taskset_786_790_864_866/2026-10-29_13-49-38_sf50k/superseded_cleanup.json`에 정리 내역이 있다.

## 프로젝트 결정

- 기존 subtask 체크포인트를 이어 학습하지 않고 GR00T N1.7 base부터 새로 학습한다. 각 원본 녹화는 하나의 작업 지시문을 사용한다. 24-step 창은 원본 녹화 공백이 0.2초 이하인 이전 subtask 경계만 넘을 수 있다. 더 큰 공백은 불연속 동작 학습을 막기 위해 유지한다. SF의 VGGT-1B teacher는 학습 중에만 고정 사용한다. best 체크포인트는 SF 보조 손실을 뺀 고정 validation action loss로 선택한다.
- 50,000 step 종료 후 tmux 파이프라인이 final과 best 재개 가능 체크포인트를 `Dongkkka/GR00T-N1.7-PaperTowel-786-790-864-866-Unified-SF-50k-20261029`에 공개 업로드하고 원격 해시 검증 후 중복 파일만 정리한다. 첫 1,000-step 체크포인트는 별도 자동 검증한다.

## 가정·미해결 상태

- 0.2초 경계는 원본 감사에서 사용한 시간 간격 규칙이다. 로봇 실구동 성공률은 아직 측정하지 않았다. 작성 시점 본학습은 진행 중이고 첫 1,000-step 검증·체크포인트는 미완료다. 이후 `first_checkpoint_verified.json`과 `training/checkpoint_status.json`에서 결과를 확인할 수 있다. ETA는 안정 구간 데이터가 쌓이기 전까지 잠정치다.

1차 자료: [GR00T 공식 저장소](https://github.com/NVIDIA/Isaac-GR00T), [Spatial Forcing 논문](https://arxiv.org/abs/2510.12276), [Spatial Forcing 공식 구현](https://github.com/OpenHelix-Team/Spatial-Forcing).
