# 키친타월 홀더 삽입: subtask 기반 GR00T 5만 step 학습

작성: 2026-10-15_11-21-14 KST. 모든 세팅·산출물은 hero 내부이며 로봇 구동은 수행하지 않았다.

확인한 사실과 데이터 선택

사용자 요청: Task784/789/790/808/809, LeRobot v2.1, action chunk24,15FPS,50,000 optimizer step,
W&B·tmux, 종료 후 Dongkkka 공개 저장소에 final/best validation·재개 상태 업로드, 검증 후 정리.
Task808은 원시 MCAP이며 기존 Cyclo 변환기로101개 에피소드·v2.1·15FPS로 변환했다.
전용 FFmpeg의 H.264 인코더 부재는 hero 내부 wrapper로 시스템 FFmpeg/libx264를 호출해 해결했다.
hero 전용 환경에만 mcap1.5.0,mcap-ros2-support0.5.7,lz4 4.4.5,zstandard0.25.0을 추가했다.
공유 소스·환경과 다른 실행 작업은 변경하지 않았다.

원본 에피소드 수는784100,789100,79098,808101,80999이다. 다운로드 ZIP의 SHA256·CRC를 확인했다.
전체 영상 조사에서 Task809의77개 에피소드가 Parquet와 길이가 다르며 최대65프레임 차이가 있었다.
수동 삭제된20번 이후 번호 대응이 어긋나는 정황이다. 길이가 우연히 같아도 정렬을 증명하지 못하므로
809의20–98번은 추측 재매핑·꼬리 자르기 없이 제외했다. 809/98은97과 영상4개가 중복이었다.
809의0–19번과 나머지4종은 모두 포함했다. 제외한 원본을 수정하거나 삭제하지 않았다.
선택된1,676개 영상 모두 Parquet 길이와15FPS가 일치하며40개 대표 스트림을 실제 디코딩했다.

최종 학습377개/86,854프레임, 검증42개/9,629프레임이다. 원본 task별 학습/검증은
78490/10,78990/10,79088/10,80891/10,80918/2이다. seed42로 에피소드 단위 분리했고
녹화 지문이 두 split에 겹치지 않는다. 정규화는 학습 데이터에서만 계산했다.
이 분리는 새 수집 세션이나 실측 홀더 위치 일반화를 별도로 증명하지 않는다.

공식 subtask 학습 방식

[공식 loader](https://github.com/NVIDIA/Isaac-GR00T/blob/main/gr00t/data/dataset/lerobot_episode_loader.py)는
language.sub_task를 사용하면 에피소드별 start/end/text 구간에서 해당 프레임의 지시문을 가져온다.
원본 subtask_index와 subtasks.parquet를 이 구간으로 연결했다. 선택된419개 모두
①정렬·삽입 ②release·안착 대기 ③후퇴의 세 구간을 가진다.
공식 구현은 다음 지시문을 action horizon의 절반만큼 앞쪽에도 허용한다. 이번에는12프레임,0.8초이며
이 경계 처리도 유지했다. 다른 에피소드나 제외 구간을 이어 action horizon을 만들지 않는다.
추론에도 현재 subtask 지시문을 입력해야 한다. 단계 완료 판정·전환은 외부 supervisor/운영자가 맡으며
이번 학습이 자동 단계 분류기를 추가하지는 않는다.
검증은 각 에피소드·단계별 고정1개씩 총126개 window에서 영상 증강 없이 고정된 diffusion RNG로 수행한다.
검증 후 학습 RNG를 복원하고 단계별 손실도 기록한다.

왼팔 제외 판단

카메라는 left-head,left-wrist,right-wrist3개를 그대로 사용한다. state와 action은 오른팔 관절7개+
그리퍼의8차원만 선택한다(원본22차원 중8:16). 왼팔은 state와 action 모두에서 제외했다.
측정된 task 내 왼팔 관절 변화는 최대 약0.0004434rad였다. 사용자가 수집·추론에서 같은 자세를
유지하므로 정보가 적고, 작은 센서 잡음이 정규화 과정에서 상대적으로 확대될 가능성이 있다.
따라서 이번 조건에서는 제외가 적합하다고 판단했다. 정확도 개선 효과 자체는 아직 검증하지 않았다.
왼팔 상태가 모든 작업에서 불필요하다는 일반적인 결론은 아니다. 고정 자세가 바뀌면 계약을 재검토해야 한다.
실제 왼팔 고정은 로봇 컨트롤러가 계속 담당해야 한다.
[공식 modality 문서](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/data_config.md)는
state와 action 그룹을 독립적으로 선택하도록 지원한다.

실행 설정·검증·후속 처리

50,000 optimizer step; microbatch4×accumulation8=유효batch32; BF16/TF32; AdamW;
action LR1e-4,vision LR1e-5; cosine,warmup5%,WD1e-5,grad clip1; 영상256,crop0.95,
기존 ColorJitter,state dropout0.2. LLM은 고정하고 비전20–23층·main merger와 행동 head/projector를 학습한다.
비전 마지막4개 선택은 기존 workspace를 활용한 조정이며 NVIDIA의 보편적인 기본값이라는 뜻은 아니다.
[공식 fine-tune 설정](https://github.com/NVIDIA/Isaac-GR00T/blob/main/gr00t/configs/finetune_config.py)을 참고했다.
유효 action은24×8이며 사전학습 네트워크의 padding capacity40×132는 유지한다.
15FPS는 목표 명령의 시간 간격이다. 실제 로봇의15Hz 발행과 실행 window는 배포 설정에서 맞춰야 한다.

실제 GPU2-step, 전체 체크포인트 저장, optimizer/scheduler/RNG를 읽는2→3 step 재개가 통과했다.
최대 allocated34.64GiB/reserved35.35GiB였다. 이 검증은 Task809 격리 전 입력에서 실행했고,
최종 선별 입력은 계약 검증을 추가 통과한 뒤5만 step 본 학습에 사용한다.
subtask 연결·오른팔 계약·split 중복 방지·학습 통계·원격 무결성 실패 조건5개 테스트가 통과했다.
선택한 비전·행동 파라미터의 유한하고0이 아닌 gradient도 확인했다.
5만 step 완료 결과·최종/best 모델·업로드·정리는 아직 진행 전이다.

실행 경로: `/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k`
Tmux: `hero_pt_20261015_110700` / socket `/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/.tmux/taskset.sock`.
[W&B](https://wandb.ai/donggunkim-kyung-hee-university/hero-groot-paper-towel/runs/2ede09099398) / [공개 업로드 예정 저장소](https://huggingface.co/Dongkkka/GR00T-N1.7-PaperTowel-784-789-790-808-809-24x15-50k-20261015-110700).
저장소 이름과 공개 쓰기 권한은 확인했으며 모델 파일은5만 step 성공 종료 후 업로드한다.

1,000 step마다 고정 검증 masked normalized flow-matching loss를 측정해 best와 최신 재개용 checkpoint를
유지한다. best는 손실 기준이며 실제 로봇 성공률 best를 의미하지 않는다.
각 checkpoint는 모델·processor/통계·optimizer·scheduler·RNG·trainer state·recipe·데이터 계보·추론 계약을 포함한다.
재개 시 native iterable loader가 seed를 조정하므로 미리 읽은 데이터 순서까지 bit 단위로 재현하지는 않는다.

학습 성공 후 final/과 best_validation/, 재현 코드·소스 commit/diff·패키지 버전·선별 기록·체크섬을 공개 업로드한다.
모든 원격 파일의 크기와 LFS SHA256 또는 Git blob SHA1이 일치해야 정리한다.
업로드 실패 시 산출물을 보존하고 재시도한다. 검증 후에만 중복 LeRobot ZIP, 원시808 MCAP 압축 해제본,
실패한 변환 임시 출력, smoke 모델, 업로드 staging 링크를 정리한다.
실제 최종/best 로컬 checkpoint, 학습 입력, 변환된808, Task809 원본 증거, 코드·로그는 보존한다.

모니터링 명령:

```bash
tmux -S /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/.tmux/taskset.sock attach -t hero_pt_20261015_110700
tail -f /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/pipeline.log
```

pipeline_status.json에서 training/publishing/complete_uploaded_and_cleaned 또는 오류 상태를 확인한다.
같은 작업을 중복 실행하지 않는다. 재개는 run의 code/train.py에 --resume CHECKPOINT와 새 --output을 주고
같은 micro/effective batch·데이터 receipt를 사용한다. HERO_TRAIN_DATASET은 정확한 선별 데이터 경로여야 한다.
max_steps는 추가 횟수가 아닌 총 목표이다. final을 다운로드해 재개할 때는 기존 best 보존을 위해
best_validation도 함께 받는다.5만 step 이후 연장은 scheduler/LR 변경을 명시적으로 검토해야 한다.

추가 보존 결정: 원시808 MCAP ZIP 한 벌은 재변환용으로 남기고 SHA256을 다시 확인한 뒤 압축 해제본만 정리한다.
W&B에서 본 학습270/50,000 step, loss0.9502, running 상태를 확인했다.
