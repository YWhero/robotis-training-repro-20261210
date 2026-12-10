# Task 786/790/864/866 GR00T N1.7 + Spatial Forcing 학습 시작

## 확인한 사실

- 현재 환경은 호스트명 `Robotis`, 기존 hero 컨테이너의 Docker cgroup `533924da83fd4ea2cbaec5472f7ef04f5a42dc9afb59b331c10f18f85c2df828`입니다. 실행 스크립트는 이 식별자가 아니면 중단하므로 `robotis-container2`에서 변환·학습하지 않습니다.
- GPU는 B200 `4g.90gb` MIG 1개(실사용 가능 메모리 약 89.0GiB, 72 SM), 컨테이너 한도는 RAM 100GiB와 CPU 4코어입니다. 별도의 기존 Python 프로세스가 MIG 약 2.4GiB를 사용 중이며 건드리지 않았습니다.
- SHA-256 검증된 R2 아카이브 네 개의 원본은 407개 MCAP episode입니다. LeRobot v2.1·15Hz로 변환한 405개는 786=100, 790=99, 864=99, 866=107입니다. 누락·결손이 있는 864/30과 866/67은 변환에서 제외했습니다.
- 시간 간격 이상이 있는 786/25와 790/50, 790/74, 790/75는 학습 입력에서 제외했습니다. 동일한 수치/영상 지문을 가진 중복은 없었습니다. 원본 episode 단위 분할은 train 360개(75,644프레임), validation 41개(8,656프레임)입니다. 24-step 창이 원본 subtask 구간을 넘지 않는 시작점은 train 50,820개, validation 5,829개입니다. 스키마, 유한한 수치값, timestamp, 분할 중복 없음, 대표 영상 72프레임의 디코딩을 확인했습니다. 영수증과 결과는 `../data/taskset_786_790_864_866/prepared/{receipt.json,validation.json}`입니다.
- 카메라 입력 순서는 `cam_left_head`, `cam_left_wrist`, `cam_right_wrist`입니다. 오른팔 7관절+오른손 그리퍼의 8D absolute state/action을 사용합니다. 고정된 왼팔 7관절의 데이터 내 변화는 최대 약 0.000048rad여서 왼팔 state/action을 제외했습니다.
- microbatch 2로 2-step smoke test를 수행했습니다. action/SF loss가 유한했고 SF loss에서 학습 가능한 Qwen 시각 merger까지 비영 gradient(노름 0.00892)가 전달됐으며 VGGT teacher gradient는 없었습니다. GPU peak reserved는 37.94GiB였습니다. checkpoint의 optimizer/scheduler/RNG/projector 저장과 2→3-step 재개도 통과했습니다. 재개 검증 후 임시 smoke 가중치는 삭제하고 로그 및 JSON 증거는 남겼습니다.
- 전체 50,000 optimizer-step 학습은 2026-10-29 KST에 tmux에서 시작했습니다. 실행 루트는 `../groot_workspace/checkpoints/taskset_786_790_864_866/2026-10-29_13-49-38_sf50k/`, W&B는 https://wandb.ai/donggunkim-kyung-hee-university/hero-groot-paper-towel/runs/b788c333e92b 입니다. 이 문서 작성 시점에는 학습 중이고 첫 1,000-step checkpoint는 아직 생성되지 않았습니다. 별도 감시 프로세스가 이를 검증하면 `first_checkpoint_verified.json`을 기록합니다.

## 설정과 판단

로컬 NVIDIA GR00T N1.7 base와 hero 내 수정사항을 사용했고 원본 Git commit은 `626af89d3e914ec92eab5323e23b9ed44a7b26c8`입니다. microbatch 2, 누적 16회(effective batch 32), BF16, horizon 24, action 출력 15Hz, 50,000회 optimizer update, action LR 1e-4, 시각 tail LR 1e-5, 시각 블록 20–23과 merger 학습, LLM 동결, 5% warmup+cosine, 1,000 step마다 고정 validation과 저장입니다. best는 SF 보조 손실이 아닌 validation action flow loss로 선택합니다.

SF는 동결된 공식 `facebook/VGGT-1B` aggregator에 같은 증강 결과의 세 카메라 영상을 224px로 넣어 공간 패치를 얻습니다. 각 카메라의 패치를 Qwen 이미지 토큰 격자로 보간하고 2D 위치 임베딩을 더합니다. Qwen decoder layer 11의 중간 이미지 토큰을 MLP로 VGGT 2048D 특징에 투영해 cosine loss로 정렬합니다. SF 가중치 0.1은 2,000 step 동안 선형으로 증가합니다. 동결 LLM을 거쳐 시각 tail로 gradient가 전달되며, VGGT와 투영 MLP는 추론에 필요하지 않습니다. MLP는 학습 재개를 위해 별도 저장합니다. 근거는 [SF 논문](https://arxiv.org/abs/2510.12276)과 [공식 구현](https://github.com/OpenHelix-Team/Spatial-Forcing)이며 GR00T의 Qwen 토큰 및 action flow loss에 맞게 적용했습니다.

세 subtask 지시문을 별도로 조건화합니다. 배포 시 현재 subtask를 외부 감독자가 선택해야 하며 phase classifier는 학습하지 않습니다. 선택된 24-step 창은 전부 원본 구간 내부이므로 데이터 로더의 언어 half-horizon overlap이 구간 경계의 잘못된 타깃을 만들지 않습니다.

## 운영 및 아직 확인되지 않은 결과

접속: `tmux -S /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/.tmux/sf_786_866.sock attach -t hero_sf_786_866`. 창 2는 파이프라인, 창 3은 첫 checkpoint 검증입니다. 전체 학습 로그는 `../groot_workspace/checkpoints/taskset_786_790_864_866/2026-10-29_13-49-38_sf50k/training.log`입니다. 50,000 step 완료 후 파이프라인이 public `Dongkkka/GR00T-N1.7-PaperTowel-786-790-864-866-SF-50k-20261029`에 final/best 및 재개 구성요소를 업로드하고 원격 해시를 검증한 뒤, 이 작업의 중복 ZIP·업로드 임시 폴더·구형 checkpoint만 정리합니다. 원본 MCAP, 파생 데이터, final/best 로컬 가중치, 로그, 다른 작업 및 기존 GPU 프로세스는 보존합니다.

이 문서 작성 시점에 첫 정규 checkpoint, 50k 완료, 공개 업로드, 업로드 후 정리는 아직 확인되지 않았습니다. validation loss만으로 실물 로봇 성공률이나 홀더 위치 변화에 대한 일반화를 판단할 수 없으며 별도 안전한 로봇 실험이 필요합니다.
