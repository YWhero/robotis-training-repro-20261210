# 바구니 키친타월 GR00T N1.7 학습

작성 2026-11-05_09-59-02 KST. 진행 중인 학습 시작 기록입니다.

## 확인한 사실

- 요청한 MCAP 000895/000896/000907/000912는 각각 100개, 총 400개 원본 기록입니다. ZIP SHA-256, 원본 카메라 시각 및 수집 당시 손목 카메라 270도 회전 적용을 확인했습니다. 변환 단계의 추가 회전은 없습니다.
- LeRobot v2.1 / 15fps 단일 구성: 학습 360개·72,122프레임·24-step 시작점 63,842개, 검증 40개·7,892프레임·시작점 6,972개입니다. 원본 에피소드 단위로 데이터셋별 90/10 분할, 학습 파티션만으로 정규화했습니다. 중복 없음, 숫자/스키마/영상 프레임 수 및 대표 프레임 54개 디코딩 검증 통과.
- 전체 데이터에서 왼팔 7관절의 최대 상태 변동은 약 0.000083894rad입니다. 고정된 왼팔은 모델 state/action 양쪽에서 제외했습니다. 오른팔 7관절+그리퍼 8D만 사용합니다. 원본 22D Parquet의 8:16을 processor가 선택하며 head/lift/base도 제외합니다. 카메라 순서는 cam_left_head, cam_left_wrist, cam_right_wrist입니다.
- 모델과 저장 processor의 실제 horizon 모두 24입니다. 2-step 실제 저장, optimizer 복원 후 3-step 재개, 실제 3카메라로 유한한 [1,24,8] 액션 생성이 통과했습니다. 저장 함수의 범위 밖 args 참조를 제거했습니다.
- GPU B200 MIG 3g.90gb 89GiB, 컨테이너 RAM 한도 75GiB, CPU quota 3코어입니다. 기존 hero Python 3.10.20/Torch 2.7.1+cu128 환경을 사용했습니다. 다른 작업은 중지하지 않았습니다.
- 배치 4/8/16/32 실측 후 32를 선택했습니다. 유효 배치 32, 누적 1, workers 0, GPU reserved peak 45.12GiB입니다. 약 72.5 samples/s는 짧은 연산 구간 측정으로 전체 실행 ETA가 아닙니다.
- 본 학습 PID 32954는 NVIDIA 기본 모델에서 새로 시작했습니다. W&B 이메일 heroywkim@hanyang.ac.kr 확인 완료. [W&B](https://wandb.ai/youngwoong95-hanyang-university/hero-groot-paper-towel/runs/53ebfec511da), [공개 HF](https://huggingface.co/Dongkkka/GR00T-N1.7-PaperTowelBasket-895-896-907-912-RightArm8-150k-20261105). 초기 소스·설정 21개 파일 원격 해시 검증 완료.

## 결정과 재현 정보

- 전체 작업 문장 하나로 학습하며 subtask 분할/조건 입력은 없습니다. 오른손으로 바구니의 키친타월을 잡아 들고 유지한 채 후퇴하는 작업입니다.
- action/projector 및 vision 마지막 4블록+merger 학습, LLM 고정. LR action 1e-4/vision 1e-5, cosine, warmup 5%, state dropout 0.2, 이미지 256px/crop 0.95, BF16/TF32/fused AdamW. 목표 150,000 optimizer steps이며 spatial teacher는 추가하지 않습니다.
- 3/6/9/12/15만 step마다 모델·processor·통계·optimizer·scheduler·RNG·trainer state·데이터 계보·소스·환경·체크섬을 공개 업로드합니다. 원격 해시 검증 후 과거 로컬 체크포인트를 정리하며 최신 완전본과 검증 최상본은 보존합니다. 원본 및 준비 데이터는 로컬 유지. 시험 체크포인트와 중복 ZIP은 검사 후 정리했습니다.
- 실행 경로: `/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace/checkpoints/taskset_895_896_907_912/2026-11-05_09-46-05_fulltask_right8_150k`. 코드 및 상태 확인: `../taskset_895_896_907_912/`, `python3 hero/taskset_895_896_907_912/status.py`. tmux socket `hero/.tmux/pick_895_912.sock`, session `hero_pick_895_912`.
- 원본 소스 commit 626af89d3e914ec92eab5323e23b9ed44a7b26c8와 기존 수정 사항을 소스 패키지에 보존했습니다. 데이터 receipt SHA-256: c3c458a29677b74259236a121ba036e57789508481ff9d43be9ea56ec78abe17.

## 가정과 미해결 사항

- 추론 때도 같은 왼팔 고정 자세를 유지해야 합니다. 손목 원시 카메라는 수집과 동일한 270도 회전을 한 번 적용하고, 이미 회전된 영상에는 중복 적용하지 않습니다. 실제 로봇 종료/실행 길이/watchdog는 별도 런타임 결정입니다.
- optimizer/scheduler/RNG/global step은 복원하지만 native iterable sampler는 재개 시 순서를 재시드하므로 bitwise 재현은 보장하지 않습니다. 준비 데이터와 과거 최상 체크포인트도 함께 복원해야 합니다.
- 학습과 3만 단위 체크포인트 업로드는 아직 진행 중이며 실제 로봇 성공률은 측정하지 않았습니다.
- 업로드 재시도 시 SHA256SUMS 자체를 목록에서 제외하는 수정본 publish_v2.py/monitor_v2.py를 작성·테스트했습니다. 자동 승인 검토가 실행 중 업로드/감시 프로세스 교체를 별도 승인 없는 운영 변경으로 거부하여 사용자 승인을 요청했습니다. 학습은 영향을 받지 않고 진행 중입니다.

근거: [NVIDIA GR00T](https://github.com/NVIDIA/Isaac-GR00T), [기본 모델](https://huggingface.co/nvidia/GR00T-N1.7-3B), 로컬 Cyclo robot YAML, 데이터 receipt와 실행 recipe/contract.
