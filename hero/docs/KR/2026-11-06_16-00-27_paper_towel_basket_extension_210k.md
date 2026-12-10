# 바구니 키친타월 학습 목표 21만 step 연장

작성 2026-11-06_16-00-27 KST. 추가 구간은 현재 예약 상태이며 아직 시작 전입니다.

## 확인한 사실

- 사용자는 나머지 설정을 유지하고 학습 영향이 작도록 총210,000 optimizer steps로 연장을 요청했습니다. 확인 당시 기존 PID32954는 약145,170 step이었으며 원래150,000 목표로 계속 진행합니다. 실행 중인 학습/업로드/감시 프로세스는 중지하지 않았습니다.
- 기존 cosine LR은 이미0에 가까워졌습니다. 검증 action loss는3만 .072787,6만 .057277,9만 .052064,12만 .053770으로 최근 개선이 정체된 상태입니다. 연장으로 개선될지는 아직 확인되지 않았습니다.
- CPU 회귀 테스트3개(곡선 연속성/범위, optimizer 모멘트 복원, 추가 구간 체크포인트의 다음 LR 복원)와 업로드 회귀3개 통과. 실제 소스 패키지 생성, 재시도 체크섬 일치, 재개 안내 및 소스 포함 검증도 통과했습니다.
- tmux `extend210k` 창에 자동 연장 감독 프로세스를 등록했습니다. `progress` ETA는 지금부터21만 목표를 표시합니다. 원래 실행 recipe는15만 경계까지 그대로 둡니다.

## 결정

- 기존0~15만 학습과 최종 체크포인트를 보존합니다.15만 완전 저장·공개 업로드 검증·기존 프로세스의 자연 종료/정리를 기다린 뒤 정확한15만 체크포인트에서 model/optimizer 모멘트/scheduler step/RNG를 복원합니다.
- 추가6만 구간은 낮은 LR tail을 적용합니다.150000에서LR0을 유지하고1000 step 동안 cosine으로 천천히 상승해 action1e-6/vision1e-7(원래 최대LR의1%)에 도달한 뒤210000까지 cosine으로0으로 감쇠합니다. 경계와 연결 지점의 값/기울기가 연속입니다. 검증 정체와 현재 낮은LR을 고려한 보수적인 프로젝트 결정이며 최적 방식이라는 보장은 아닙니다.
- 배치32/누적1/workers0, 데이터/분할, 세 카메라, 오른팔+그리퍼 state/action8D, chunk24/15fps, vision 마지막4블록, LLM고정, 전처리/정규화 및 SF미적용은 유지합니다.18만/21만에서도 평가·완전 저장·공개 업로드합니다. 기존 원격 체크포인트와 검증 최상본은 유지합니다.
- 같은 [W&B](https://wandb.ai/youngwoong95-hanyang-university/hero-groot-paper-towel/runs/53ebfec511da)와 [HF 저장소](https://huggingface.co/Dongkkka/GR00T-N1.7-PaperTowelBasket-895-896-907-912-RightArm8-150k-20261105)를 사용합니다. 링크 호환을 위해 기존 경로/저장소 이름의150k는 유지하며, 연장 시작 후 recipe/model card가21만 목표를 표시합니다.
- 실행 루트 `/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace/checkpoints/taskset_895_896_907_912/2026-11-05_09-46-05_fulltask_right8_150k`. `extension_plan.json`에 코드SHA와 계획을 보존하고, 원래15만 단계 메타데이터는 `phases/initial_150k/`에 보존합니다. 학습 `train_210k.py`, 스케줄 `continuation_schedule.py`, 업로드 `publish_210k.py`, 감독 `extend_to_210k.py`입니다.
- 체크섬 재시도 수정은 기존 publisher가 자연 종료한 뒤 새 단계에서 적용합니다. 이전 자동 승인 거절을 우회해 실행 중 프로세스를 종료하지 않습니다.
- 여유 디스크는44GiB였습니다. 초기90GiB 시작 조건 대신 기존 저장 함수와 동일한32GiB reserve를 사용하고, 원격 검증 후 이전 로컬 파일을 정리해 best/latest를 유지합니다. 실제 학습 설정과 완전한 재개 payload는 유지하며 자원이 부족하면 다음 단계 시작을 기다립니다.

## 가정과 미해결 사항

- native iterable sampler가 재개 시 순서를 재시드하므로 bitwise/표본 순서 재현은 보장하지 않습니다. optimizer/scheduler/RNG/global step은 복원하며 `continuation_resume_audit.json`에서 확인한 후 uploader를 시작합니다.
-15만 경계 이후 실제GPU 재개와18만/21만 저장·업로드는 아직 미래 작업입니다. tmux 감독 프로세스가 자동 진행하며 실패 시 완전한 체크포인트를 보존합니다. ETA는 저장/업로드 대기를 모두 예측하지는 않습니다.
- 낮은 LR로 학습 변화 폭을 줄이지만 검증/실제 로봇 성능 향상을 보장하지 않습니다. 검증 최상본은 보존합니다.

근거: 실행 `validation_history.jsonl`, `extension_plan.json`, `extension_status.json`, [PyTorch LambdaLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LambdaLR.html), [cosine warm restart 논문](https://arxiv.org/abs/1608.03983). 복원 동작은 로컬 고정 버전 코드에서 직접 테스트했습니다.
