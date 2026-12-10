# 키친타월 홀더 25k 학습 준비 및 letterbox 비활성화

ROBOTIS LeRobot v2.1 아카이브 다섯 개를 내려받고 SHA-256을 검증했다. 모두 SG2rev1 15 Hz이며 Cyclo YAML과 일치하는 카메라 4개와 상태·액션 각 22차원 순서를 확인했다. 이 배포본에는 원본 ROS bag 토픽 인덱스나 보조 스트림이 없어 원본 기록의 보조 토픽 존재 여부는 확인할 수 없다.

| Task | 에피소드 | 프레임 | 카메라 MP4 |
|---|---:|---:|---:|
| 784 | 100 | 21,505 | 400 |
| 786 | 100 | 20,518 | 400 |
| 789 | 100 | 22,283 | 400 |
| 875 | 100 | 19,003 | 400 |
| 876 | 100 | 18,011 | 400 |

모든 원본 에피소드를 통째로 유지하며 전체 작업 지시문 하나를 사용한다. 시드와 소스별 분할을 고정해 학습 450개, 검증 50개로 구성했다. 3뷰는 하드링크했고 정규화는 학습분만 사용했다. 원본 연결 전 시간 간격을 알 수 없는 접합부를 넘는 24스텝 창만 제외했다. 유효 후보는 학습 60,047개, 검증 6,833개다.

격리한 processor 패치가 letter_box_transform=false를 적용한다. 패딩 없이 각 뷰를 256×256으로 직접 리사이즈한 후 기존 0.95 crop과 resize를 적용한다. 비정사각형 영상의 종횡비가 바뀐다. 저장·재로드한 processor와 실제 3뷰 검증 창 15개로 CPU 전처리를 확인했다. 기존 실행의 런타임은 수정하지 않았다.

NVIDIA GR00T N1.7 기본 가중치에서 비전·언어를 고정한다. 카메라 3뷰, 오른팔·그리퍼 절대 액션 8차원, chunk 24, 배치 128, AdamW 1e-4, cosine, warmup 5%, BF16/TF32, 25,000스텝을 설정했다. 검증은 2,000스텝마다 및 최종 스텝이다. 종료 후 validation best와 final만 업로드하며 원격 리비전의 파일별 검증 후 로컬 모델과 optimizer 파일을 정리한다. 공개 체크포인트에 전처리 패치를 포함한다. Dongkkka와 youngwoong W&B 인증을 읽기 전용으로 확인했다.

hero_holder_25k tmux 세션은 승인 대기 중이다. GPU 학습과 업로드는 시작하지 않았다.

[실행 계획](../../groot_workspace/checkpoints/taskset_784_786_789_875_876/holder_3view_b128_25k_no_letterbox_20261210/launch_plan.json) · [CPU 검사](../../data/taskset_784_786_789_875_876/preflight.json) · [전처리 패치](../../taskset_784_786_789_875_876/letterbox_off.patch) · [SG2rev1 토픽 계약](../../../cyclo_intelligence/shared/shared/robot_configs/ffw_sg2_rev1_config.yaml)


## 승인 후 학습 시작

사용자가 위 실행 계획을 승인했다. 첫 시작은 고정된 Cosmos 모델 캐시에 가중치가 없어 optimizer step 전에 종료됐다. 동일한 NVIDIA 리비전과 SHA-256의 파일을 복원했고 첫 실행의 기록을 보존했다. 재실행에서 격리한 no-letterbox processor, action 기울기, vision 고정을 확인했다. 실효 배치 128로 30스텝까지 확인했다. tmux는 기존 진행 기록의 실제 경과 시간으로 ETA를 계산한다.

[W&B 실행](https://wandb.ai/youngwoong95-hanyang-university/hero-groot-paper-towel/runs/62baf9751d5b) · [시작 확인 기록](../../groot_workspace/checkpoints/taskset_784_786_789_875_876/holder_3view_b128_25k_no_letterbox_20261210/startup_verified.json)
