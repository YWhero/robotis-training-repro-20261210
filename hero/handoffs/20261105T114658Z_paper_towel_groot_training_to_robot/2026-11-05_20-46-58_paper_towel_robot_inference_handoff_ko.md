# 로봇 Codex 전달문 — Paper Towel GR00T N1.7 추론

Handoff ID: `20261105T114658Z_paper_towel_groot_training_to_robot`  
생산자: 학습 서버 `robotis-container`, `hero` 워크스페이스  
소비자: 실제 추론을 수행할 AI Worker 로봇의 Codex  
상태: 로봇 측 확인·수신 확인 전. 이 전달문은 모델 준비와 **비구동 검증**을 위한 것이며, 실구동 승인은 포함하지 않는다.

## 로봇 Codex에게 요청

두 모델을 각기 다른 작업용으로 **고정 리비전의 새 staging 경로**에 받아 검증해 주세요. 현재 로봇의 하드웨어 개정, Cyclo 코드/이미지, 활성 robot YAML, 카메라 방향과 해상도, 캘리브레이션, 관절 단위·제한, 제어 주기, 안전 설정을 로봇에서 직접 확인하세요. 서버에서 확인한 SG2 설정은 참고 증거이지 로봇의 현재 상태를 증명하지 않습니다. 모델과 로봇 계약이 맞지 않으면 제어 명령을 내리지 말고 차이를 보고해 주세요. 다운로드한 일부 파일을 기존 정상 모델 디렉터리에 합치지 마세요.

| 작업 | Hugging Face 공개 저장소와 고정 revision | 우선 비교 후보 | 정확한 전체 작업 instruction |
| --- | --- | --- | --- |
| 키친타월 롤을 홀더에 끼우기 | `Dongkkka/GR00T-N1.7-PaperTowel-786-790-864-866-Unified-SF-100k-20261029` @ `b3d4be9f39a6a3cdd344e923d61c0d380baed104` | `best_validation/` = 44,000 step, `final/` = 100,000 step | `Insert the paper towel roll onto the holder spindle in one smooth attempt, release it, wait until it settles, and retreat the right arm safely.` |
| 빈 키친타월 심을 홀더에서 빼기 | `Dongkkka/GR00T-N1.7-EmptyPaperTowel-Core-787-788-799-803-TwoView-100k-20261029` @ `059f8bede322623f143dff20ab569996081eb32d` | `best_validation/` = 67,000 step, `final/` = 100,000 step | `Remove the empty paper towel core from the holder and keep holding it.` |

두 저장소에 `step_20000/`, `step_40000/`, `step_60000/`, `step_100000/`, `final/`, `best_validation/`가 공개로 존재합니다. 업로드 때 원격 크기와 LFS SHA-256/Git blob ID를 확인했습니다. 고정 revision의 `SHA256SUMS.json` 자체 SHA-256은 순서대로 `bc8e99557f8299b08fc85ac6aa9acca93662d6bfd631913d4cd1675d77bc03d8`, `317252ec9dee2a583b0e658f3c5f53dd04281a032a39405d174a18cd02c70d5f`입니다. **저장소 루트가 아닌 후보의 `best_validation/` 또는 `final/` 디렉터리**를 모델 로딩 경로로 지정하세요. Best는 고정 검증 action loss 최소 모델일 뿐 실기 성공률 우위가 입증된 것은 아니므로 final과 비구동 비교하세요. 작업 선택은 명시적으로 하고 두 모델의 연속 자동 실행을 이 문서만으로 활성화하지 마세요.

전체 저장소를 내려받으면 불필요한 마일스톤까지 복제됩니다. `huggingface_hub.snapshot_download(repo_id=..., revision=..., allow_patterns=["README.md", "SHA256SUMS.json", "best_validation/*", "final/*"], local_dir=새_staging_경로)`처럼 필요한 후보만 선택하세요. 로봇 저장 공간이 부족하면 한 후보씩 별도 staging 경로에 받으세요. `SHA256SUMS.json`의 각 선택된 파일에 대해 상대경로, 바이트 크기, SHA-256을 검증한 뒤 새 경로를 확정하고, 로봇의 기존 정상 체크포인트는 보존하세요. `optimizer.pt` 등은 추론 로더가 사용하지 않더라도 공개 전체 체크포인트에 보존돼 있습니다. 로봇에서 추론 파일만 선택적으로 가져오려면 `config.json`, safetensors 3개와 index, `processor_config.json`, `statistics.json`, `embodiment_id.json`, `inference_contract.json`을 빠짐없이 함께 가져와 각각의 해시를 검증하세요. 공식 Cosmos-Reason2-2B 토크나이저/이미지 프로세서 자산이 로봇 런타임에 필요한지도 확인하세요.

## 공통 추론 계약 — 서버 산출물에서 검증됨

- 기반 모델: NVIDIA GR00T N1.7-3B. `robot_type=ffw_sg2_rev1`, `embodiment_tag=new_embodiment`(저장된 ID 10). 두 모델 모두 **subtask별 prompt가 아닌 하나의 전체 작업 instruction**을 에피소드 전체에 사용했습니다. 추론 중에는 위 문장을 정확히 `language.task`에 넣으세요.
- 이미지: 현재 시각 한 프레임씩, 카메라별 RGB `uint8` 배열 `(B=1,T=1,H,W,C=3)`. 롤 배치 모델 순서: `cam_left_head`, `cam_left_wrist`, `cam_right_wrist`. 빈 심 제거 모델 순서: `cam_left_head`, `cam_right_wrist`. `cam_right_head`는 어느 모델에도 입력하지 않습니다. 후자는 왼손 손목 영상도 사용하지 않습니다.
- 상태: `state.arm_right`만 `float32 (1,1,8)`; 오른팔 관절 1–7 다음 오른쪽 그리퍼. 왼팔 상태는 입력하지 않습니다. 왼팔은 수집 당시처럼 별도 로봇 제어기로 고정 pose를 유지해야 하며, 특히 3카메라 모델에서는 왼손목 카메라 시점도 그 pose에 의존합니다.
- action: `action.arm_right`만 사용. 저장된 processor가 정규화 해제한 결과는 `float32 (1,24,8)`의 **절대** 관절/그리퍼 목표입니다. 순서는 `arm_r_joint1` … `arm_r_joint7`, `gripper_r_joint1`입니다. 목표 주기는 15 Hz(약 66.7 ms/step), 한 예측의 최대 길이는 24 step(1.6 s)입니다. 출력에 별도의 delta 적분·수동 재정규화·임의 joint 재배열을 하지 마세요.
- `config.json`의 `action_horizon=40`, `max_action_dim=132`는 모델 내부 패딩 최대치입니다. 실제 `new_embodiment` 모달리티와 processor는 **24×8**을 잘라 복원합니다. 저장된 `processor_config.json`, `statistics.json`, `embodiment_id.json`, `config.json`을 후보 디렉터리에서 함께 로드하세요. 이미지 256px 처리와 crop도 저장된 processor에 맡기고 이중 전처리를 피하세요.
- 홀더 배치 모델의 Spatial Forcing VGGT teacher와 projector는 **학습 전용**입니다. 로봇 추론에서 VGGT 가중치나 `sf_projector.pt`를 로드할 필요가 없습니다. 빈 심 제거 모델에는 SF가 적용되지 않았습니다.

서버에서 읽은 Cyclo `ffw_sg2_rev1_config.yaml`은 `cam_left_head`에 `/zed/zed_node/left/image_rect_color/compressed`, `cam_left_wrist`에 `/camera_left/camera_left/color/image_rect_raw/compressed`, `cam_right_wrist`에 `/camera_right/camera_right/color/image_rect_raw/compressed`를 지정합니다. 양쪽 손목 카메라에 `rotation_deg: 270`이 있고 head에는 회전 지정이 없습니다. 로봇 코드가 이 회전을 적용하는지, 영상이 이미 회전된 상태인지 확인해 **한 번만** 적용하세요. 서버 YAML의 오른팔 상태 소스는 `/joint_states`, action 목적지는 `/leader/joint_trajectory_command_broadcaster_right/joint_trajectory`입니다. YAML SHA-256은 `a658a870fec8cc3fd4fa3a251203f1dd40148c77084b8387d266be02aa70deaa`, 서버 Cyclo commit은 `d0ac911c0dd555665b2334aca7b9c4d61f3ce45d`입니다. 실제 로봇의 활성 설정을 우선합니다.

훈련 측 Isaac-GR00T commit은 `626af89d3e914ec92eab5323e23b9ed44a7b26c8`; 서버에서 관찰한 Cyclo 정책 submodule commit은 `56a695669260908f116bf88a8c8843d07bd7bae6`으로 서로 다릅니다. 로봇의 실제 소스/이미지 버전을 조사하고 `Gr00tPolicy`가 후보 디렉터리의 저장된 processor·통계를 정확히 읽는지 확인하세요. Cyclo 소스의 `scripts/smoke_groot_n17.py --model-path <새 staging/후보> --embodiment-tag new_embodiment --robot-type ffw_sg2_rev1 --synthetic-inference`는 비구동 로딩·형상 점검의 출발점입니다. 설치 경로와 Python 환경은 로봇에서 확인하세요.

## 로봇 측 완료 기준 및 미해결 항목

1. 실제 로봇 개정과 활성 YAML·카메라·관절·제어 주기를 대조합니다. SG2 Rev1이 아니거나 단위/그리퍼 convention이 다르면 바로 불일치를 보고합니다. 단위와 한계값은 서버 체크포인트만으로 확정할 수 없습니다.
2. 각 후보 패키지의 해시를 검증하고 **실제 Cyclo가 마운트할 정확한 디렉터리**에서 모델+processor+통계를 로드합니다. 정책 입력 key/순서와 로봇 camera/state mapping을 확인하고, 실제 녹화/라이브 관측으로 색상·좌우·손목 회전·신선도를 확인합니다.
3. 먼저 **명령을 발행하지 않는** offline replay 또는 synthetic inference로 각 작업의 `arm_right` 출력 `(1,24,8)`과 유한성, 단위, 실제 joint 한계, 연속성을 확인합니다. `best_validation`과 `final`을 별도로 비교하고 기록합니다. 검증 loss(SF 44k: 0.03760, Core 67k: 0.04379)는 다른 작업 간 비교 지표가 아니며 실기 성공률도 아닙니다.
4. Shadow/저속 실험에 앞서 실제 추론 지연과 15Hz 명령 버퍼를 측정해 **24개 중 몇 step을 실행할지** 정합니다. 24개를 무조건 한 번에 open-loop 실행하지 마세요. 전체 chunk의 범위·연속성·신선도·유한성 중 하나라도 실패하면 chunk 전체를 거부하고 hold/stop 하세요. 베이스는 해당 데이터에 포함되지 않았으므로 비활성화하고, 왼팔 고정은 독립적으로 유지하세요.
5. Powered rollout은 이 handoff로 승인되지 않습니다. 로봇 측 E-stop, 안전 경계, 사람 격리, watchdog, 종료 조건, 실패 시 정지와 rollback을 확인하고 운영자 승인 후 별도 단계로 진행합니다. 생산자에게 사용한 repo revision/파일 해시, 로봇 소스·설정, 검증 로그, 미해결 차이를 포함한 수신 확인을 돌려주세요.

검증 근거: 두 공개 저장소의 고정 revision `README.md`, `SHA256SUMS.json`, `final/inference_contract.json`, `final/processor_config.json`, `final/statistics.json`, `training_complete.json`; 서버의 `taskset_786_790_864_866_unified/modality.py`, `taskset_787_788_799_803/modality.py`, 위 Cyclo YAML/런타임 소스. 대응하는 기계 판독용 기록은 이 디렉터리의 `manifest.json`입니다.
