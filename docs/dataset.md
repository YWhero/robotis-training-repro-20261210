# SH5 시연 데이터 구성

한 번에 한 손으로 시연하되 두 팔과 두 손의 상태·명령을 함께 기록한다. 정책이 반대쪽 손에 든 물품을 유지하면서 다음 파지를 수행할 수 있도록 현재 양손 상태를 입력한다.

## 에피소드와 분할

LeRobot v2.1 에피소드를 원본 단위로 먼저 나눈다. 같은 원본에서 만든 프레임이나 가공본이 학습과 검증 양쪽에 들어가지 않도록 한다. 목표 마스크는 학습 분할에서만 준비한다.

```text
vision/train/         # 1단계 VISION_DATA
action/train/         # 2단계 SH5_DATA/train
action/validation/    # 2단계 SH5_DATA/validation
```

각 디렉터리에 `meta/{info.json,episodes.jsonl,tasks.jsonl,modality.json,stats.json}`, 에피소드별 Parquet과 동영상이 필요하다. 파일 경로 패턴은 `info.json`에서 읽는다.

## 1단계 · 헤드 RGB와 목표 마스크

- `info.json`에 `robot_type`을 `ffw_sh5_rev1`로 설정하고 `mask_path`를 지정한다. `episodes.jsonl`의 `tasks`에는 해당 시연의 지시문을 기록한다.
- 각 헤드 RGB 프레임에서 **지정한 물품 한 개**를 표시한다. 마스크는 원본 영상과 같은 프레임 수와 해상도의 이진 배열(`uint8`, `T × H × W`)로 NPZ에 저장한다.
- `modality.json`의 `mask.cam_left_head`에 경로에 사용할 `original_key`와 NPZ 배열 이름 `array_key`를 지정한다. 예를 들어 `mask_path`가 `masks/{mask_key}/episode_{episode_index:06d}.npz`이면 `{mask_key}`에 `original_key`가 들어간다.
- 마스크 정렬을 검토한 다음 NPZ와 같은 이름의 JSON에 `approved`를 `true`로, `sha256`을 해당 NPZ의 SHA-256 해시로 기록한다. [입력 검사기](../vision_tuning/tools/check_training_inputs.py)는 검토 기록과 파일 일치 여부를 확인한다.

비전 입력의 헤드 영상 키는 `observation.images.rgb.cam_left_head`다. 상태와 명령은 모두 왼팔 7, 오른팔 7, 왼손 20, 오른손 20 순서로 정렬한다. 이 단계에서는 촉각 열의 형식을 확인하지만 Vision Tower 학습에는 헤드 영상과 지시문을 사용한다.

## 2단계 · 세 카메라와 양손 제어

| 항목 | 데이터 조건 |
|---|---|
| RGB | `cam_left_head`, `cam_left_wrist`, `cam_right_wrist` 순서로 3개 스트림을 사용한다. 타임스탬프를 기준으로 각 영상과 제어 기록을 30 Hz로 동기화한다. |
| 상태·명령 | 각각 54차원이다. 원본 배열의 그룹별 시작·끝 인덱스를 `meta/modality.json`에 기록한다. |
| 촉각 | `observation.tactile.left`와 `observation.tactile.right`에 손마다 45개 압력값을 기록한다. |
| 지시문 | Parquet의 `task_index`로 `tasks.jsonl`의 문장을 찾는다. 한 에피소드에서는 하나의 지시문을 유지한다. |
| TTG | 종료 지점까지 길이가 N인 시연의 `time_to_goal` 열에 `N-1, N-2, …, 0`을 프레임 단위로 기록한다. |

[행동 데이터 매핑 예](../action_training/configs/modality.json)에서 상태는 왼팔·왼손·오른팔·오른손 순서이고 명령은 왼팔·오른팔·왼손·오른손 순서다. 각 배열의 실제 순서에 맞춰 매핑해야 하므로 1단계의 메타데이터를 그대로 덮어쓰지 않는다.

[행동 입력 검사기](../action_training/scripts/check_data.py)는 각 분할의 지시문, 관절 채널, 영상 길이와 TTG를 확인한다. 동일 원본을 복제한 파일과 센서 간 시간 오차는 수집 기록으로 별도 확인한다.

[모델 구조](model_architecture.md) · [학습 실행](training.md)
