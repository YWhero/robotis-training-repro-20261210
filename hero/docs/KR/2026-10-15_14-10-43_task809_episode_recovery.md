# Task809 에피소드 복원

확인 시각: 2026-10-15T14:10:43+09:00 (한국 시간). 진행 중인50,000 step 학습과 prepared_validated 입력은 그대로 유지했다.

## 확인된 사실

- 삭제 기록에는 원래20번 삭제 후 원래21–99번을 수치 데이터20–98번으로 바꾼 이력이 있다.
- 영상0–19번은 같은 번호의 수치 데이터와 대응한다. 영상20–97번은 **네 카메라 모두** 수치 데이터21–98번의 길이와 정확히 일치한다. 삭제 경계 이후78개 연속 에피소드에서 같은 패턴이다.
- 영상98번은97번과 네 카메라 모두 바이트 단위로 동일하지만 수치 데이터97·98번은 서로 다르다. 현재 수치20번, 즉 원래 수집21번의 영상은 남은 ZIP에 없으며, 여분·동일 경로의 이전 ZIP 항목도 없다.
- 원본396개 영상을 모두 CPU에서 끝까지 디코딩했고 오류 없이15FPS를 확인했다. 오른쪽 손목 영상 움직임과 실제 오른팔 관절 속도의 상관도 중앙값은 수정 전0.5575, 수정 후0.7938이다.78개 중76개가 개선됐다. 비슷한 궤적2개에서는 잘못된 짝의 점수가 조금 높으므로, 상관도만으로 매핑을 결정하지 않았다.
- 번호 밀림 시작·끝 구간의 실제 release와 gripper 상태를 육안 대조했다. GR00T native 로더로98개 전체의 오른팔 state/action8차원과 빈 구간 없는 subtask 언어를 확인했고, 대표15개 카메라 스트림의 첫 프레임·단계 경계·마지막 프레임 로딩도 통과했다.

## 복원 결과와 결정

복원본: `hero/data/taskset_784_809/recovered_809`

**98개 에피소드 /23,101프레임 /392개 영상 /LeRobotv2.1 /15FPS**. 이전에 제외했던 구간에서78개를 추가 복원했다.

| 복원 번호 | 원본 Parquet 번호 | 원본 영상 번호 | 삭제 전 수집 번호 |
| --- | --- | --- | --- |
| 0–19 | 0–19 | 0–19 | 0–19 |
| 20–97 | 21–98 | 20–97 | 22–99 |

영상은 하드링크로 연결했다. 동작·상태 값, 타임스탬프, subtask 경계는 그대로 보존하고 Parquet의 에피소드/전역 인덱스, 인덱스 통계, frame_reuse 번호, 개수, 검수 번호, native subtask 메타데이터를 맞췄다. 기존 출처 기록은 `recovery/source_metadata`에 따로 보존했다. 원본22차원 수치 데이터는 보존되며 제공한 modality로 오른팔8차원과 세 카메라를 선택한다.

기존 raw 데이터와 현재 학습 입력은 수정하지 않았다. `meta/stats.json`은 복원된809 전체의 통계이므로, 다음 학습에서 다른 데이터와 구성할 때 에피소드 단위로 분할하고 학습 분할만으로 통계를 다시 계산해야 한다. 현재 실행 중인 학습에 복원본을 끼워 넣지는 않았다.

## 해석과 남은 한계

삭제 기록,78개 연속 네 카메라 길이 대응, 끝의 중복 영상, 동작 시점 검증이 일관된 복원 매핑을 지지한다. 원래 편집 도구의 정확한 버그를 재현한 것은 아니다. **누락된 현재20번/원래21번까지 복구하려면 편집 전 ZIP 또는 Task809 원본 MCAP이 필요하다.** 사용자가 삭제했던 원래20번은 되살리지 않았다.

## 재현

`hero`에서 `source site.sh` 후 실행한다.

```bash
nice -n 10 "$PYTHON_BIN" -B taskset_784_809/recover_809.py audit
nice -n 10 "$PYTHON_BIN" -B taskset_784_809/recover_809.py build
MPLCONFIGDIR="$HERO_ROOT/.cache/matplotlib" "$PYTHON_BIN" -B taskset_784_809/recover_809.py plot
```

`build`는 기존 복원본 덮어쓰기를 거부한다. 검사·생성 로그는 `taskset_784_809/recovery_809`에 있다. CPU만 사용했고 GPU 작업을 종료하거나 재시작하지 않았다.

일차 근거: [원래 삭제 기록](../../data/taskset_784_809/raw/809/meta/manual_review_episode_map.json), [전체 디코딩·해시·매핑 감사](../../taskset_784_809/recovery_809/audit.json), [복원 영수증과 native 검증](../../data/taskset_784_809/recovered_809/recovery_receipt.json), [복원 코드](../../taskset_784_809/recover_809.py), [GR00T native 언어·에피소드 로더](../../Isaac-GR00T/gr00t/data/dataset/lerobot_episode_loader.py).

![번호 수정 전후 동작 시점 비교](../../taskset_784_809/recovery_809/motion_alignment.png)

[대표 release 시점 영상 대조](../../taskset_784_809/recovery_809/alignment_inspection.jpg)
