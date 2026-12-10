# 실제 v2.1 원본 복원 및 홀더 위치 일반화 비교

> 후속 구현: [학습 비교와 실행 안내](2026-10-06_14-17-26_holder_adaptation_experiments.md).
> 두 모델의 실패 관찰을 바탕으로 별도 학습/검증 입력과 네 프로필을 준비했다.
> 아래는 원본 비교 시점의 기록이다.

2026-10-06 KST. 사용자 제공 두 ZIP을 내려받아 실제 과거 입력을 복원하고 CPU로
검증했다. 파일과 커스텀 작업은 모두 `hero` 안에서 수행했다. 학습, 학습된
체크포인트 추론, 로봇 접속, 공유 환경 변경이나 기존 작업 중지는 수행하지 않았다.
이 문서는 이전 공개 v3 샘플 분석에서 미확인이었던 실제 원본 비교를 보완한다.

## 확인된 데이터와 복원 결과

| 항목 | 726–729 | 730/732/733 |
| --- | --- | --- |
| 제공된 원본 형식 | LeRobot v2.1, 15 FPS | 동일 |
| 원본 에피소드 / 프레임 | 387 / 82,014 | 323 / 59,834 |
| 기존 recipe 학습 입력 | 필터 후 384 / 81,349 | 원본 323 / 59,834 |
| 원본 Task별 수 | 726:96, 727:95, 728:97, 729:99 | 730:103, 732:102, 733:118 |
| 원시 state / action | 각각 22차원 | 동일 |
| 실제 선택 state / action | 양팔+그리퍼 16 / 오른팔+그리퍼 8차원 | 동일 |
| 명시된 목표 | 구멍과 축 정렬 → **삽입** → 열기·안착 대기 → 후퇴 | 축 위 **3–5cm**, 접촉 없이 정렬 → 열어 자연 낙하·안착 → 후퇴 |
| subtask 학습 라벨 | 에피소드 전체에 한 instruction | 동일 |

원본에는 네 카메라가 있고 학습은 left head, left wrist, right wrist 세 개를
사용한다. 모든 에피소드의 수치 유한성, 차원, 인덱스, 길이, 1/15초 타임스탬프
간격과 annotation 구간을 검사했고 오류가 없었다. 네 카메라의 파일 존재를
확인했으며 전체 초기 헤드 프레임 710개와 대표/제외 에피소드 17개의 시간별
85프레임을 실제 디코딩했다. 전체 영상의 모든 프레임을 검수한 것은 아니다.

**서로 다른 두 release 동작을 같은 task 문구로 무조건 병합하면 안 된다.**
730의 3–5cm는 instruction에 쓰인 목표이며, 모든 시연이 그 높이를 정확히
지켰다는 실측 결과가 아니다. 접촉·높이는 보정된 공간 측정으로 별도 확인해야 한다.
annotation의 일부 skill 구간과 별개로 실제 학습 subtask는 단계별로 분리돼 있지 않다.

원본은 `hero/data/paper_towel_v21/original_726_729`,
`original_730_732_733`에 보존했다. 다음 기본 프로필 경로에 준비했다.

```text
hero/groot_workspace/datasets/groot_paper_towel_roll_726_729/after_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot_right_arm_filtered
hero/groot_workspace/datasets/Task_000730_000732_000733_Place_PaperTowelRoll_On_Holder_lerobot
```

미디어는 hardlink로 연결해 중복을 줄였다. 730 수치 파일도 원본과 hardlink이고,
변경 가능한 metadata/annotation은 별도 사본이다. 원본 및 연결된 payload는 수정하지
않아야 한다. 기존 준비 도구로 modality, subtask, statistics/relative_statistics를
생성했고 **native LeRobotEpisodeLoader가 각각 384/323개와 instruction을 읽는 검증에
통과했다.** GPU batch 용량이나 실제 학습 동작 검증까지 완료한 것은 아니다.
`right_arm_726`, `right_arm_730` 프로필의 dry-run도 통과했다. 로그와
`prepared_profile_validation.json`은 `hero/logs/dataset_restore/`에 있다.

## 과거 학습 입력과의 일치 수준

726의 저장된 역사 manifest 2,318개 항목과 비교해 누락은 없었다.

- 영상 1,536개와 annotation 384개는 모두 과거 SHA-256과 일치한다.
- 필터된 Parquet 384개는 제공 원본에 episode/global index 재매핑을 적용한
  table과 모두 일치한다. 스키마 metadata도 포함하며 총 81,349프레임이다.
- **과거 Parquet의 직렬화 바이트 SHA-256은 모두 다르다.** 과거 파일 자체는
  없어서 그 차이의 원인을 확정할 수 없다. 현재 Arrow 버전/쓰기 경로가
  다를 수 있으나 이것만이 원인이라고 단정하지 않는다.
- README, frame_reuse.parquet, 두 필터 보고서도 바이트가 다르다. 경로를
  변경해 재생성한 입력이지 과거 파일 전체의 바이트 복제본은 아니다.
- 두 입력 모두 float32로 재계산한 state/action min/max/mean/std/q01/q99가
  저장된 과거 정규화 통계와 절대 오차 1e-7 이내로 일치한다.

저장 통계와 processor/config 소파일은 과거 다운로드 manifest에 적힌 모델
고정 revision에서 확보했고 해당 소파일 SHA-256도 검증했다. 커스텀 학습 모델
가중치와 optimizer는 아직 내려받지 않았다. ZIP CRC와 추출 파일 SHA-256
receipt는 `hero/logs/dataset_restore/`에 있다. 서명 URL의 query는 보관하지 않았다.

## 학습 설정 재확인과 이전 분석 정정

공통 recipe는 base GR00T N1.7, vision/LLM 고정, projector/action head/VL norm
학습, 유효 batch96, AdamW LR1e-4/cosine/warmup5%/WD1e-5, state dropout0.1이다.
action은 오른팔 절대 관절 목표이며 horizon24, 모델 패딩40×132이다.
`use_relative_action=true`도 ABSOLUTE group을 홀더 기준 행동으로 바꾸지 않는다.
726은 베이스에서 다시 시작한 복구 4,000 step, 730은 20,000 step 완료가 확인된다.
별도 위치 검증셋이나 학습 중 eval은 없었다. loss 차이를 성능 차이로 해석하면 안 된다.

**이전 문서의 “색 증강 없음”, “crop230/256” 결론을 정정한다.** 실제 저장된
processor는 아래 값을 가진다.

| 실제 저장값 | 두 모델 |
| --- | --- |
| image_target_size / shortest_image_edge | 256×256 / 256 |
| image_crop_size / crop_fraction | 230×230 / **0.95** |
| color_jitter | brightness0.3, contrast0.4, saturation0.5, hue0.08 |
| rotation / state dropout | 0 / 0.1 |

Albumentations 경로는 crop_fraction이 있으면 230/256 대신 0.95를 사용한다.
실제 영상에 저장된 평가 transform을 적용해 1280×720 → 256×256을 확인했다.
letterbox가 포함되어 얇은 축 끝을 표현하는 픽셀이 적다. 이것은 해상도 문제를
검토할 이유이지만 실패 원인 확정은 아니다. 평가 비교 이미지에는 학습용
무작위 색 증강을 적용하지 않았다.

`Gr00tN1d7Processor.from_pretrained`는 whitelist의 non-None 값만 override한다.
image_target_size, image_crop_size, shortest_image_edge, crop_fraction은 이
목록에 없다. 그러므로 conf/wrapper 수치만 바꾸는 해상도 실험은 적용되지 않을
수 있다. 명시적으로 설정을 전달하는 수정과 실제 tensor 크기/저장 processor
assertion이 필요하다. 기존 동작은 이번 조사에서 변경하지 않았다.

근거: `hero/Isaac-GR00T/gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py`,
`image_augmentations.py`, 실험의 `historical_metadata/`와 `actual_preprocessing.json`.

## 홀더 위치 및 제외 시연의 직접 비교

모든 초기 헤드 영상을 640×360으로 읽어 축 끝과 테이블 구멍의 영상 좌표를
추정했다. 단순 색/형상 검사이며 일부 대표·극단값의 영상을 검토했다. 네 개의
오검출을 수동 제외한 **685/710개**만 통계에 썼다. 685개 모두를 수동 정답
라벨로 검증한 것은 아니고, 검출 실패/가림 구간도 있으므로 분포에 편향이 가능하다.

| Task | 원본 수 | 사용 가능 proxy | 좌우 범위(px) | 위아래 범위(px) |
| --- | ---: | ---: | ---: | ---: |
| 726 | 96 | 96 | 10.2 | 21.1 |
| 727 | 95 | 91 | 67.6 | 46.4 |
| 728 | 97 | 97 | 35.9 | 11.2 |
| 729 | 99 | 94 | 31.8 | 25.4 |
| 730 | 103 | 103 | **5.4** | 12.1 |
| 732 | 102 | 102 | 27.1 | 6.4 |
| 733 | 118 | 102 | 39.8 | 41.3 |

홀더는 모든 시연에서 완전히 같은 위치가 아니다. 여러 배치에 군집되어 있고,
카메라/테이블 배치 변화도 동반한다. 테이블 구멍 기준 좌표도 산출했지만 그것은
2D 보정 proxy이며 3D pose나 실제 cm 이동을 의미하지 않는다. Task730의 5.4px
좌우 범위는 256 폭으로 단순 비례하면 약 2.2px 규모다. 이를 물리적 이동 거리나
정확한 모델 특징 차이로 해석하지 않는다.

초기 오른팔 state 관절1–6 범위는 726–729에서 0.00024rad 미만,
730/732/733에서 0.0031rad 미만으로 거의 반복된다. 따라서 목표 위치와 독립적인
상태/궤적 단서 부족을 조사할 이유는 있지만, 학습 모델이 실제 상태만 사용한다는
증거는 아니다. 후자 데이터의 왼팔은 일부 에피소드에서 배치가 달라 별도 상태
조건도 함께 검토할 가치가 있다.

기존 726 필터 제외는 다음 **3개**이며 과거 384개를 그대로 재현했다.

| 병합 ep / source | 이유 | 샘플 영상에서 확인한 내용 |
| --- | --- | --- |
| 117 / Task727 ep21 | release 명령 범위 없음 | 롤을 계속 잡고 있음 |
| 136 / Task727 ep40 | release 명령 범위 없음 | 롤을 계속 잡고 있음 |
| 274 / Task729 ep84 | 수동 geometry outlier, score6.464 | 홀더에 롤이 안착하는 장면이 보임 |

274는 자동 threshold6.5 미만이지만 수동 제외 목록에 포함됐다. 관절 궤적
이상치가 실패 시연이라는 보장은 없으므로 재검토 후보이다. 다만 홀더 위치는
일반 Task729 군집 안에 가깝다. **필터가 드문 홀더 위치를 제거해 현재 문제가
생겼다는 가설은 이번 데이터에서 뒷받침되지 않았다.** 이 한 시연을 자동으로
복구해 기존 학습 입력을 바꾸지는 않았다.

## 수정 방향과 비교 실험

**우선순위는 목표 위치의 시각적 반영을 확인하고, 목표 변화가 독립적인 시연과
검증셋을 만드는 것이다.** 모든 위치가 고정이거나 색 증강이 빠졌다는 설명은
원본 증거에 맞지 않는다.

1. **배포 모델과 비구동 추론 확인.** 카메라 갱신/순서/전처리와 모델 ID를
   확인한다. state, instruction, roll 자세와 diffusion seed를 통제하고
   홀더만 이동한 실제 이미지에서 접근/release 예측이 바뀌는지 여러 조건에서
   비교한다. 출력이 달라져도 실제 경로가 같으면 실행 buffer/window 쪽을
   조사한다. 현재 가중치가 없으므로 이 검사는 미실행이다.
2. **두 작업 목표를 분리.** 삽입형과 낙하형은 별도 instruction/프로필로 비교한다.
   삽입형을 원하는 경우 낙하형 전체를 문구만 바꿔 삽입 성공 시연으로 간주하지
   않는다. 필요 시 영상을 재검수하고 목적에 맞는 시연을 수집한다.
3. **위치와 시작 조건을 독립적으로 바꾸기.** 홀더 위치를 같은 테이블/카메라
   조건에서도 연속적으로 바꾸고 roll/EEF 시작을 별도로 변화시킨다. 접근 후
   목표 재확인·수정·대기 시연을 포함한다. 위치/수집 세션 전체를 검증용으로
   제외하고, 위치별 정렬 오차·조기 release·안착 성공·기존 위치 성능을 비교한다.
   숫자 task별 균등 분할이나 random episode split만으로 검증을 대신하지 않는다.
4. **작은 학습 비교부터.** 동일 목표/데이터/step-budget에서 원본 recipe와
   state_dropout_prob0.3을 비교한다. 이미 적용 중인 색 증강 추가를 주된
   개선으로 제시하지 않는다. 우선 vision/LLM 고정, cold start LR1e-4를 유지해
   변수 하나씩 비교한다. warm start LR5e-5는 후보이며 optimizer resume와
   별개이다. MIG에서 microbatch를 검증한 후 accumulation으로 유효 batch를
   구성해야 하며 원본 GPU2×48을 그대로 실행하면 안 된다.
5. **축 끝/롤 구멍의 공간 정보 강화.** 현재 실제 256 입력을 기준으로 head
   global+ROI 특징과 원영상 좌표를 함께 보존하는 설계를 우선 검토한다.
   384/448 해상도 비교는 processor override 수정/검증 후 가능하다. 홀더 축
   끝·방향과 롤 구멍 keypoint를 감독하고 가림/불확실도 라벨을 둔다. localization
   보조 loss, 공간 token을 action head에 추가하는 방식이 단순 joint delta보다
   목표 기준 정보를 명시하기 쉽다. 기존 trash grounding 코드의 문구/bbox를
   그대로 적용하지 않는다.
6. **필요 시 모델 커스텀.** 목표/데이터 문제가 정리된 뒤 비전 후반 블록 일부
   또는 LoRA를 비교한다. 비전 LR1e-5/action5e-5~1e-4는 검증할 후보이다.
   보정된 3D 상대 pose 입력이나 holder-frame EEF 출력은 데이터·정규화·IK·추론
   계약까지 변경하는 더 큰 실험이다. 현재 wrapper가 이런 기능을 제공하는
   것은 아니며 LLM은 우선 고정한다.
7. **release 준비와 재계획.** 삽입형은 삽입 상태, 낙하형은 수평 정렬·적절한
   높이·확신도를 기준으로 감독한다. 낙하형에 “삽입 완료 후만 release”를
   적용하면 원래 목표와 충돌한다. 24개 예측은 15FPS에서 약1.6초이지만 실제
   실행 수는 미확인이다. 4–6개 실행 후 재추론은 지연/제어 주기와 함께 검토할
   후보이지 즉시 적용한 설정이 아니다. release 차단만으로 홀더 찾기가
   해결되는 것은 아니다. 로봇 측 변경과 구동 검증은 별도 작업이다.

현재 볼륨 여유는 `df -h` 기준 약49GiB이다. ZIP 원본을 보존했고 전체
optimizer 포함 체크포인트 여러 개를 유지할 공간은 먼저 산정해야 한다.
앞선 “500–1,000 step마다 3–5개 유지” 제안은 저장 용량 확인 전 기본값으로
적용하지 않는다. 이번 조사에서 새 학습 파라미터나 실행 대기는 설정하지 않았다.

## 산출물과 남은 확인

- [실험 README와 재실행 방법](../../experiments/2026-10-06_12-10-00_holder_v21_comparison/README.md)
- [홀더 위치 분포](../../experiments/2026-10-06_12-10-00_holder_v21_comparison/holder_position_coverage.png)
- [실제 전처리 비교](../../experiments/2026-10-06_12-10-00_holder_v21_comparison/actual_preprocessing_comparison.png)
- [제외 시연 샘플](../../experiments/2026-10-06_12-10-00_holder_v21_comparison/excluded_sequences.jpg)

원본 데이터·제외 시연·384개 입력·정규화 통계·processor 설정 비교는 완료했다.
학습된 모델의 시각 민감도, 배포 모델 ID와 실제 실행 window, 홀더의 보정된
3D 위치/접촉 시점, 개선안의 성공률은 미확인이다. 실패 원인을 확정하거나
개선 효과를 이미 달성했다고 주장하지 않는다.

설계 참고 일차 자료: [GR00T N1.7](https://huggingface.co/blog/nvidia/gr00t-n1-7),
[Causal Confusion in Imitation Learning](https://papers.neurips.cc/paper/9343-causal-confusion-in-imitation-learning.pdf),
[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/),
[Transporter Networks](https://proceedings.mlr.press/v155/zeng21a/zeng21a.pdf).
이 문헌은 후보 설계의 근거이며 현재 모델의 확정 진단이나 기대 개선율은 아니다.
