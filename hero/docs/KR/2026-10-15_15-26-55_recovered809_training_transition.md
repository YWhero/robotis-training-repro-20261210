# 복원한 Task809를 현재 학습에 반영

작성: 2026-10-15T15:26:55+09:00 (한국 시간).

실행 상태: 2026-10-15T15:32:13+09:00: 15,000 step 체크포인트 재개 완료. 실제15080 step, loss0.0605, W&B running 확인. 저장된 processor 통계가 이전과 정확히 같고 검증150개 창(기존126+신규24)도 확인했다.

## 확인된 입력과 결정

사용자가 현재 학습에 복원본 반영을 요청했다. 체크포인트 경계에서 이 학습의 소유 프로세스 트리만 전환하며 다른 작업은 건드리지 않는다. 원본과 기존 학습 입력은 보존한다.

새 입력은 `hero/data/taskset_784_809/prepared_recovered`이다. **학습447개·103,552프레임 / 검증50개·11,416프레임**이며,809는 학습88개+검증10개,총98개다. 영상이 없는 현재 수치20번/삭제 전 수집21번은 제외한다. 저장된 네 카메라는 유지하고 모델 입력은 왼쪽 head·왼쪽 wrist·오른쪽 wrist 및 오른팔 state8차원이다. action은 오른팔8차원,15FPS,chunk24를 유지한다.

기존 학습377개·검증42개의 소속과 인덱스는 전부 보존했다. 복원한78개만 seed80942로 학습70개·검증8개에 배정했다. 수치 데이터·네 카메라 영상 묶음의 지문이 모두 고유하고 학습/검증 간 중복이 없다. 양쪽 분할에서 신규 대표 영상도 실제 디코딩했다. 분할·정규화·재개 보호·출력 계약·업로드 검증 등7개 테스트가 통과했다.

정규화는 기존377개 학습 데이터의 통계를 고정해 사용한다.377개 모두 확장된447개 학습 분할에 그대로 남으며 검증 데이터는 통계에 포함하지 않는다. 학습된 입력·출력 좌표의 의미와 optimizer 연속성을 유지하기 위한 선택이다.

기존 검증42개/고정 subtask126개 창을 `eval/loss` 및 best 체크포인트 기준으로 유지한다. 전처리·diffusion seed·기존 창의 노이즈 순서를 보존한다. 신규 검증8개/24개 창은 `eval/recovered_809_loss`, 전체50개/150개 창은 `eval/expanded_loss`로 추가 기록한다. best가 전환 이전에 저장된 모델일 수 있으며, 해당 체크포인트의 recipe와 데이터 영수증이 그 모델의 실제 학습 이력이다.

## 이어서 학습

15,000 optimizer step의 모델·processor·optimizer·scheduler·RNG·trainer state 저장 완료를 기다린다. PID 시작 시각·명령행·현재 tmux 하위 소유 관계를 확인한 이 학습 트리만 종료하고, 기존 파이프라인이 종료된 뒤 같은 tmux의 `recovered_809` 창에서 고정한 `code_recovered_809/run_pipeline.sh`를 실행한다. 출력 디렉터리와 W&B 실행 ID는 유지한다.

총 목표는 **50,000 step**으로 유지하므로 복원 데이터를 추가한 입력으로35,000 step을 이어간다. optimizer·scheduler·RNG를 불러오며, iterable sampler는 재개 시 새 순서로 시작하므로 미리 읽은 샘플까지 비트 단위로 재현하지는 않는다. 데이터 영수증 변경은 명시적인 전환 기록으로만 허용하고 microbatch4·유효 batch32·chunk24·15FPS는 유지한다.

완료 후 Dongkkka 공개 업로드와 업로드 검증 후 정리 절차는 그대로 연결돼 있다. 최종·best 모델과 두 학습 단계의 설정/소스, 복원 근거, optimizer 등 재개 상태를 함께 포함한다. best가 이전 단계 모델이어도 각 체크포인트의 출처를 보존한다.

```bash
tmux -S /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/.tmux/taskset.sock attach -t hero_pt_20261015_110700
```

[W&B](https://wandb.ai/donggunkim-kyung-hee-university/hero-groot-paper-towel/runs/2ede09099398). Ctrl+B를 누른 뒤 D로 나오면 학습은 계속된다.

## 일차 근거와 재현

- [확장 입력 영수증](../../data/taskset_784_809/prepared_recovered/receipt.json)
- [809 복원 감사](../../taskset_784_809/recovery_809/audit.json)
- [입력 구성 코드](../../taskset_784_809/apply_recovered_data.py)
- [PID 범위를 제한한 전환 코드](../../taskset_784_809/switch_recovered_run.py)
- [테스트 결과](../../taskset_784_809/recovery_809/transition_tests.log)
- [실행 디렉터리](../../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k) — recovery_transition_plan.json, dataset_transition_status.json, recovery_transition.log, training/dataset_transition.json.

실제 전처리는 기록된 native GR00T commit과 로컬 소스를 따른다. 기존 code/와 새 code_recovered_809/를 모두 남기고, 추론 계약은 유지한다. 로봇 배포나 구동은 수행하지 않았다.
