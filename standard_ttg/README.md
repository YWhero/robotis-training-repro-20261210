# 기본 GR00T N1.7에 TTG 추가하기

목표는 고정 FPS로 수집한 시연에서 남은 프레임 수를 예측하고, Cyclo에서 이 값을 초로 바꾸어 다음 동작으로 넘어가는 것이다. 학습과 추론에 필요한 변경 범위를 분리했다. 이 폴더의 [패치](ttg.patch)는 **학습용 사본에만** 적용한다. Cyclo에서는 `feature-add-ttg` 브랜치의 원래 서브모듈을 사용한다.

## 1. 학습용 사본 준비

아래는 이 학습 저장소 루트에서 실행한다. NVIDIA 모델과 백본에 접근 가능한 GPU 환경이 필요하다. 패치 적용 후 해당 사본의 모든 fine-tune에 TTG가 활성화된다.

```bash
export RECIPE="$PWD/standard_ttg"
git clone https://github.com/ROBOTIS-GIT/Isaac-GR00T-n1.7.git ../groot-ttg-training
cd ../groot-ttg-training
git checkout --detach e81d02b5c561dfafd0556f2a4a602016e670920c
git apply --check "$RECIPE/ttg.patch"
git apply "$RECIPE/ttg.patch"
uv sync --python 3.10
```

## 2. 학습 데이터와 손실

- 각 에피소드는 하나의 작업을 성공한 시점에 끝낸다. 완료 후 정지 구간은 잘라내고 영상, Parquet, 메타데이터 길이를 맞춘다. 학습과 검증은 에피소드 단위로 분리한다.
- 관측 프레임 `i`의 목표는 `N - 1 - i`다. 30 Hz의 121프레임 시연에서는 첫 프레임이 120, 끝 프레임이 0이다. 레이블은 모델 입력 토큰으로 제공하지 않는다.
- 현재부터 연속된 action offset을 사용하는 데이터에서 마지막 관측까지 샘플링한다. 에피소드 밖으로 넘어가는 행동은 패딩하고 해당 부분은 loss mask에서 제외한다.
- DiT에 `[TTG query, state, actions]`를 전달한다. 첫 출력 토큰을 LayerNorm과 Linear로 읽어 스칼라를 얻는다. 나머지 행동 토큰의 기존 flow matching 학습은 유지한다.
- `loss = flow_loss + 0.1 × SmoothL1(prediction, remaining / 1000, beta=0.1)`. 추론에서는 마지막 denoising step의 예측을 1,000배 한 뒤 음수를 0으로 제한한다.

## 3. 학습 실행

`DATA`는 원본을 보존한 LeRobot v2.x 작업 사본으로 지정한다. 아래 예는 기본 SG2 매핑을 이용한다. 다른 로봇은 카메라, 관절 순서, 단위, modality 파일과 Python 설정을 함께 교체한다. 데이터와 일치하는 경우에만 매핑을 복사한다.

```bash
export DATA=/data/train
export ROBOT=examples/CYCLO/ffw_sg2_rev1
export OUT=/data/runs/groot-ttg
cp "$ROBOT/modality.json" "$DATA/meta/modality.json"
CUDA_VISIBLE_DEVICES=0 uv run python gr00t/experiment/launch_finetune.py \
  --base-model-path nvidia/GR00T-N1.7-3B --embodiment-tag NEW_EMBODIMENT \
  --dataset-path "$DATA" --modality-config-path "$ROBOT/ffw_sg2_rev1_config.py" \
  --num-gpus 1 --global-batch-size 4 --dataloader-num-workers 2 \
  --max-steps 2000 --save-steps 500 --learning-rate 0.0001 --output-dir "$OUT"
```

첫 실행은 새 경로에 1스텝, 배치 1, 저장 간격 1로 시작한다. TTG 토큰과 디코더에 유한한 기울기가 생기는지, 마지막 프레임에 레이블 0이 들어가는지 확인한다. 위 2,000스텝은 실행 예이며 데이터별로 조정한다.

## 4. 배포 전 확인

1. `config.json`의 `use_ttg=true`, `action_head.ttg_token`, `action_head.ttg_decoder.0` 및 `.1`의 weight와 bias를 확인한다. 모델은 단일 또는 표준 분할 safetensors 형식으로 저장한다.
2. 학습용 Policy의 `get_action`이 반환하는 두 번째 값에서 `time_to_goal`과 `time_to_goal_unit="frames"`를 확인한다. 검증 에피소드의 평균 절대 프레임 오차를 FPS로 나눠 초 단위 오차를 계산한다. 성공 전에 게이트가 통과하는 빈도도 따로 측정한다.
3. processor와 정규화 통계를 포함한 체크포인트 전체를 Cyclo의 `docker/workspace/model/groot/ttg/` 아래에 놓는다. 배포 호스트에는 이 패치를 적용하지 않는다.
4. Cyclo README의 **Run the policy and gate** 예제를 사용한다. PyTorch를 선택하고 `inference_hz`를 레이블 FPS에 맞춘다. `ros2 topic echo /groot/ttg`로 30 Hz에서 120프레임이 4초인지 확인한다. 처음에는 시뮬레이션 및 양수의 전체 타임아웃을 사용한다.

TTG는 작업 종료까지의 시간 추정치다. 실제 파지 및 배송 성공은 독립된 기준으로 확인해야 한다.
