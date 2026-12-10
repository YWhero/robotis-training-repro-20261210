# 홀더 위치를 반영하는 학습 비교와 구현

2026-10-06 KST. 사용자에 따르면 삽입형726–729의4k 모델과 낙하형730/732/733의
20k 모델 모두 홀더 이동에 맞춰 접근 목표를 바꾸지 않는다. 이는 사용자 관찰이며
이 서버에서 로봇을 재검증한 결과가 아니다. 이번 작업은 실제 v2.1 입력을 읽고,
학습/검증 입력과 비교 런처를 `hero` 내부에 구현한 것이다. GPU 학습/모델 추론과
로봇 접속·구동은 아직 수행하지 않았다.

## 판단과 우선순위

현재 데이터만으로 시도할 모델 변경 중에는 **state dropout0.3과 비전 후반4층+
merger의 작은 학습률 적응**을 먼저 비교하는 것이 적합하다고 판단한다.
256 입력에서 얇은 축/구멍의 구분을 강화하도록384 입력을 후속 비교한다.
최대 기대 효과를 내기 위한 데이터 방향은 **같은 배경·카메라에서도 홀더를
독립적으로 옮긴 시연과 어긋난 접근을 수정하는 시연**이다. 이런 조합이 기존
위치 재생을 줄일 후보이지, 효과가 입증된 최적값은 아니다.

두 과거 모델의 step 수가 다른데 같은 실패가 나타나므로 step 수만 늘리거나
전체 LLM을 먼저 풀어 학습하는 선택의 우선순위는 낮다. 단, 실제 모델이 받은
이미지에 홀더 이동이 반영됐는지/카메라가 최신인지, 실행 buffer가 새 action을
사용하는지는 여전히 확인해야 한다. 학습 변경만으로 runtime 문제를 해결했다고
간주할 수 없다.

## 직접 확인한 데이터 근거

- 실제 원본은726–729387개,730/732/733323개,15FPS다. 기존 필터 입력384개를
  사용하며 두 작업의 instruction은 각각 삽입 후 release / 축 위3–5cm에서
  정렬 후 자연 낙하이다. 문구만 바꿔 섞지 않는다.
- 이전710개 초기 영상 중685개의2D proxy에서 위치는 배치별 군집을 이루었다.
  Task730의640폭 영상 좌우 범위는5.4px로 좁았다. proxy는 보정된3D 위치가 아니다.
- 초기 오른팔 관절1–6은 매우 유사하지만 release 시점의 관절 목표는 다양하다.
  Task730의7개 관절 목표 표준편차는 약0.07–0.52다. 이것이 EEF 위치 변화나
  정확한 홀더 추종을 증명하지는 않지만 모든 시연의 action이 동일한 것은 아니다.
- 실제 processor는 이미 ColorJitter를 쓰고 crop_fraction0.95이다. 색 증강을
  새로 넣는 것을 핵심 개선으로 삼지 않는다.
- 세 카메라와 state/action의 순서 및 절대 관절 action 계약을 그대로 사용한다.
  원본 head는720×1280, wrist는640×480이며 각각의 실제 해상도대로 디코딩했다.

가능한 설명은 이미지 목표와 행동의 결합이 약하고 반복된 시작 state/배치 단서가
행동을 설명하기 쉽다는 것이다. [Causal Confusion 연구](https://papers.neurips.cc/paper/9343-causal-confusion-in-imitation-learning.pdf)는
이런 상관관계 기반 학습을 조사할 동기를 제공하지만 현재 모델의 확정 진단은 아니다.

## 준비된 학습/검증 입력

| 작업 | 학습 / 프레임 | 검증 / 프레임 | held-out 수집 Task |
| --- | --- | --- | --- |
| 삽입726_729 | 287 / 61,486 | 97 / 19,863 | 728 전체 |
| 낙하730_732_733 | 221 / 42,162 | 102 / 17,672 | 732 전체 |

경로는 `hero/groot_workspace/datasets/holder_adaptation/`이다.
한 Task 전체를 제외하므로 수집 조건/배치 전이를 보며 실제cm 좌표로 정의한
미관측 홀더 위치 성능을 측정하는 split은 아니다. 앞으로 물리 위치·세션 라벨을
확보하면 그 단위의 검증으로 보완한다. 동일 데이터 쌍을 모든 비교가 재사용한다.

원본을 보존하고 영상 hardlink와 작은 Parquet/metadata 사본을 생성했다.
selector/receipt에 episode 대응을 적었으며 전체 episode만 선택한다. 정규화는
**train only**이고 validation은 해당 통계를 상속한다. 각 view의 native loader,
instruction, action8D 및 실제 세 카메라2프레임씩 총24프레임 디코딩이 통과했다.

## 구현한 네 비교

| 프로필 | state dropout | 실제 이미지 크기 | 비전 업데이트 |
| --- | ---: | ---: | --- |
| baseline | 0.1 | 256 | 없음 |
| state_dropout | 0.3 | 256 | 없음 |
| vision_tail | 0.3 | 256 | 마지막4층+main merger |
| vision_tail_384 | 0.3 | 384 | 마지막4층+main merger |

`state_dropout`은 로봇 상태를 항상 지우는 방식이 아니라 training 중 state feature를
확률적으로 dropout하는 기존 경로를 사용한다. inference는 전체 state를 받는다.
원본 recipe와 비교하고, 필요한 경우0.5는 별도 후보로 검토한다. 지금0.5를
기본값으로 적용하지 않았다.

비전은 실제24층 중20–23과 main merger만 열며 약75.6M parameter다.
LLM/나머지 비전은 고정하고 vision LR1e-5 / action LR1e-4의 optimizer group을
만든다. 처음부터LLM 전체를 학습하면 계산·과적합 변수를 동시에 크게 바꾸므로
이 비교에서는 고정한다. 원본의 projector/action head/VL norm은 계속 학습한다.

이미지 설정은 원래 from_pretrained whitelist만으로 적용되지 않아 이 실험의
pipeline에서 실제 transform을 명시적으로 다시 만든다. 256에서는 Qwen 영상
feature token64개,384에서는144개를 확인했다. 표본화 해상도 향상이 실제 정렬
성공률을 개선하는지는 미확인이다. ROI나 keypoint head까지 구현한 것은 아니다.

공통 pilot은 foundation부터2,000 optimizer step, microbatch1×accumulation32로
유효batch32, seed42, cosine/warmup5%/WD1e-5이다. 기존20k×96보다 작은 선별용
budget이므로 원본 모델 loss와 직접 비교하지 않는다. 비교 프로필 간에는 같은
budget을 맞춘다. GPU 메모리 측정 전 microbatch를 크게 올리지 않는다.

현재 pilot은 최종 model+processor만 저장하며 optimizer/RNG 재개 상태는 없다.
별도2-step smoke는 batch1/accumulation1이고 가중치를 저장하지 않는다.
전체 FP32 weights 상한12.87GiB에8GiB 여유를 더한 저장 guard를 사용한다.
2026-10-06 14:17 KST 볼륨 여유는 약44GiB로, 앞선36GiB에서 변했다. 공유 볼륨
상태가 바뀌므로 실행 시 다시 검사한다. 네 모델 보존 공간을 미리 가정하지 않는다.

## 추가 시연 및 더 큰 모델 변경

현재 데이터 재학습으로 개선이 작으면 다음 순서가 적합하다.

1. 같은 테이블/카메라/초기 자세에서 홀더를 독립적으로 움직인다. 중앙·상하좌우·
   대각 등의 허용 위치를 고르고 위치당 여러 성공 시연과 작은 연속 offset을
   수집한다. 초기45개(9위치×5회)는 수집 설계 예시이며 로봇 실행 지시가 아니다.
2. roll/EEF 시작도 따로 바꾸고, 틀어진 접근을 보고 목표를 다시 찾아 수정하는
   시연을 추가한다. 새 위치/세션 전체를 검증용으로 남긴다. 언어와 실제 동작을
   삽입형/낙하형 목적에 맞게 유지한다.
3. 새 위치 시연이 기존 반복 시연 수에 묻히지 않도록 위치별 sampling을 균형 있게
   구성한다. 기존/신규50:50은 비교 후보이며 반드시 유리한 비율은 아니다.
   원영상의 holder만 합성 이동하고 예전 action을 붙이는 증강은 쓰지 않는다.
4. head 전체 영상+ROI를 함께 쓰고 ROI의 원영상 좌표를 보존한다. 홀더 축 끝/방향,
   roll 구멍 중심, 가림과 불확실도 라벨을 검수해 localization 보조 loss/공간
   token을 action head에 넣는다. 초기 분석용 heuristic 좌표를 검증 없이 정답
   라벨로 승격하지 않는다.
5. 더 정밀한 작업에는 보정된3D holder/roll 상대 pose를 입력한다. holder-frame EEF
   action은 IK·단위·정규화·추론 계약까지 바꾸는 큰 작업이다. joint delta만으로
   holder 기준 공간 정보가 생기지는 않는다. 현재 런처에 LoRA/ROI/3D 출력은 없다.

release 준비 라벨도 목적에 맞춰야 한다. 삽입형은 삽입 상태, 낙하형은 수평
정렬/높이/확신도를 사용한다. “삽입 후만 열기”를 낙하형에 강제하지 않는다.
불확실한 release를 막는 것만으로 홀더 찾기가 해결되지는 않는다.

## 검증 및 실행 상태

실행 명령·소스 위치는 [사용 안내](../../holder_adaptation/README.md)에 있다.
`train_holder_adaptation.sh --dry-run`은 설정만 검증한다. `--smoke --run`은
선택한GPU에서2-step을 실행하고 gradient/peak memory를 기록한다. 그 결과를
본 뒤 pilot을 실행한다. runtime source commit과 커스텀 코드 snapshot/hash 및
dataset selector도 결과 폴더에 보관하도록 구현했다.

CPU 테스트7개 통과: 실제 작은 Qwen3-VL와 native flow-matching head의 선택 vision gradient/optimizer
update, frozen parameter 유지, 모듈별LR, 실제 영상 transform/token 수,
processor 저장/재로드, batch/horizon/경로 검증, offline 평가 지표. 여덟 개의
dataset×profile native config 계획도 검증했다. 이 결과는 full-size CUDA 학습,
메모리 적합성이나 로봇 성공률 검증은 아니다.

`evaluate.py`는 native policy로 기록된 관측을 재생하며 arm MAE7개와 gripper
MAE, 낮은 gripper 명령 시점 proxy를 구분해 seed/episode별로 저장한다.
기록된 expert feedback을 쓰므로 물리적 closed-loop 성공률은 아니다. 실제
holder-only 이동 관측과 위치별 목표 추종/정렬/안착, nominal 위치 성능을
별도로 평가해야 한다. [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)처럼
예측 horizon과 실행 prefix를 구분하는 비교는 지연·제어 주기를 함께 확인해야
한다. 평가 옵션은 실제 로봇의 실행 window를 바꾸지 않는다.

GPU에는 다른 작업PID1228889가 약38GiB를 사용 중이었다. 현재 보이는 MIG는
live `nvidia-smi -L`에서4g.90gb이며 과거3g 기록과 달랐다. 다른 작업을 중지하거나
GPU를 자동 점유하지 않았다. 사용자에게 공유 실행/별도 배정 조건을 확인하는
질문을 보냈으며 실제GPU smoke/pilot은 아직 시작하지 않았다.

추가 일차 자료: [NVIDIA N1.7](https://huggingface.co/blog/nvidia/gr00t-n1-7).
논문이나 공개 성능 수치를 이 작업의 기대 개선율로 적용하지 않는다.
