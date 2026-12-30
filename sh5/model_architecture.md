# AI Worker SH5의 GR00T N1.7 학습 방식

같은 포장의 물품이 나란히 놓이면 제품명만으로는 어느 물품을 집을지 구분하기 어렵다. 예를 들어 `right third tape`라는 지시를 수행하려면 영상에서 세 번째 테이프를 구분하고 오른손을 그 위치로 움직여야 한다.

GR00T N1.7-3B를 두 단계로 학습한다. 먼저 **Vision Tuning**으로 지시문과 목표 영역을 연결한다. 이어서 시각·언어 모델(VLM)인 Cosmos-Reason2-2B를 동결하고 **Action Expert**가 목표에 맞는 행동과 작업 종료까지 남은 시간을 함께 예측하도록 학습한다.

## 1단계 · Vision Tuning

헤드 카메라 영상과 지시문을 VLM에 입력한다. 각 프레임에서 목표 물품을 표시한 마스크는 학습에만 사용한다.

- 이미지 토큰별로 마스크가 덮는 면적 비율을 구하고 합이 1이 되도록 정규화해 **목표 분포** $p$를 만든다.
- 언어 모델의 15번 층에서 마지막 유효 프롬프트 토큰이 각 이미지 토큰에 부여한 가중치를 헤드별로 구한 뒤 평균해 **Attention 분포** $a$를 얻는다.

두 분포의 차이를 줄이도록 **Vision Tower만** 1,000회 업데이트하고, [전체 VLM 가중치](../hand_intern/sw_tuning/tools/extract_vlm.py)를 추출해 2단계에 사용한다.

$$
\mathcal L_{\mathrm{vision}} = D_{\mathrm{KL}}(p \parallel a)
$$

[Attention과 KL 손실 구현](../hand_intern/sw_tuning/Isaac-GR00T/gr00t/model/modules/attn_supervision.py) · [학습 설정](../hand_intern/sw_tuning/tools/pipeline.py#L235-L256)

## 2단계 · 행동과 남은 시간 예측

세 품목을 각각 오른손과 왼손으로 집는 [6개 작업](tasks.json)을 하나의 정책으로 학습한다. **한 손씩 시연하되 양팔과 양손의 상태와 동작을 함께 기록한다.** 실행 중 오른손 파지에서 왼손 파지로 지시문을 바꾸면, 정책은 물품을 쥔 오른손의 상태까지 관측해 양쪽 명령을 생성한다.

```mermaid
flowchart TD
    C["헤드·양 손목 RGB와 지시문"] --> F["동결한 VLM"]
    F -->|"Cross-Attention"| D["DiT Action Expert"]
    F --> Z["32차원 조건 z"]
    Z -->|"각 토큰에 더함"| A["행동 토큰 40개"]
    A --> D
    S["관절 상태와 양손 촉각"] --> T["상태 토큰"]
    T --> D
    Q["TTG Query"] --> D
    D -->|"첫 토큰"| G["남은 프레임 수"]
    D -->|"마지막 40개 토큰"| P["Flow Matching 속도 예측"]
    P -->|"추론 시 반복 적분"| O["양팔과 양손의 행동 40 × 54"]
    P -.->|"학습 시 최종 행동 추정"| R["Latent 복원기"]
    R -.-> L["MI 손실"]
    Z -.->|"복원 목표"| L
```

Action Expert의 입력은 `[TTG Query, 상태 토큰, 행동 토큰 40개]` 순서다. VLM의 이미지·언어 토큰은 기존 GR00T의 Cross-Attention 경로로 전달하고, 아래 두 경로로 접촉 정보와 시각·언어 조건을 반영한다.

| 입력 경로 | 인코딩 방식 | 적용 위치 |
|---|---|---|
| 양손 촉각 | [Finger MLP](../Isaac-GR00T-robotis/gr00t/model/modules/tactile_encoders.py#L15-L30)가 손가락당 9개씩 총 90개의 압력값을 32차원으로 압축한다 | 54차원 관절 상태와 함께 [상태 토큰](archive/gr00t/model/gr00t_n1d7/gr00t_n1d7.py#L207-L226)을 만든다 |
| Latent Conditioning | VLM의 유효 토큰을 평균하고 고정 행렬로 투영한 뒤 정규화한다. 표준편차 0.25의 가우시안 잡음을 더해 [32차원 조건 $z$](archive/gr00t/model/gr00t_n1d7/gr00t_n1d7.py#L118-L153)를 만든다 | `mode_encoder`로 변환해 40개 행동 토큰에 각각 더한다 |

### Flow Matching과 Latent MI

Flow Matching은 잡음 $x_0$과 시연 행동 $x_1$을 섞은 $x_t=(1-t)x_0+t x_1$에서 목표 속도 $x_1-x_0$를 예측하도록 학습한다. 속도 예측의 평균제곱오차는 유효한 시점과 행동 차원에 대해서만 계산한다.

조건 $z$를 입력해도 모델은 장면과 관계없이 익숙한 궤적을 반복할 수 있다. 이를 줄이기 위해 **예측한 행동만으로 $z$를 복원**하도록 학습한다. 복원기가 내부 토큰에 접근할 수 없으므로 복원에 필요한 정보가 행동 궤적에 남도록 유도할 수 있다.

예측 속도 $\hat v$로 최종 행동 $\hat x_1$을 추정하고, 패딩과 무효 시점을 가린 뒤 [복원기](archive/gr00t/model/gr00t_n1d7/gr00t_n1d7.py#L392-L411)에 넣어 $\hat z$를 얻는다.

$$
\hat x_1=x_t+(1-t)\hat v,\qquad
\mathcal L_{\mathrm{MI}}=\tfrac12\operatorname{MSE}
\bigl(\hat z,\operatorname{stopgrad}(z)\bigr)
$$

Latent MI는 상호정보량을 간접적으로 높이기 위한 복원 손실이다. `stopgrad`로 복원 목표를 고정하고, 복원 오차는 예측 행동을 통해 Action Expert에 전달한다.

### Time-to-Goal (TTG)

[TTG Decoder](archive/gr00t/model/gr00t_n1d7/gr00t_n1d7.py#L155-L182)는 첫 번째 출력 토큰에서 시연 종료까지 남은 프레임 수를 예측한다. 총 $N$프레임인 시연에서 현재 프레임 번호 $i$가 0부터 시작하면 정답은 $N-1-i$다. 학습할 때는 이 값을 1,000으로 나누어 예측값 $q$와 비교한다.

$$
\mathcal L_{\mathrm{TTG}}=\operatorname{SmoothL1}_{\beta=0.1}
\left(q,\frac{N-1-i}{1000}\right)
$$

[추론 결과](archive/gr00t/policy/gr00t_policy.py#L441-L464)는 $\max(0,1000q)$ 프레임이다. 30 Hz에서 60프레임은 약 2초를 의미한다. TTG는 시연 종료 시점을 기준으로 학습하므로 파지 성공 여부는 별도로 확인해야 한다.

### 공동 손실과 추론

[2단계 학습](run.sh)에서는 VLM을 고정한 채 다음 세 손실을 함께 최소화한다.

$$
\mathcal L_{\mathrm{stage2}} = \mathcal L_{\mathrm{FM}}
+0.1\mathcal L_{\mathrm{TTG}}+0.1\mathcal L_{\mathrm{MI}}
$$

[추론](archive/gr00t/model/gr00t_n1d7/gr00t_n1d7.py#L542-L610)에서는 모든 노이즈 제거 단계에서 같은 $z$를 사용하며, 그림에 점선으로 표시한 복원 경로는 실행하지 않는다. 한 번에 40개 시점의 양팔·양손 명령(`40 × 54`)과 TTG 값 하나를 출력한다.

[데이터 구성 및 학습 실행 가이드](README.md)
