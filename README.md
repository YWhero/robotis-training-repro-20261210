# GR00T N1.7 학습과 Cyclo 연동

| 목적 | 시작 위치 | 결과물 |
|---|---|---|
| 기본 N1.7에서 종료 시점 예측을 학습하고 ArmStateGate를 사용한다 | [표준 TTG 학습](standard_ttg/README.md) | Cyclo `feature-add-ttg`의 PyTorch 엔진이 읽는 체크포인트 |
| 밀집된 동일 물품 중 한 대상에 집중하고 그 조건을 행동에 반영한다 | [6개 Task 통합 학습](sh5/README.md) | 헤드·양 손목 RGB, 양손 촉각, Vision KL, TTG, Latent MI를 사용하는 프로젝트용 정책 |

두 경로는 TTG 레이블과 출력 단위를 공유한다. 첫 번째 경로는 기본 GR00T만 사용한다. 두 번째 경로는 별도 관측 처리와 모델 구조를 요구하므로 표준 Cyclo 로더에 그대로 연결할 수 없다.

`hand_intern/sw_tuning`과 `Isaac-GR00T-robotis`에는 여러 실험의 소스가 보관돼 있다. 각 안내서가 지정하는 진입점과 버전을 이용한다. 실제 데이터와 가중치의 접근 권한은 별도로 관리한다.
