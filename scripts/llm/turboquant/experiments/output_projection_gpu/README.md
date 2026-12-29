# Output Projection을 고려한 KV 비트 배분

**기존 Attention Output Error를 기본 배분 기준으로 유지하는 편이 타당하다.** 실제 W4A16 출력 투영을 거쳐 오차를 측정하면 validation으로 선택한 최종 배치의 test PPL이 5개 모델 중 3개에서 낮아졌다. 하지만 세 모델 모두 8문서 기준 ΔNLL의 95% 신뢰구간에 0이 포함됐다. 동일한 예산에서 위치만 바꿔 비교하면 52개 중 15개에서 개선됐고 37개에서 악화됐다.

가장 일관된 개선은 **Llama 3.1 8B Instruct**에서 관측했다. 이 모델에서만 같은 후보군의 validation·test NLL 순위 예측력이 모두 높아졌다. Qwen3 세 모델과 Llama 3.2 3B에서는 두 분할 모두 순위 예측력이 낮아졌다. Projection은 별도 실험 옵션으로 둔다.

## Test PPL과 선택 결과

| 모델 | K4/V4 | Boundary | Attention | Projection | PPL 감소율 | 선택 H |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 25.2153 | 19.7741 | 19.3136 | 19.1786 | +0.70% | 9 → 9 |
| Qwen3-4B | 18.5277 | 17.7077 | 16.8220 | 16.6386 | +1.09% | 10 → 7 |
| Qwen3-8B | 12.6475 | 12.2100 | 12.3252 | 12.5806 | -2.07% | 11 → 4 |
| Llama 3.2 3B | 14.4791 | 14.9754 | 14.3323 | 14.4791 | -1.02% | 5 → 0 |
| Llama 3.1 8B | 9.7068 | 10.1108 | 9.7068 | 9.6708 | +0.37% | 0 → 2 |

화살표는 Attention → Projection 순서다. 두 Llama 모델은 모두 Instruct 버전이다. H는 PU-K8/V4를 적용한 레이어 수다. PPL 감소율은 양수가 개선이며 ΔNLL은 음수가 개선이다.

| 모델 | Validation NLL | Test NLL | Test ΔNLL [95% CI] | 개선 / 동일 / 악화 문서 |
|---|---:|---:|---:|---:|
| Qwen3-1.7B | 2.80583 → 2.80341 | 2.96081 → 2.95380 | -0.00701 [-0.01787, +0.00447] | 5 / 0 / 3 |
| Qwen3-4B | 2.59282 → 2.59435 | 2.82269 → 2.81173 | -0.01096 [-0.03625, +0.01138] | 5 / 0 / 3 |
| Qwen3-8B | 2.25853 → 2.27783 | 2.51165 → 2.53216 | +0.02051 [+0.00523, +0.03239] | 1 / 0 / 7 |
| Llama 3.2 3B | 2.54386 → 2.54409 | 2.66252 → 2.67271 | +0.01019 [-0.00494, +0.02215] | 1 / 0 / 7 |
| Llama 3.1 8B | 2.09067 → 2.09004 | 2.27283 → 2.26911 | -0.00372 [-0.01586, +0.00705] | 4 / 0 / 4 |

Qwen3-1.7B와 4B는 각각 8문서 중 5문서에서 개선됐지만, ΔNLL 신뢰구간은 모두 0을 포함한다. 4B는 validation NLL에서 기존 방식이 더 낮다. Qwen3-8B는 7문서에서 악화됐고, 보정 전 95% 구간 전체가 0보다 크다. Llama 3.2 3B에서는 Projection이 전체 K4/V4를 선택했다. Llama 3.1 8B는 문서별로 개선 4건, 악화 4건이어서 평균 이득의 재현성은 추가 데이터가 필요하다.

## 같은 H에서 레이어 위치의 효과

| 모델 | H>0 예산 수 | Validation 개선 수 | Test 개선 수 | Test 개선 H | 변경 레이어 수 범위 |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 9 | 3 | 2 | 8, 9 | 2–13 |
| Qwen3-4B | 12 | 3 | 2 | 7, 8 | 5–17 |
| Qwen3-8B | 12 | 2 | 1 | 2 | 4–15 |
| Llama 3.2 3B | 9 | 0 | 0 | 없음 | 4–14 |
| Llama 3.1 8B | 10 | 9 | 10 | 1–10 | 4–17 |

H=0에서는 다섯 모델 모두 배치 해시와 문서별 validation·test NLL이 정확히 일치했다. 두 방식이 서로 다른 배치를 만든 H>0에서 오차 기준을 바꾸는 효과를 비교한다. 위 표의 분모는 모델마다 가능한 H>0의 개수다. 같은 문서와 레이어를 공유하는 예산 후보들은 서로 상관되므로 이 횟수에 독립 시행을 가정한 통계 검정을 적용하지 않았다.

![예산별 test PPL과 같은 H에서의 PPL 감소율](test_ppl.png)

### 배치 효과와 예산 변경의 분해

| 모델 | 기존 배치 PPL | 기존 H에서 Projection PPL | 선택 H에서 Projection PPL | 배치 ΔNLL | 예산 변경 ΔNLL |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 19.3136 | 19.1786 | 19.1786 | -0.00701 | +0.00000 |
| Qwen3-4B | 16.8220 | 16.9983 | 16.6386 | +0.01043 | -0.02139 |
| Qwen3-8B | 12.3252 | 12.6695 | 12.5806 | +0.02755 | -0.00704 |
| Llama 3.2 3B | 14.3323 | 14.8854 | 14.4791 | +0.03786 | -0.02767 |
| Llama 3.1 8B | 9.7068 | 9.7068 | 9.6708 | +0.00000 | -0.00372 |

먼저 기존 H를 유지하고 Projection 배치로 바꾼다. 이후 Projection CTF가 고른 H로 이동하며 새 H의 배치를 적용한다. 두 단계의 ΔNLL 합은 전체 변화와 같다. 두 번째 단계에는 H가 달라짐에 따라 레이어 위치가 바뀌는 효과도 포함된다. 경로를 반대로 잡으면 단계별 수치는 달라질 수 있다.

- **Qwen3-1.7B**는 H=9에서 PU-K8/V4 레이어를 유지하고, 유일한 K4/V4를 26번에서 11번으로 옮겼다. 이 교환만으로 PPL이 19.3136에서 19.1786으로 낮아졌다.
- **Qwen3-4B**는 기존 H=10에서 위치만 바꾸면 악화된다. H=7에서는 같은 예산의 기존 배치 16.9840보다 Projection 배치 16.6386이 좋았다. 따라서 최종 이득은 H에 따라 달라진다.
- **Qwen3-8B**는 기존 H=11과 새 H=4에서 모두 Projection 배치가 불리했다. H=4에서 기존 배치의 PPL은 12.3662였다. H 선택만으로 악화를 설명하기 어렵다.
- **Llama 3.2 3B**는 H=5에서 위치만 바꾸면 14.3323에서 14.8854로 악화된다. H=0으로 돌아가면서 일부 회복하지만 기존 CTF에 미치지 못했다.
- **Llama 3.1 8B**의 기존 H=0에서는 위치를 바꿀 수 없다. 새 H=2로 맞추면 Attention 9.6895, Projection 9.6708로 배치 변경만으로 0.19% 개선됐다. H>0에서 test PPL 개선율은 0.00008~0.69%다. H=10에서는 사실상 동률이다.

[깊이별 오차 감소량](depth_gains.csv)을 보면 Qwen3-8B 앞 9개 레이어의 K4/V4 → PU-K8/V4 평균 이득이 Attention 기준 6.71%p, Projection 기준 3.34%p였다. H=11에서 기존 방식은 0~3번을 High 두 개와 Medium 두 개로 배치했지만 Projection은 네 레이어 모두 Low로 배치했다. 이는 투영 후 점수가 일부 초기 레이어의 우선순위를 낮춘 사례다. 두 지표는 정규화에 쓰는 출력 에너지가 다르며, 이 네 레이어만의 인과 효과는 측정하지 않았다.

## 오차 기준의 순위 예측력

| 모델 | 고유 배치 | 합집합 Val ρ | 합집합 Test ρ | 자체 후보 Val ρ | 자체 후보 Test ρ |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 19 | 0.819 → 0.674 | 0.861 → 0.635 | 0.830 → 0.745 | 0.770 → 0.842 |
| Qwen3-4B | 25 | -0.005 → -0.545 | -0.322 → -0.719 | -0.286 → -0.687 | -0.462 → -0.758 |
| Qwen3-8B | 25 | 0.215 → -0.245 | 0.120 → -0.418 | -0.516 → 0.286 | -0.555 → 0.022 |
| Llama 3.2 3B | 19 | 0.411 → 0.218 | 0.156 → -0.068 | 0.564 → 0.539 | -0.636 → 0.758 |
| Llama 3.1 8B | 21 | 0.835 → 0.913 | 0.782 → 0.903 | 0.909 → 0.936 | 0.909 → 0.882 |

합집합은 두 방식이 만든 배치에서 중복을 제거한 뒤 모든 배치에 두 목적함수를 모두 계산한 값이다. 자체 후보 열은 각 방식이 생성한 배치만 사용해 순위를 비교하므로 후보군도 바뀐다. 목적함수의 예측력을 판단할 때는 합집합을 우선한다. 예를 들어 Llama 3.2 3B에서 자체 후보의 test ρ는 −0.636에서 +0.758로 올랐지만, 같은 19개 배치에서는 +0.156에서 −0.068로 내렸다.

![같은 배치에서의 오차와 NLL 순위 상관계수](spearman.png)

[배치별 오차 순위와 NLL 순위 산점도](spearman_ranks.png)에서 대각선에 가까울수록 순위가 잘 맞는다. Projection은 실제 W4A16 출력 투영에서 강조되는 방향을 반영하지만, residual 합산 후의 정규화, 이후 레이어의 오차 전파와 다음 토큰 예측에 대한 영향까지 반영하지는 않는다. 이 차이는 관측 결과를 설명할 수 있는 가설이다.

## 예산 탐색

| 모델 | 로컬 오차 최소 H | CTF H | 전수 H | 평균 K / V bit | CTF 평가 수 | 전체 수 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 7 → 7 | 9 → 9 | 9 → 9 | 5.29 / 2.71 → 5.29 / 2.71 | 5 → 5 | 10 |
| Qwen3-4B | 2 → 2 | 10 → 7 | 10 → 7 | 5.11 / 2.89 → 4.78 / 3.22 | 8 → 7 | 13 |
| Qwen3-8B | 1 → 2 | 11 → 4 | 11 → 4 | 5.22 / 2.78 → 4.44 / 3.56 | 6 → 8 | 13 |
| Llama 3.2 3B | 0 → 0 | 5 → 0 | 5 → 0 | 4.71 / 3.29 → 4.00 / 4.00 | 8 → 6 | 10 |
| Llama 3.1 8B | 0 → 0 | 0 → 2 | 0 → 2 | 4.00 / 4.00 → 4.25 / 3.75 | 6 → 6 | 11 |

두 방식 모두 5개 모델에서 CTF와 validation 전수 탐색이 일치했다. CTF가 사용하는 예산별 validation 평가 횟수는 Attention 33/57개(42.1% 절감), Projection 32/57개(43.9% 절감)다. 이번 검증은 전수 표를 확보한 뒤 기존 CTF의 방문 순서를 재현했다. 절감률은 CTF만 쓸 때 생략할 수 있는 후보 수 기준이다. 실측 GPU 시간 절감률로 해석할 수 없다.

두 방식 모두 로컬 오차 최소 H와 validation NLL 최소 H가 일치한 경우는 5개 중 1개였다. 오차표로 위치를 정한 뒤 전체 모델 NLL로 예산을 선택하는 단계가 중요하다.

## Calibration 비용과 메모리

| 모델 | Calibration 초 | 시간 증가율 | Calibration peak GiB | NLL 채점 peak GiB | KV MiB |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 21.21 → 21.51 | +1.4% | 4.503 → 4.503 | 4.878 | 28.875 |
| Qwen3-4B | 39.47 → 44.13 | +11.8% | 7.854 → 7.854 | 8.343 | 37.125 |
| Qwen3-8B | 49.76 → 54.92 | +10.4% | 10.698 → 10.698 | 11.448 | 37.125 |
| Llama 3.2 3B | 25.50 → 27.11 | +6.3% | 15.075 → 15.075 | 15.333 | 28.875 |
| Llama 3.1 8B | 51.05 → 59.00 | +15.6% | 20.175 → 20.175 | 20.549 | 33.000 |

다섯 모델의 calibration 시간 합계는 **187.00초에서 206.68초로 10.5% 증가**했다. 각 값은 8문서 1회 측정이다. 모델 로딩과 워밍업 1문서를 제외하고 GPU 동기화까지 포함했다. 모델별로 순서를 번갈아 바꿨고, 추가 Projection 비용을 보기 위해 두 측정 모두 공통 Attention 통계를 수집했다. Calibration 시간과 채점 시간은 구분한다. Peak는 PyTorch CUDA 최대 할당 바이트다. 두 방식의 calibration peak 차이는 63~112.5 KiB로 반올림한 GiB 표에서 드러나지 않을 수 있다. KV는 CL1024에서 인덱스와 FP16 scale을 합친 고정 할당량이다.

전체 114개 배치 중 H=0 중복을 제외한 109개에 대해 validation과 test를 각각 8문서로 확인했다. 고유한 배치·분할·문서 조합 1,744건 중 816건은 기존 결과를 검증해 재사용했고 928건을 새로 채점했다. H=0 재현 확인은 별도다. 두 방법을 모두 표시한 문서별 CSV는 중복을 포함해 1,824행이다.

## 산출물

| 모델 | 전수 NLL·PPL | 레이어 배치 | 설정과 해시 | 탐색 경로 |
|---|---:|---:|---:|---:|
| Qwen3-1.7B | [예산별 CSV](qwen3_1_7b/budgets.csv) | [히트맵](qwen3_1_7b/placement.png) | [배치 JSON](qwen3_1_7b/plans.json) | [선택 JSON](qwen3_1_7b/selection.json) |
| Qwen3-4B | [예산별 CSV](qwen3_4b/budgets.csv) | [히트맵](qwen3_4b/placement.png) | [배치 JSON](qwen3_4b/plans.json) | [선택 JSON](qwen3_4b/selection.json) |
| Qwen3-8B | [예산별 CSV](qwen3_8b/budgets.csv) | [히트맵](qwen3_8b/placement.png) | [배치 JSON](qwen3_8b/plans.json) | [선택 JSON](qwen3_8b/selection.json) |
| Llama 3.2 3B | [예산별 CSV](llama_v3_2_3b_instruct/budgets.csv) | [히트맵](llama_v3_2_3b_instruct/placement.png) | [배치 JSON](llama_v3_2_3b_instruct/plans.json) | [선택 JSON](llama_v3_2_3b_instruct/selection.json) |
| Llama 3.1 8B | [예산별 CSV](llama_v3_1_8b_instruct/budgets.csv) | [히트맵](llama_v3_1_8b_instruct/placement.png) | [배치 JSON](llama_v3_1_8b_instruct/plans.json) | [선택 JSON](llama_v3_1_8b_instruct/selection.json) |


- [최종 PPL·NLL·선택 H](summary.csv) · [전수 예산별 비교](budgets.csv) · [레이어별 정밀도 변경](placements.csv) · [선택 경로와 전수 평가 비교](search.csv)
- [레이어·정밀도별 SSE, 에너지와 상대오차](errors.csv) · [앞에서부터 네 구간의 승격 이득](depth_gains.csv) · [공통 후보별 오차와 NLL](union.csv) · [Spearman ρ](spearman.csv)
- [문서별 채점 원본과 해시](document_nll.csv) · [문서별 ΔNLL](document_delta.csv) · [문서 단위 paired bootstrap 구간](paired.csv)
- [Calibration 시간과 최대 할당량](calibration.csv) · [채점 시간, 재사용 횟수와 메모리](execution.csv)

모델별 하위 폴더에서 `calibration.json`은 실행 조건과 투영 경로, `calibration_sums.json`은 문서별 통계, `scoring_identity.json`은 설정과 토큰 해시, `scoring.json`은 검증 및 실행 기록을 담고 있다.

## 비교 조건

같은 모델 안에서 두 방식의 차이는 레이어 DP에 넘기는 오차다. 평균 인덱스 예산은 K와 V를 합해 좌표당 8bit다. 각 레이어에는 Low(K4/V2), Medium(K4/V4), High(PU-K8/V4) 중 하나를 할당한다. K4와 V2/V4는 기존 Lloyd–Max를 쓰고, PU-K8은 기존 2영역 산술 복원을 쓴다. Dense QR, GQA, 현재 토큰 KV 압축, norm correction, FP16 effective scale 및 복원 반올림은 그대로 둔다. V centroid 재학습은 두 방식 모두 사용하지 않는다.

- GeForce RTX 3090에서 PyTorch 2.10.0+cu128로 W4A16 내보내기 그래프를 재현했다. CL1024, AR128, Tile256을 유지했다. HTP의 지연시간이나 실제 기기 정확도를 측정한 결과로 해석할 수 없다.
- WikiText-2에서 모델별로 기존 calibration, validation, test 각 8문서를 유지했다. 한 모델 안에서 문서·오프셋·토큰을 짝지었다. 세 분할 간 문서와 토큰 해시가 겹치지 않는다. 이전 연구에서 확인한 test 문서이므로 새로운 독립 표본에 대한 확인은 별도로 필요하다. 모델 계열 간 문서와 토크나이저가 다를 수 있다.
- 전체 모델 NLL은 각 문서의 1,023개 정답 토큰을 teacher forcing으로 채점한다. 한 분할의 NLL 합을 8,184로 나눈 뒤 지수화한 값이 PPL이다. 기준 대비 PPL 감소율은 `100 × (기준 PPL − 비교 PPL) / 기준 PPL`이다.
- K4/V4와 기존 Boundary는 [이전 GPU 실험](../dp_placement_gpu/README.md)의 비교군이다. Boundary는 앞뒤 1/4에 PU-K8/V2, 중앙 1/2에 K4/V2를 배치했다. 이번 DP 후보의 PU-K8은 V4와 짝을 이룬다. 따라서 목적함수만의 영향은 동일 H의 두 DP 결과에서 비교한다.

## 두 가지 목적함수

같은 W4A16 모델의 FP16-KV 경로에서 참조와 모든 후보가 레이어별로 같은 Q/K/V를 사용한다. 다음 레이어로는 참조 출력만 전달한다. 기존 GPU 평가기의 모델별 QK 스케일, 마스크, softmax 보정 및 AV 타일 누적을 보존했다. 각 후보의 AV는 V 역회전을 마친 상태에서 측정했다.

| 오차 기준 | 비교하는 텐서 |
|---|---|
| Attention | 각 Query Head의 AV를 모은 출력 O |
| Projection | 모델의 실제 출력 투영 연산을 거친 residual 덧셈 직전의 출력 Y |

Projection은 원래 그래프의 Head 순서대로 Cast와 Concat을 수행하고 Transpose, W4 가중치를 사용하는 1×1 Conv, Transpose, Squeeze를 거친다. GPU 평가기의 실제 연산과 A16 격자를 각 경계에서 적용했다. 따라서 오차에는 투영 경로의 반올림과 포화 효과도 포함된다. 각 모델의 첫 calibration 문서를 워밍업으로 재생하며 분리한 경로와 원래 그래프의 residual 직전 출력이 모든 레이어에서 정확히 같은지 확인한다. 이후 동일한 AV 입력으로 각 후보의 투영을 재생한다.

레이어별 오차는 두 방식 모두 `sum_doc SSE / (sum_doc reference_energy + 1e-12)`로 계산한다. SSE와 에너지는 FP64로 합산하며 문서별 비율을 단순 평균하지 않는다. 원래 로컬 평가기 내부에서는 공통으로 4개 조합을 생성하지만 K8/V2는 점수표와 DP에서 제외한다.

## 후보 생성, 선택 및 재사용

1. N개 레이어에 대해 H를 0부터 floor(N/3)까지 순회한다. High, Medium, Low 개수는 각각 H, N−3H, 2H다. 각 H에서 기존 DP가 레이어별 상대 제곱오차의 합을 최소화한다. 동률은 기존 사전식 규칙을 유지한다.
2. 각 방식에서 모델별로 10, 13, 13, 10, 11개씩 총 57개 예산을 생성한다. 동일 모델에서 정밀도 배치와 설정 해시가 같은 후보는 중복 채점하지 않는다. H=0은 항상 K4/V4다.
3. 기존 모델과 그래프, 소프트웨어, 분할, 설정 및 문서 해시를 확인한다. 기존 채점 기록은 원시 파일과 대조하고, H=0의 첫 validation 문서를 GPU에서 재실행해 NLL 합이 정확히 일치하는지 검사한다. 이 검증 실행은 품질 집계에 중복 반영하지 않는다.
4. 두 방식의 모든 H에 대해 validation NLL을 확보한다. 기존 CTF는 양 끝과 가운데(올림)에서 시작하고 현재 최선의 양옆에 남은 구간을 이분한다. 양쪽 이웃까지 확인하면 종료한다. 동률은 작은 H를 우선한다. 전체 표에서 방문한 후보의 점수만 단계별로 공개하여 재현한다. 전수 탐색의 선택은 별도로 기록한다.
5. CTF 선택을 저장한 후 전체 test 표를 완성한다. 동일 H에서는 레이어 위치 변경의 영향, 각각 선택한 H에서는 예산 선택까지 포함한 영향을 비교한다. test 점수로 H를 바꾸지 않는다.
6. ΔNLL은 Projection에서 비교군을 뺀 값이며 음수가 개선이다. 선택된 배치를 고정한 상태에서 동일한 8문서를 쌍으로 20,000회 복원추출해 2.5·97.5 백분위 구간을 계산했다(NumPy seed 42). Calibration 문서와 예산 선택에 따른 변동은 포함되지 않는다. 여러 모델과 예산에 걸친 다중 비교 보정은 하지 않았다.
7. Spearman ρ는 배치별 레이어 오차의 산술평균과 전체 모델 NLL 사이에서 계산한다. 같은 마스크를 두 오차표로 모두 채점한다. 두 DP가 생성한 고유 마스크의 합집합이 주 비교군이다. 양의 ρ가 클수록 작은 오차가 낮은 NLL을 더 잘 예측한다. 관측한 후보군 안의 순위 일치도이므로 모든 가능한 배치에 대한 예측력으로 일반화할 수 없다.

## 재현 명령

저장소 루트에서 실행한다. 원 체크포인트와 W4A16 변환본, 토큰 파일, 과거 원시 결과가 갖춰진 환경이 필요하다. 기존 파일을 보호하기 위해 새 출력 경로를 사용한다. 대형 모델은 각각 독립 프로세스로 순차 실행한다. Qwen은 FP16-KV 그래프 측정 후 별도 TurboQuant 그래프를 로드한다. Llama는 한 모델의 그래프를 그대로 두고 채점용 Attention으로 교체한다.

```bash
set -eu
p=scripts/llm/turboquant
export PYTHONPATH="src:$p" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
r=$(mktemp -d /mnt/d/ai-hub-models/binaries/turboquant/output_projection_XXXXXXXX)
out="$r/report"
venv/bin/python "$p/dp_placement_publish.py" --output "$r/control"
for name in manifest.json document_nll.csv summary.csv llama_validation.csv; do
  cmp "$p/experiments/dp_placement_gpu/$name" "$r/control/$name"
done
for m in qwen3_1_7b qwen3_4b qwen3_8b llama_v3_2_3b_instruct llama_v3_1_8b_instruct; do
  venv/bin/python "$p/projection_scoring.py" "$m" --root "$r" --preflight
done
for m in qwen3_1_7b qwen3_4b qwen3_8b; do
  venv/bin/python "$p/projection_calibration.py" "$m" --root "$r" --objective both
done
for m in llama_v3_2_3b_instruct llama_v3_1_8b_instruct; do
  PYTHONPATH="$HOME/.cache/llama_kv_attention_20261208/export-deps:$PYTHONPATH" \
    venv/bin/python "$p/projection_calibration.py" "$m" --root "$r" --objective both --score
done
for m in qwen3_1_7b qwen3_4b qwen3_8b; do
  venv/bin/python "$p/projection_scoring.py" "$m" --root "$r"
done
venv/bin/python "$p/projection_archive.py" --root "$r" --output "$out"
venv/bin/python "$p/projection_report.py" --root "$out" --output "$out"
venv/bin/python "$p/projection_figures.py" "$out"
```

`--objective attention` 또는 `--objective projection`은 해당 방식의 오차와 배치만 생성한다. 전체 비교에는 `--objective both`가 필요하다. 원시 실행과 로그는 `/mnt/d/ai-hub-models/binaries/turboquant/output_projection_20261229/`에 보관한다. Qwen3-1.7B는 타입 표기와 관련 import를 추가하기 전의 `projection_calibration.py`, `projection_path.py`로 측정했다. 해당 버전은 원시 폴더의 `pre_annotations/`에 보존했고 각 모델의 `calibration.json`에는 실제 사용한 파일의 SHA-256을 기록했다. Qwen3-4B는 첫 측정이 중단되어 calibration 전체를 새로 실행했다. 중단된 부분 측정은 집계에 포함하지 않았다.

보관한 표를 CPU에서 검산하고 그래프를 다시 만들 때는 모델 로딩이 필요 없다.

```bash
p=scripts/llm/turboquant
export PYTHONPATH="src:$p"
out=$(mktemp -d)
venv/bin/python "$p/projection_archive.py" --root "$p/experiments/output_projection_gpu" --output "$out" --archived-only
venv/bin/python "$p/projection_report.py" --root "$out" --output "$out"
venv/bin/python "$p/projection_figures.py" "$out"
CUDA_VISIBLE_DEVICES='' venv/bin/python -m pytest -q src/qai_hub_models/test/test_models/test_turboquant_projection*.py
```
