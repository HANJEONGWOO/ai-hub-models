# Qwen3 K/V 예산 탐색 · Attention 출력 오차 기반 동적 계획법

**세 모델 모두 Coarse-to-Fine(CTF) 탐색이 전체 DP 배치 중 검증 NLL이 가장 낮은 예산을 찾았다.** 검증 시 조회한 예산은 36개 중 19개였다. 모델별로 선택한 배치의 Test PPL은 1.7B에서 19.3136, 4B에서 16.8220, 8B에서 12.3252였다.

K5/V3로 예산을 고정하고 같은 동적 계획법(DP)으로 배치한 경우에 비해 Test PPL은 1.7B에서 0.88% 낮았고 4B와 8B에서 각각 0.53%, 0.01% 높았다. 세 모델 모두 문서 단위 ΔNLL의 95% 신뢰구간에 0이 포함됐다. 이 결과로는 예산 탐색이 고정 예산보다 일관되게 품질을 개선한다고 판단하기 어렵다.

[검증 및 Test 그래프](budget_sweep.png) · [예산과 레이어별 배치 Excel](dp_sweep.xlsx) · [전체 36개 예산 CSV](summary.csv)

## 최종 선택 배치

High(H)는 K8/V4, Medium(M)은 K4/V4, Low(L)는 K4/V2다. 각 예산에서 세 정밀도를 배치할 때 레이어별 Attention 출력 상대 제곱오차의 합을 최소화했다. 예산은 전체 모델의 검증 NLL로 선택했다. 아래 오차는 선택한 정밀도에서 레이어별 오차를 동일 가중치로 평균한 값이다.

| 모델 | H · M · L | 평균 K · V (bit) | Attention 출력 오차 | 검증 NLL | 검증 PPL | Test NLL | Test PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.7B | 9 / 1 / 18 | 5.286 / 2.714 | 5.8677% | 2.805830 | 16.5408 | 2.960807 | 19.3136 |
| 4B | 10 / 6 / 20 | 5.111 / 2.889 | 4.5220% | 2.592817 | 13.3674 | 2.822687 | 16.8220 |
| 8B | 11 / 3 / 22 | 5.222 / 2.778 | 4.8737% | 2.258528 | 9.5690 | 2.511647 | 12.3252 |

## 고정 예산과 Test 품질 비교

전체 K4/V4는 H=0이다. Early는 앞쪽 ¼을 High, 그다음 ¼을 Medium, 나머지를 Low로 둔다. Fixed는 평균 K5/V3로 고정해 같은 개수를 DP로 배치한다. Fixed는 1.7B에서 H=7, 4B와 8B에서 H=9인 DP 후보와 일치한다. Early는 별도 대조군으로 예산 탐색에서 제외했다.

| 모델 | 전체 K4/V4 | K5/V3 Early | K5/V3 Fixed | DP + CTF | Fixed 대비 PPL 변화 |
|---|---:|---:|---:|---:|---:|
| 1.7B | 25.2153 | 19.6155 | 19.4860 | 19.3136 | −0.88% |
| 4B | 18.5277 | 16.8223 | 16.7326 | 16.8220 | +0.53% |
| 8B | 12.6475 | 12.3359 | 12.3237 | 12.3252 | +0.01% |

| 모델 | Fixed 대비 Test ΔNLL | 문서 단위 95% 신뢰구간 | 개선 · 동률 · 악화 문서 |
|---|---:|---:|---:|
| 1.7B | −0.008888 | [−0.02136, +0.00552] | 7 / 0 / 1 |
| 4B | +0.005326 | [−0.01200, +0.02171] | 4 / 0 / 4 |
| 8B | +0.000125 | [−0.01496, +0.01589] | 5 / 0 / 3 |

### 로컬 오차와 전체 모델 NLL

| 모델 | Attention 오차 최소 H | 해당 오차 | 검증 NLL 최소 H | 사후 Test PPL 최소 H | 사후 최저 Test PPL |
|---|---:|---:|---:|---:|---:|
| 1.7B | 7 | 5.6578% | 9 | 9 | 19.3136 |
| 4B | 2 | 3.1845% | 10 | 9 | 16.7326 |
| 8B | 1 | 3.0907% | 11 | 8 | 12.1652 |

세 모델 모두 레이어별 평균 오차가 가장 작은 예산과 검증 NLL이 가장 낮은 예산이 달랐다. 8B에서는 검증으로 선택한 H=11의 Test PPL이 12.3252였고 H=8의 Test PPL은 12.1652였다. 전체 예산을 검증한 결과도 H=11을 선택하므로, 이 차이는 검증과 Test에서 예산의 순위가 달라진 사례다. 마지막 두 열은 사후 진단용이며 Test 결과로 선택을 바꾸지 않았다.

![DP 예산별 검증·Test PPL과 검증에서 선택된 배치](budget_sweep.png)

## 예산 탐색 결과

| 모델 | CTF 조회 순서 H | 조회 수 | CTF 선택 H | 전수 선택 H | 전수 대비 검증 PPL 손실 | 전수 선택 Test PPL |
|---|---:|---:|---:|---:|---:|---:|
| 1.7B | 0, 5, 9 → 7 → 8 | 5/10 | 9 | 9 | 0.0000% | 19.3136 |
| 4B | 0, 6, 12 → 9 → 7, 11 → 8, 10 | 8/13 | 10 | 10 | 0.0000% | 16.8220 |
| 8B | 0, 6, 12 → 9 → 10 → 11 | 6/13 | 11 | 11 | 0.0000% | 12.3252 |

CTF는 36개 중 19개를 조회해 세 모델의 검증 최저점을 모두 찾았다. 전수 비교 대비 조회 수가 47.2% 줄었다. 이번 검증에서는 모든 후보의 NLL을 확보한 뒤 각 탐색법의 조회 과정을 재현했으므로 이 수치를 GPU 실행시간 절감률로 환산할 수 없다.

### 검증 문서 구성에 따른 안정성

검증 8문서 중 4문서씩 뽑는 70개 조합에서 각 탐색법이 해당 조합의 전수 1위를 찾은 횟수다. 손실은 해당 부분집합의 전수 최저 PPL 대비 CTF의 상대 증가율이다. 부분집합끼리 문서가 겹친다.

| 모델 | CTF | 이진탐색 | 초기 최선 인접 | 초기 상위 둘 인접 | 평균 손실 | 최대 손실 |
|---|---:|---:|---:|---:|---:|---:|
| 1.7B | 65 | 40 | 37 | 50 | 0.020% | 0.743% |
| 4B | 54 | 39 | 24 | 30 | 0.123% | 1.139% |
| 8B | 59 | 13 | 55 | 62 | 0.065% | 0.915% |

## 최종 레이어 목록

각 모델의 CTF 선택 배치다. 레이어 번호는 0부터 시작하고 표에 없는 레이어는 모두 Low다. 레이어별 오차표에서 선택한 정밀도를 파란색(High), 주황색(Medium), 회색(Low)으로 표시했다.

| 모델 | High | Medium | Low 개수 |
|---|---:|---:|---:|
| [1.7B](qwen3_1_7b/selected_plan.json) | 0, 1, 2, 3, 4, 5, 6, 7, 10 | 26 | 18 |
| [4B](qwen3_4b/selected_plan.json) | 0, 1, 4, 5, 6, 8, 10, 11, 30, 35 | 2, 3, 7, 9, 12, 25 | 20 |
| [8B](qwen3_8b/selected_plan.json) | 0, 1, 4, 5, 6, 8, 10, 11, 25, 28, 30 | 2, 3, 7 | 22 |

[1.7B 전체 배치](qwen3_1_7b/layer_allocation.png) · [1.7B 레이어별 오차표](qwen3_1_7b/layer_error_table.png) · [1.7B 문서별 NLL](qwen3_1_7b/document_nll.csv)

[4B 전체 배치](qwen3_4b/layer_allocation.png) · [4B 레이어별 오차표](qwen3_4b/layer_error_table.png) · [4B 문서별 NLL](qwen3_4b/document_nll.csv)

[8B 전체 배치](qwen3_8b/layer_allocation.png) · [8B 레이어별 오차표](qwen3_8b/layer_error_table.png) · [8B 문서별 NLL](qwen3_8b/document_nll.csv)

## 배치와 예산을 고르는 방법

1. **오차표를 모델당 한 번 만든다.** Calibration 8문서의 동일한 Q/K/V로 계산한 FP16-KV 기준 출력과 세 정밀도의 Attention 출력을 비교한다. 각 레이어에서 문서별 제곱오차의 합을 참조 출력 제곱합에 $10^{-12}$을 더한 값으로 나눈다. 각 모델에서 이 오차표 하나를 모든 예산에 공통으로 사용한다.
2. **각 예산에서 DP로 정밀도를 함께 정한다.** High(H)는 K8/V4, Medium(M)은 K4/V4, Low(L)는 K4/V2다. 한 레이어에는 한 가지 정밀도만 준다. 레이어별 오차의 합을 최소화하며, 같은 점수면 레이어 번호순으로 나열한 (K,V) 배열이 사전순으로 앞서는 배치를 쓴다. 레이어별 두 승격 이득은 배치 해석에만 사용한다.
3. **예산 선택은 전체 모델의 검증 NLL로 한다.** Coarse-to-Fine(CTF)은 High 개수의 최솟값, 중간값(올림), 최댓값부터 시작한다. 지금까지 가장 낮은 NLL을 보인 지점과 양옆의 가장 가까운 평가 지점 사이에 빈 구간이 있으면 중간점을 추가한다. 반정수는 현재 최선에서 멀어지는 쪽으로 반올림한다. 더 조회할 지점이 없으면 종료하며 동률에서는 작은 H를 택한다.
4. **전수 탐색으로 검산한다.** 이번에는 모든 H를 채점한 뒤, CTF가 각 단계에서 이미 조회한 검증 점수만 볼 수 있도록 탐색을 재현했다. CTF와 전수 탐색의 결과를 모두 고정한 뒤 Test를 집계했다. 두 선택이 다를 때도 주 평가 대상은 사전에 정한 CTF다.

```mermaid
flowchart TD
    A["Calibration 8문서의 레이어별 Attention 오차표"] --> B["평균 4bit를 만족하는 H·M·L 개수 계산"]
    B --> C["예산마다 DP로 오차 합이 최소인 배치 1개 생성"]
    C --> D["검증 NLL로 Coarse-to-Fine 탐색"]
    C --> E["같은 후보 전체를 검증 NLL로 비교"]
    D --> F["주 선택과 전수 선택을 각각 고정"]
    E --> F
    F --> G["별도 Test 8문서에서 NLL과 PPL 비교"]
```

### DP가 최소화하는 값

레이어 수를 $N$이라고 하면 평균 4bit를 충족하는 조건은 다음과 같다.

$$
H+M+L=N,\qquad 12H+8M+6L=8N
\quad\Rightarrow\quad M=N-3H,\quad L=2H.
$$

평균 K는 $4+4H/N$, 평균 V는 $4-4H/N$이다. 가능한 H는 $0$부터 $\lfloor N/3\rfloor$까지다. 레이어별 오차를 $E_i(t)$로 두면 처음 $i$개 레이어에서 High $h$개, Medium $m$개를 사용한 최소 오차 합은 다음과 같다.

$$
D_i(h,m)=\min\begin{cases}
D_{i-1}(h,m)+E_i(L)\\
D_{i-1}(h,m-1)+E_i(M)\\
D_{i-1}(h-1,m)+E_i(H).
\end{cases}
$$

초기값은 $D_0(0,0)=0$이며 불가능한 상태는 무한대다. 구현에서는 [기존 할당 함수](../../select_mixed_layers.py)를 재사용해 K8 개수를 $H$, V4 개수를 $H+M$으로 제한하고 K8/V2를 제외한다. 표는 오차 합을 레이어 수로 나눈 평균을 %로 표시한다. **최소화가 보장되는 것은 고정된 예산에서의 로컬 오차 합이다.** 전수 탐색도 각 예산의 DP 대표 배치 하나씩만 비교한다.

### 평가 조건과 범위

- Qwen3 W4A16, RTX 3090의 기존 GPU 평가기, CL1024, AR128, Tile256. K8은 Structured PU-K8, K4·V4·V2는 Lloyd–Max다. Dense QR, norm correction, FP16 effective scale, current-KV 압축 정책은 유지했다. HTP 실기기 지연시간은 측정하지 않았다.
- WikiText-2 raw train 문서에서 모델별 calibration·validation·test 각 8문서를 썼다. 한 모델 안에서 세 집합은 문서와 토큰 시퀀스의 해시가 모두 다르다. 1.7B의 Test 문서는 4B·8B와 다르다. 앞선 실험에서 이미 사용한 문서이므로 새로운 독립 표본에서의 성능은 별도로 확인해야 한다.
- 문서마다 teacher forcing으로 1,023개 정답 토큰을 채점했다. 평균 NLL은 8문서의 NLL 합을 8,184로 나눈 값이며 PPL은 그 지수다. ΔNLL은 DP에서 비교 대상을 뺀 값이다. 같은 문서를 짝지어 20,000회 복원 추출한 평균 차이의 2.5·97.5 백분위를 표시했다. 시드는 42다. 여러 후보를 비교한 탐색적 구간이며 다중 비교 보정은 하지 않았다.
- 인덱스 평균은 K 또는 V 값당 4bit다. 128차원 벡터마다 FP16 scale 1개를 포함하면 값당 4.125bit다. 각 배치로 생성한 KV 캐시 할당량은 CL1024에서 1.7B 28.875 MiB, 4B·8B 37.125 MiB다. 가중치와 실행 버퍼는 이 수치에 포함하지 않았다.

### 검증 범위

- 36개 예산을 검증과 Test 각 8문서에서 평가한 576건과 Early·Fixed 대조군 96건을 포함해 문서별 기록 672건을 집계했다. 모델·배치·입력 토큰이 일치하는 점수는 재사용했다.
- 문서별 기록 672건 중 640건은 동일 조건의 기존 점수이고 32건은 8B에서 추가로 측정한 점수다. 자료 정리 후 672건을 다시 대조했으며, 새 추론 없이 같은 배치와 NLL·PPL을 재현했다. 현재 파일 해시는 정리 후의 기록을 가리키며 측정 당시 평가 ID는 `protocol.json`의 `original_evaluation_sha256`에 보존했다.
- 각 모델의 레이어별 오차표로 DP 배치를 만들고, 각 정밀도에 지정한 개수만큼 자리를 배정하는 선형 할당 문제로 검산했다. 36개 예산 모두에서 두 해법의 최소 오차가 같았다.
- 모델별 입력 토큰 해시, 배치별 설정 해시, 문서당 채점 토큰 수, 평균 NLL과 PPL, 검증 NLL로 재현한 CTF 및 전수 선택 결과를 대조했다.

## 재현

[평가 조건과 입력 해시](protocol.json) · [전체 배치 비교](summary.csv) · [탐색 경로](search.csv) · [짝지은 NLL 비교](paired.csv) · [문서별 차이](test_deltas.csv) · [4문서 부분집합 요약](stability.csv) · [조합별 결과](stability_subsets.csv)

모델별 폴더의 `layers.csv`에 입력 오차표가 있고 `plans.json`에 전체 H의 정밀도와 설정 해시가 있다. `selected_plan.json`은 CTF 선택, `exhaustive_plan.json`은 전수 선택이다. `comparison.csv`와 `document_nll.csv`에는 전체·문서별 점수가 있다. `windows.json`, `calibration_identity.json`, `evaluation_identity.json`에서 사용한 입력과 계산 경로를 확인할 수 있다.

아래 명령은 저장소 루트에서 실행한다. 평가에는 W4A16 그래프, 원시 오차 집계, 입력 토큰 및 동일한 CUDA 환경이 필요하다. 원시 결과와 실행 로그의 로컬 보관 경로는 `/mnt/d/ai-hub-models/binaries/turboquant/dp_sweep_20261226/`이다. 이미 존재하는 점수는 검증한 뒤 재사용한다.

```bash
p=scripts/llm/turboquant
export PYTHONPATH="src:$p"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
venv/bin/python "$p/dp_sweep_plans.py"
for model in qwen3_1_7b qwen3_4b qwen3_8b; do
    venv/bin/python "$p/dp_sweep_evaluate.py" "$model" || break
done
```

저장소의 CSV·JSON으로 분석표와 그래프, Excel을 다시 만드는 단계는 GPU 없이 실행할 수 있다.

```bash
p=scripts/llm/turboquant
export PYTHONPATH="src:$p"
venv/bin/python "$p/dp_sweep_report.py"
venv/bin/python "$p/dp_sweep_figures.py"
venv/bin/python "$p/dp_sweep_workbook.py"
CUDA_VISIBLE_DEVICES='' venv/bin/python -m pytest -q \
  src/qai_hub_models/test/test_models/test_turboquant_dp_sweep*.py
```
