# K4/V4와 Attention 출력 오차 기반 KV 비트 배분의 GPU PPL 비교

**Attention Output Error–Guided KV Bit Allocation**은 레이어별 Attention 출력 상대 제곱오차를 이용해 각 예산의 배치를 동적 계획법(DP)으로 정한다. 예산은 전체 모델의 검증 NLL을 기준으로 Coarse-to-Fine(CTF) 탐색을 통해 선택한다. 아래 표의 제안 방식은 기존 파일에서 `ctf` 또는 DP + CTF로 표기한 구성이다.

## 주 비교 · 모든 레이어 K4/V4와 모델별 선택 배치

| 모델 | K4/V4 PPL | 제안 방식 PPL | PPL 감소율 | 개선 문서 | ΔNLL 95% 구간 |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 25.2153 | 19.3136 | 23.41% | 8/8 | [−0.31098, −0.21792] |
| Qwen3-4B | 18.5277 | 16.8220 | 9.21% | 8/8 | [−0.14669, −0.05630] |
| Qwen3-8B | 12.6475 | 12.3252 | 2.55% | 6/8 | [−0.04293, −0.00952] |
| Llama 3.2 3B Instruct | 14.4791 | 14.3323 | 1.01% | 7/8 | [−0.02215, +0.00494] |
| Llama 3.1 8B Instruct | 9.7068 | 9.7068 | 0.00% | 8개 모두 동률 | 동일 배치 |

Qwen 세 모델에서 제안 방식의 PPL이 낮았고, 문서별 ΔNLL(제안 방식 − K4/V4)의 95% 구간이 모두 0보다 작았다. Llama 3B의 개선은 불확실하다. Llama 8B에서는 검증 단계에서 32개 레이어 모두 K4/V4인 후보를 선택했으므로 동일한 결과를 사용했다. 이 비교는 같은 캐시 용량에서 정밀도 조합과 레이어 위치, 예산 선택을 합친 효과를 보여 준다.

기존 GPU 측정 원본을 재집계했다. [Qwen의 h00](../dp_sweep_gpu/summary.csv)과 [Llama의 k4v4](../llama_radius_gpu/summary.csv)를 기준으로 각 모델의 [선택 배치](document_nll.csv)와 test 문서별 토큰 해시, 평가기, 1,023개 정답 토큰 및 캐시 바이트를 대조했다. 8문서의 NLL 합을 8,184로 나눠 지수화했으며 감소율은 반올림 전 PPL로 계산했다. [비교 CSV와 설정 해시](k4v4_vs_ctf.csv)

## 보조 비교 · 기존 PU-K8 및 고정 예산 DP

**기존 PU-K8 Odd 대비 DP + CTF의 테스트 PPL이 5개 모델에서 모두 낮았다.** Boundary 대비로는 4개 모델에서 낮았지만, Qwen3-8B에서 Boundary가 가장 낮았다. 기존 두 배치는 모두 K8/V2와 K4/V2를 절반씩 사용한다.

### 테스트 PPL

모델별 최저 PPL을 굵게 표시했다. 마지막 두 열은 DP + CTF의 PPL 감소율이다.

| 모델 | PU-K8 Odd | PU-K8 Boundary | DP Fixed | DP + CTF | Odd 대비 | Boundary 대비 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 23.7041 | 19.7741 | 19.4860 | **19.3136** | 18.52% | 2.33% |
| Qwen3-4B | 18.6220 | 17.7077 | **16.7326** | 16.8220 | 9.67% | 5.00% |
| Qwen3-8B | 12.7011 | **12.2100** | 12.3237 | 12.3252 | 2.96% | -0.94% |
| Llama 3.2 3B Instruct | 15.0794 | 14.9754 | **14.3125** | 14.3323 | 4.95% | 4.29% |
| Llama 3.1 8B Instruct | 10.1334 | 10.1108 | 9.7995 | **9.7068** | 4.21% | 4.00% |

![모델별 레이어 배치와 테스트 PPL](placements.png)

## CTF에서 검증 NLL로 선택한 배치

| 모델 | 평가한 예산 / 전체 | K8/V4 · K4/V4 · K4/V2 | 평균 K / V (bit) | 검증 NLL | 테스트 NLL | KV (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 5 / 10 | 9 / 1 / 18 | 5.286 / 2.714 | 2.805830 | 2.960807 | 28.875 |
| Qwen3-4B | 8 / 13 | 10 / 6 / 20 | 5.111 / 2.889 | 2.592817 | 2.822687 | 37.125 |
| Qwen3-8B | 6 / 13 | 11 / 3 / 22 | 5.222 / 2.778 | 2.258528 | 2.511647 | 37.125 |
| Llama 3.2 3B Instruct | 8 / 10 | 5 / 13 / 10 | 4.714 / 3.286 | 2.543860 | 2.662519 | 28.875 |
| Llama 3.1 8B Instruct | 6 / 11 | 0 / 32 / 0 | 4.000 / 4.000 | 2.090668 | 2.272829 | 33.000 |

## 문서별 일관성과 예산 탐색의 추가 효과

ΔNLL은 DP + CTF에서 비교 대상의 평균 NLL을 뺀 값이다. 음수이면 개선이다. 개선 문서 수는 전체 8문서에서 계산했다.

| 모델 | Boundary 대비 개선 문서 | Boundary 대비 ΔNLL [95% 구간] | Fixed 대비 개선 문서 | Fixed 대비 ΔNLL [95% 구간] | Fixed 대비 PPL 감소율 |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 6 / 8 | -0.02357 [-0.05351, +0.00683] | 7 / 8 | -0.00889 [-0.02136, +0.00552] | +0.885% |
| Qwen3-4B | 8 / 8 | -0.05131 [-0.06955, -0.03157] | 4 / 8 | +0.00533 [-0.01200, +0.02171] | -0.534% |
| Qwen3-8B | 3 / 8 | +0.00939 [-0.00968, +0.03156] | 5 / 8 | +0.00012 [-0.01496, +0.01589] | -0.012% |
| Llama 3.2 3B Instruct | 8 / 8 | -0.04389 [-0.06149, -0.02803] | 2 / 8 | +0.00138 [-0.00849, +0.00947] | -0.138% |
| Llama 3.1 8B Instruct | 8 / 8 | -0.04078 [-0.04804, -0.03319] | 6 / 8 | -0.00951 [-0.01674, -0.00158] | +0.946% |

![기준 배치별 DP + CTF의 테스트 PPL 감소율과 문서 단위 95% 구간](paired.png)

그림에서는 ΔNLL의 구간 양 끝을 100 × (1 − exp(ΔNLL))로 변환했다. 회색 구간은 0을 포함한다. 비교 대상마다 가로축 범위가 다르다.

## 해석

- **가장 강한 기존 기준은 Boundary였다.** 다섯 모델 모두 Odd보다 Boundary의 PPL이 낮았다. 특히 Qwen3-1.7B에서 DP + CTF의 PPL 감소율은 Odd 기준 18.52%에서 Boundary 기준 2.33%로 줄어든다. 동일한 K6/V2에서 위치만 바꿔도 큰 차이가 발생했다.
- **Boundary와 비교하면** Qwen3-4B와 두 Llama 모델에서는 8문서 모두 DP + CTF의 NLL이 더 낮았다. Qwen3-1.7B와 Qwen3-8B에서는 차이의 95% 구간이 0을 포함해 우열이 불확실하다. Qwen3-8B에서 Boundary가 더 좋았던 이유를 이 실험만으로 특정할 수 없다.
- **예산 탐색의 추가 이득은 제한적이었다.** Fixed 대비 DP + CTF의 PPL 차이는 모든 모델에서 1% 미만이다. Llama 3.1 8B에서만 ΔNLL의 95% 구간이 0을 제외했고, 이때 선택한 배치는 전체 K4/V4였다. 모델에 따라 V 배분을 높일 수 있는 탐색 범위가 유용할 가능성이 있다. 이 결과를 PU-K8 자체의 이득이나 DP만의 효과로 해석할 수는 없다.

## 비교 조건

모델마다 네 배치에 **같은 WikiText-2 문서 8개와 같은 1,024개 토큰 ID**를 적용했다. 문서별로 첫 토큰을 제외한 1,023개 정답 토큰을 teacher forcing으로 채점했다. 표의 PPL은 8문서의 NLL 합을 8,184로 나눠 지수화한 값이다. PPL 감소율은 `100 × (기준 PPL − 비교 PPL) / 기준 PPL`이다. 양수이면 개선이다.

| 배치 | K/V 조합 | 배분 기준 |
|---|---|---|
| PU-K8 Odd | K8/V2, K4/V2 | 0부터 센 홀수 레이어에 K8, 나머지에 K4 |
| PU-K8 Boundary | K8/V2, K4/V2 | 앞·뒤 ¼씩 K8, 가운데 ½에 K4 |
| DP Fixed | K8/V4, K4/V4, K4/V2 | 정밀도별 개수 ¼, ¼, ½을 고정하고 DP로 위치 선택 |
| DP + CTF | K8/V4, K4/V4, K4/V2 | 예산마다 DP로 위치 선택 후 검증 NLL로 예산 선택 |

- **기존 PU-K8 두 배치는 모든 레이어에 V2를 적용한다.** 전체 레이어 중 K8/V2와 K4/V2가 절반씩이므로 평균 K6/V2다. Qwen에서는 기존 배치 파일과 레이어 목록 및 설정 해시를 대조했고, Llama에서는 같은 규칙을 레이어 수에 맞춰 적용했다.
- DP에서 레이어 수가 N이고 K8/V4가 H개이면 K4/V4는 N−3H개, K4/V2는 2H개다. H는 0부터 ⌊N/3⌋까지 허용한다. 해당 개수를 만족하면서 calibration의 레이어별 FP16-KV 대비 Attention 출력 상대 제곱오차 합이 최소가 되는 배치를 찾는다. Fixed는 H=N/4로 평균 K5/V3이다.
- Coarse-to-Fine(CTF)은 양 끝과 가운데 H에서 시작한다. 검증 NLL이 가장 낮은 H를 기준으로 양옆의 가장 가까운 평가 지점까지 남은 구간을 이등분한다. 양옆에 미평가 정수가 없으면 종료하며 동률이면 H가 작은 배치를 고른다. 각 예산의 **전체 모델 검증 NLL**로 선택하고 test 점수로 배치를 변경하지 않는다. 전역 NLL 최소를 보장하지 않는다.
- Odd와 Boundary를 비교하면 고정 K6/V2에서 K8의 위치 효과를 볼 수 있다. 두 배치와 DP를 비교하면 K/V 예산, 허용 정밀도 조합, 위치가 함께 달라진다. Fixed와 CTF의 차이는 동일한 DP 배치 규칙에서 예산을 선택하는 단계가 추가된 효과다.
- RTX 3090에서 기존 W4A16 GPU 평가기, CL1024, AR128, Tile256, 현재 KV 압축, Dense QR, norm correction, FP16 effective scale을 유지했다. K8은 Structured PU-K8, K4·V2·V4는 기존 Lloyd–Max다. 추가 학습한 V 복원표를 적용하지 않았다. HTP 품질이나 실행시간은 이 표의 평가 범위에 포함되지 않는다.
- 총 인덱스 예산은 평균 K+V 8bit, 각 원소당 4bit다. 128차원 벡터마다 FP16 scale 하나를 포함하면 4.125bit다. KV 저장량은 네 배치 모두 같은 모델에서 실제로 생성한 CL1024 캐시의 할당 바이트로 검산했다. GPU의 작업 메모리와 모델 가중치는 제외한다.

## 데이터와 검증

[Qwen DP 실험](../dp_sweep_gpu/README.md)과 [Llama 이전 실험](../llama_radius_gpu/README.md)의 WikiText-2 raw train 분할을 사용했다. 모델별로 calibration, validation, test가 분리되어 있지만 이전 실험에서도 살펴본 test 자료다. Qwen3-1.7B, Qwen3-4B·8B, Llama 두 모델은 각각 다른 test 묶음을 사용한다. 배치끼리의 비교는 모델 안에서만 해석한다.

### 점수 출처와 재현성

- 최종 비교는 5모델 × 4배치 × 8문서로 160건이다. PU-K8 Odd와 Boundary 80건을 GPU에서 새로 측정했다. DP Fixed와 DP + CTF 80건은 같은 가중치·평가기, 레이어별 비트·설정 해시, 입력 토큰 해시가 일치하는 기존 GPU 원시 NLL을 대조해 집계했다. 문서별 CSV의 `source`와 `raw_sha256` 열에 각 점수의 출처와 파일 해시를 기록했다.
- 기존 DP 평가와의 일관성을 확인하기 위해 Qwen에서는 선택한 CTF의 첫 test 문서, Llama에서는 Fixed의 첫 validation 문서를 각 모델에서 새로 실행했다. 다섯 번 모두 기존 NLL 합과 정확히 일치했다. 교차 확인에 사용한 문서를 두 번 산입하지 않았다.
- Qwen은 이전 검증 탐색 이력을 확인해 동일한 예산을 사용했다. Llama는 기존 calibration 오차로 모든 예산의 DP 배치를 새로 구한 후 CTF를 실행했다. 3B는 10개 중 8개, 8B는 11개 중 6개 예산을 조회했다. 검증 112건 중 동일 배치 48건을 재사용하고 64건을 추가 측정했다. 예를 들어 8B H=10은 이전 +2 배치와 레이어 수만 같아 검증 8문서를 다시 채점했다.
- 검증 NLL은 Llama 3.2 3B에서 H=5가 2.543860으로 전체 K4/V4의 2.544086보다 근소하게 낮았다. Llama 3.1 8B에서 H=0의 2.090668이 탐색한 예산 중 최저였다. 따라서 8B의 DP + CTF는 **32개 레이어 모두 K4/V4**를 선택했다. 이 배치에는 PU-K8 레이어가 없다.

### 불확실성

95% 구간은 동일 문서의 두 방법 간 평균 토큰 NLL 차이를 구하고, 문서 8개를 쌍으로 20,000번 복원 추출해 계산했다. NumPy seed 42, 2.5·97.5 백분위를 사용했다. 표본이 작고 다중 비교 보정은 적용하지 않았다. 구간에 0이 포함되면 이 표본에서 개선 방향이 불확실하다.

[전체 NLL·PPL](summary.csv) · [문서별 점수와 출처](document_nll.csv) · [배치 간 차이와 신뢰구간](paired.csv) · [Llama 검증 점수](llama_validation.csv) · [레이어별 비트, 선택 순서, 설정 해시](manifest.json)

## 재현

저장소 루트에서 실행한다. GPU 평가에는 원본 W4A16 split 및 실행 그래프, 기존 실험의 보관 파일, 토큰과 CUDA 환경이 필요하다. 원시 측정값과 로그는 `/mnt/d/ai-hub-models/binaries/turboquant/dp_placement_20261228/`에 보관했다. 아래 명령은 별도 실행 폴더를 만든다. 8B Llama 측정 시에는 같은 그래프를 호스트에서 먼저 준비한 후 GPU로 옮겼다. 순차 실행 명령은 각 모델의 기본 로더를 사용한다.

```bash
set -e
p=scripts/llm/turboquant
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="src:$p"
run=$(mktemp -d /mnt/d/ai-hub-models/binaries/turboquant/dp_placement_XXXXXXXX)
for model in qwen3_1_7b qwen3_4b qwen3_8b; do
  venv/bin/python "$p/dp_placement_inputs.py" "$model" --root "$run"
  venv/bin/python "$p/dp_placement_qwen.py" "$model" --root "$run"
done
for model in llama_v3_2_3b_instruct llama_v3_1_8b_instruct; do
  PYTHONPATH="$HOME/.cache/llama_kv_attention_20261208/export-deps:$PYTHONPATH" \
    venv/bin/python "$p/dp_placement_llama.py" "$model" --root "$run"
done
venv/bin/python "$p/dp_placement_publish.py" --root "$run" --output "$run/report"
venv/bin/python "$p/dp_placement_figure.py" "$run/report"
```

문서별 NLL에서 통계만 재검산할 때는 GPU나 모델이 필요 없다. 원본 CSV와 결과가 다르면 기존 파일을 덮어쓰지 않고 중단한다.

```bash
p=scripts/llm/turboquant
venv/bin/python "$p/dp_placement_report.py" "$p/experiments/dp_placement_gpu"
```
