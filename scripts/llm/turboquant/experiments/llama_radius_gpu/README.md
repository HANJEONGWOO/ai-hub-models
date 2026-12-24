# Llama 3B·8B의 K5/V3 Fixed 주변 예산과 전체 모델 품질

두 모델에서 다섯 후보 중 검증 NLL이 가장 낮은 배치는 **−2**였다. 이 배치의 새 test PPL은 Fixed 대비 3B에서 0.14% 높고 8B에서 0.27% 낮았다. 두 모델 모두 문서별 NLL 차이의 95% 구간이 0을 포함했다. 이번 표본에서 N=2 탐색이 Fixed보다 일관되게 유리하다는 근거는 부족하다.

## 전체 모델 NLL과 PPL

Validation 열에서는 다섯 후보 중 사전 규칙으로 선택한 배치를, test 열에서는 대조군까지 포함한 일곱 배치 중 관측 최솟값을 굵게 표시했다. Test 변화율은 같은 모델의 Fixed 대비 PPL 변화로 음수일 때 개선이다. H/M/L은 K8/V4, K4/V4, K4/V2의 레이어 수다. 로컬 오차는 별도 calibration에서 측정한 FP16-KV 기준 Attention 출력 상대 제곱오차다.

![모델별 검증과 test PPL 및 Fixed 대비 변화율](quality_comparison.png)

### Llama 3.2 3B Instruct

| 배치 | H/M/L | 로컬 오차 | Validation NLL | Validation PPL | Test NLL | Test PPL | Test PPL 변화율 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| −2 | 5/13/10 | 3.375% | **2.543860** | **12.7287** | 2.662519 | 14.3323 | +0.14% |
| −1 | 6/10/12 | 3.742% | 2.548171 | 12.7837 | 2.663756 | 14.3501 | +0.26% |
| Fixed (0) | 7/7/14 | 4.135% | 2.552086 | 12.8338 | **2.661136** | **14.3125** | 기준 |
| +1 | 8/4/16 | 4.541% | 2.558507 | 12.9165 | 2.662726 | 14.3353 | +0.16% |
| +2 | 9/1/18 | 4.978% | 2.562982 | 12.9745 | 2.671670 | 14.4641 | +1.06% |
| Early | 7/7/14 | 4.627% | 2.550224 | 12.8100 | 2.667865 | 14.4092 | +0.68% |
| K4/V4 | 0/28/0 | 1.928% | 2.544086 | 12.7316 | 2.672707 | 14.4791 | +1.16% |

### Llama 3.1 8B Instruct

| 배치 | H/M/L | 로컬 오차 | Validation NLL | Validation PPL | Test NLL | Test PPL | Test PPL 변화율 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| −2 | 6/14/12 | 3.296% | **2.102636** | **8.1877** | 2.279605 | 9.7728 | −0.27% |
| −1 | 7/11/14 | 3.574% | 2.104915 | 8.2064 | 2.277741 | 9.7546 | −0.46% |
| Fixed (0) | 8/8/16 | 3.889% | 2.105483 | 8.2111 | 2.282335 | 9.7995 | 기준 |
| +1 | 9/5/18 | 4.215% | 2.106494 | 8.2194 | 2.280724 | 9.7838 | −0.16% |
| +2 | 10/2/20 | 4.560% | 2.110365 | 8.2513 | 2.279821 | 9.7749 | −0.25% |
| Early | 8/8/16 | 4.428% | 2.101126 | 8.1754 | 2.292731 | 9.9019 | +1.04% |
| K4/V4 | 0/32/0 | 1.983% | 2.090668 | 8.0903 | **2.272829** | **9.7068** | −0.95% |

## 선택 결과와 해석

| 모델 | −2에서 H→M으로 바뀐 레이어 | L→M으로 바뀐 레이어 | Test ΔNLL (−2 − Fixed) | 문서 단위 95% 구간 | 개선 / 악화 문서 |
| --- | --- | --- | ---: | ---: | ---: |
| 3B | 7, 21 | 6, 17, 23, 25 | +0.001383 | [−0.00849, +0.00947] | 2 / 6 |
| 8B | 7, 12 | 16, 18, 21, 26 | −0.002731 | [−0.00968, +0.00373] | 4 / 4 |

- **3B**에서는 Fixed가 새 test에서 가장 낮은 PPL을 기록했다. K4/V4의 로컬 오차는 최소였지만 test PPL은 일곱 배치 중 가장 높았다. K4/V4와 Fixed의 평균 NLL 차이는 +0.011571이며 95% 구간은 [−0.00296, +0.02546]이다.
- **8B**에서는 다섯 후보 중 −1이 새 test에서 가장 낮았다. 대조군을 포함하면 K4/V4가 validation과 test에서 모두 가장 낮았다. K4/V4는 test 8문서 중 6개에서 Fixed보다 낮은 NLL을 기록했고, 평균 NLL 차이는 −0.009507이며 95% 구간은 [−0.01674, −0.00158]이다. 이 비교는 탐색적이며 여러 배치에 대한 보정은 적용하지 않았다.
- 두 모델 모두 Fixed와 Early는 H/M/L의 개수가 같다. Test에서 Fixed가 Early보다 낮은 PPL을 보였지만 validation에서는 Early가 더 낮았다. 로컬 오차와 특정 문서 집합의 NLL만으로 다른 문서의 배치 순위를 확정하기 어렵다. ±2 후보는 K/V 예산과 레이어 위치가 함께 바뀌므로 개별 요인이나 모델 크기만의 효과로 해석하기 어렵다.

[전체 결과 CSV](summary.csv) · [문서별 짝 비교 통계](paired_differences.csv) · [3B 출력 대조](llama_v3_2_3b_instruct/replay_check.json) · [8B 출력 대조](llama_v3_1_8b_instruct/replay_check.json)

2026년 12월 22일 3B 112건과 8B 15건을 측정했다. 12월 24일 8B의 기존 15건을 보존하고 나머지 97건을 이어서 측정했다. 입력 토큰, 평가기와 배치 해시를 확인하고 총 224건의 원시 NLL을 검산했다. 두 모델의 첫 검증 문서에서 첫 번째·가운데·마지막 레이어의 양자화 Attention 출력을 기존 네 조합 계산과 대조한 최대 절대오차는 0이었다. 관련 회귀·출력 비교 테스트 116개가 통과했다.

## 실험 설계

[Llama calibration 8문서의 레이어별 오차](../llama_kv_attention_gpu/README.md)를 사용해 [Qwen의 반경 2 실험](../radius_kv_gpu/README.md)과 같은 규칙으로 다섯 배치를 생성했다. High(H)는 PU-K8/V4, Medium(M)은 K4/V4, Low(L)는 K4/V2이다. K4·V4·V2에는 Lloyd–Max를 사용한다. 각 후보에서 K와 V를 합한 평균 저장 폭은 좌표 쌍당 8비트다.

**Fixed**는 H/M/L 개수를 각각 전체 레이어의 ¼, ¼, ½로 고정하고 FP16-KV 기준 로컬 Attention 출력의 상대 제곱오차 합을 최소화하는 위치를 동적 계획법으로 고른다. 각 레이어의 상대오차는 문서별 제곱오차를 합한 값을 같은 8문서의 참조 출력 에너지 합으로 나눈 값이다.

**Flexible (N=2)**은 Fixed를 중심으로 H를 −2, −1, 0, +1, +2개 조정한다. H를 하나 줄일 때 H 하나와 L 둘을 모두 M으로 바꾼다. H를 하나 늘릴 때 M 세 개에서 하나를 H로, 둘을 L로 바꾼다. 각 후보는 원래 Fixed에서 출발하며 조건을 충족하는 변경 중 오차 합이 가장 작은 배치를 택한다. ±1은 3개 레이어, ±2는 6개 레이어만 바꾼다. 0과 Fixed는 같은 한 번의 측정이다.

| H 변화 | 3B H/M/L | 3B 평균 K/V | 8B H/M/L | 8B 평균 K/V |
| ---: | ---: | ---: | ---: | ---: |
| −2 | 5/13/10 | 4.71/3.29 | 6/14/12 | 4.75/3.25 |
| −1 | 6/10/12 | 4.86/3.14 | 7/11/14 | 4.875/3.125 |
| 0 | 7/7/14 | 5/3 | 8/8/16 | 5/3 |
| +1 | 8/4/16 | 5.14/2.86 | 9/5/18 | 5.125/2.875 |
| +2 | 9/1/18 | 5.29/2.71 | 10/2/20 | 5.25/2.75 |

두 대조군은 다섯 후보의 선택 과정에서 제외했다. Early는 Fixed와 같은 개수를 앞에서부터 H, M, L 순서로 배정한다. K4/V4는 모든 레이어가 M이고, 이전 Llama의 개수 제한 없는 오차 최소화 결과와 같다. CL1024에서 같은 캐시 구현으로 확인한 전체 할당량은 모든 배치에서 3B 28.875 MiB, 8B 33 MiB다. 여기에는 벡터당 FP16 scale이 포함된다. 이 값은 GPU 평가 중 사용한 작업 메모리와 구별된다.

## 데이터와 판정

- WikiText-2의 8개 calibration 원문은 위치 선택에만 사용했다. Validation은 이전 Qwen 실험의 8개 원문을 Llama로 다시 토큰화했다. 네 번째 문서 *Ælfric of Abingdon*은 기존 위치에 1,004토큰이 남아 시작점을 UTF-8 바이트 569에서 475로 옮겼다. 나머지 일곱 문서는 원래 시작점을 유지했다.
- 새 test 8문서는 기존 실험 원문과 겹치지 않도록 사전 고정했다. Validation과 test 모두 WikiText-2 공식 train 분할에서 뽑았으며 이 실험의 배치 선택에 대해 분리했다. 모델 사전학습 데이터와 중복되는지는 알 수 없다. 두 Llama의 입력 토큰 ID는 문서별로 동일하다. [문서·토큰·데이터 해시](data_manifest.json)
- RTX 3090의 W4A16 그래프 재현 평가기에서 동일한 가중치와 양자화 설정을 사용했다. 각 레이어에서 선택한 정밀도의 Attention 출력을 다음 연산으로 전달한다. Dense QR, 현재 KV 양자화, norm correction, FP16 scale과 반올림, AR128 및 Tile256을 유지한다. 일부 누산은 FP32이므로 기기 HTP와 결과가 달라질 수 있다.
- Teacher forcing으로 문서당 1,024토큰 중 첫 토큰을 제외한 1,023개를 채점한다. 배치와 분할별로 NLL 합을 8,184로 나눠 평균 NLL을 얻고, 그 지수로 PPL을 계산한다. 두 값 모두 낮을수록 좋다.
- 모델별로 다섯 후보 중 validation NLL이 최소인 배치를 선택한다. 동률이면 H 변동 폭의 절댓값이 작은 배치, 이어 부호 있는 변동 값이 작은 배치를 우선한다. 선택 기록과 검증 점수 해시를 저장한 뒤 test를 시작한다. Test에서도 비교를 위해 다섯 후보와 대조군 두 개를 모두 한 번씩 채점한다. 이 결과로 선택을 바꾸지 않는다.
- 같은 문서에서 구한 평균 NLL 차이를 8문서 단위로 짝지어 20,000회 복원 표집하고 2.5·97.5 백분위수를 구한다(NumPy seed 42). 구간은 이 문서 표본에서의 변동성을 나타낸다. 후보마다 동일한 문서와 표집 인덱스를 사용한다. 여러 후보 간 탐색적 비교에 대한 다중 검정 보정은 적용하지 않았다.

## 상세 파일

| 모델 | 배치와 변경 레이어 | 검증 선택 | 배치별 집계 | 문서별 점수 및 해시 |
| --- | --- | --- | --- | --- |
| Llama 3.2 3B Instruct | [plans.json](llama_v3_2_3b_instruct/plans.json) | [selection.json](llama_v3_2_3b_instruct/selection.json) | [comparison.csv](llama_v3_2_3b_instruct/comparison.csv) | [document_nll.csv](llama_v3_2_3b_instruct/document_nll.csv) |
| Llama 3.1 8B Instruct | [plans.json](llama_v3_1_8b_instruct/plans.json) | [selection.json](llama_v3_1_8b_instruct/selection.json) | [comparison.csv](llama_v3_1_8b_instruct/comparison.csv) | [document_nll.csv](llama_v3_1_8b_instruct/document_nll.csv) |

## 재현 명령

저장소 루트에서 기존 Llama W4A16 split, calibration 및 Qwen 평가 문서 아카이브를 사용한다. 로컬 원시 점수는 아래 실행 폴더의 모델별 `nll/<split>/<plan>/`에 저장된다. 같은 설정으로 재실행하면 해시가 일치하는 점수는 재사용한다. 그래프 복원에 필요한 버전은 [기존 Llama 실험](../llama_kv_attention_gpu/README.md)에 기록했다.

```bash
run_dir=/mnt/d/ai-hub-models/binaries/turboquant/llama_radius_20261222
scripts_dir=scripts/llm/turboquant
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=src
venv/bin/python "$scripts_dir/llama_radius_data.py" --root "$run_dir"
venv/bin/python "$scripts_dir/llama_radius_plans.py" --root "$run_dir"
export PYTHONPATH="$HOME/.cache/llama_kv_attention_20261208/export-deps:src"
for model in llama_v3_2_3b_instruct llama_v3_1_8b_instruct; do
    venv/bin/python "$scripts_dir/llama_radius_evaluate.py" --root "$run_dir" --model-id "$model"
done
PYTHONPATH=src venv/bin/python "$scripts_dir/llama_radius_report.py" --root "$run_dir"
```
