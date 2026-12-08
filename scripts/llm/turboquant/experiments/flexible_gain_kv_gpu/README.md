# Qwen3의 고정·가변 K/V 배치와 전체 모델 품질

같은 평균 8비트 KV 캐시에서 **test PPL은 1.7B에서 Fixed와 Flexible이 동률이고, 4B·8B에서는 Fixed가 가장 낮았다.** Flexible은 4B와 8B의 calibration Attention 출력 오차를 더 줄였지만, Fixed보다 test PPL이 각각 1.28%, 1.37% 높았다. Early는 세 모델 모두 validation PPL이 가장 낮았다.

## 전체 모델 NLL과 PPL

NLL은 정답 토큰당 평균(nats/token)이며, NLL·PPL 모두 낮을수록 좋다. 같은 모델에서 split별 최저 PPL을 굵게 표시했다.

| 모델 | 배치 | Calibration Attention 오차 (%) | Validation NLL | Validation PPL | Test NLL | Test PPL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1.7B | Early | 6.1761 | 2.802460 | **16.4852** | 2.976322 | 19.6155 |
| 1.7B | Fixed | 5.6578 | 2.808654 | 16.5876 | 2.969695 | **19.4860** |
| 1.7B | Flexible | 5.6578 | 2.808654 | 16.5876 | 2.969695 | **19.4860** |
| 4B | Early | 4.7542 | 2.595692 | **13.4059** | 2.822705 | 16.8223 |
| 4B | Fixed | 4.2772 | 2.595804 | 13.4074 | 2.817361 | **16.7326** |
| 4B | Flexible | 3.1845 | 2.611091 | 13.6139 | 2.830121 | 16.9475 |
| 8B | Early | 4.8002 | 2.280288 | **9.7795** | 2.512513 | 12.3359 |
| 8B | Fixed | 4.3089 | 2.285198 | 9.8276 | 2.511522 | **12.3237** |
| 8B | Flexible | 3.0907 | 2.282986 | 9.8059 | 2.525107 | 12.4922 |

![모델과 배치별 전체 모델 NLL 변화 및 PPL](quality_comparison.png)

| 모델 | Test NLL 차이 (Flexible − Fixed) | 문서 단위 paired bootstrap 95% 구간 | Flexible의 test PPL 변화율 | Flexible이 개선 / 동률 / 악화된 문서 |
| --- | ---: | ---: | ---: | ---: |
| 1.7B | 0 | 동일 배치 | 0% | 0 / 8 / 0 |
| 4B | +0.012760 | [−0.01933, +0.04039] | +1.28% | 3 / 0 / 5 |
| 8B | +0.013586 | [−0.00374, +0.03192] | +1.37% | 2 / 0 / 6 |

4B는 validation과 test 양쪽에서 Flexible이 Fixed보다 나빴다. 8B는 validation에서 Flexible의 PPL이 0.22% 낮았지만 test에서는 반대였다. 4B·8B의 test 구간은 모두 0을 포함한다. 문서 8개의 동일 입력 쌍을 파일 이름 순으로 놓고 시드 42로 20,000회 복원 표집해 NLL 차이의 2.5·97.5 백분위를 계산했다.

Flexible의 개수·위치 조합은 두 대형 모델 모두에서 calibration의 평균 로컬 오차를 실제로 줄였다. 이 목표는 동일한 FP16-KV 기준 입력에서 각 레이어가 만든 오차를 같은 비중으로 합산한다. 전체 모델 NLL에는 변경된 출력이 다음 레이어를 거쳐 최종 토큰 확률에 미치는 영향도 들어간다. 두 지표의 순위가 달라졌다는 사실은 확인했지만, 여러 레이어에서 K와 V 비트를 동시에 바꿨으므로 특정 레이어의 K8 감소가 원인인지는 이 비교만으로 분리할 수 없다.

[전체 비교 CSV](summary.csv) · 문서별 NLL [1.7B](qwen3_1_7b/document_nll.csv), [4B](qwen3_4b/document_nll.csv), [8B](qwen3_8b/document_nll.csv)

## 무엇을 비교했는가

| 배치 | 정밀도별 개수 | 위치 선택 |
| --- | --- | --- |
| Early | High ¼, Medium ¼, Low ½ | 앞에서부터 High, Medium, Low 순서로 배정 |
| Fixed Relative Attention Output Error | Early와 동일 | 동일한 레이어 입력에서 FP16-KV 대비 상대 제곱오차의 합을 최소화 |
| Flexible Relative Attention Output Error | 평균 K+V=8비트 조건에서 모델별 선택 | Fixed와 같은 오차로 개수와 위치를 함께 선택 |

High는 Structured K8/V4, Medium은 K4/V4, Low는 K4/V2이며 K4·V4·V2에는 Lloyd–Max를 사용했다. High, Medium, Low 개수를 각각 H, M, L이라 하면 총 레이어 수 N에 대해 3H+M=N, L=2H다. 따라서 Medium 3개와 High 1개·Low 2개의 저장 비용은 같다. Flexible은 calibration 8문서의 로컬 오차만으로 각 모델의 마스크를 확정했다. 세 배치 모두 같은 모델 가중치, 회전, norm correction, FP16 scale, current-KV 정책을 사용한다.

| 모델 | Fixed 고/중/저 | Flexible 고/중/저 | Flexible 평균 K/V 비트 | CL1024 캐시 할당량 (3개 배치 공통) |
| --- | ---: | ---: | ---: | ---: |
| 1.7B | 7/7/14 | 7/7/14 | 5.00 / 3.00 | 28.875 MiB |
| 4B | 9/9/18 | 2/30/4 | 4.22 / 3.78 | 37.125 MiB |
| 8B | 9/9/18 | 1/33/2 | 4.11 / 3.89 | 37.125 MiB |

1.7B의 Fixed와 Flexible은 레이어별 정밀도까지 동일하다. 4B에서 Flexible은 0·5번만 High, 17·18·20·27번을 Low로 선택했고, 8B에서는 0번만 High, 17·18번을 Low로 선택했다. 나머지 레이어는 모두 Medium이다. Fixed와 비교해 등급이 바뀐 레이어는 4B 21개, 8B 24개다.

## 품질 측정 조건

RTX 3090에서 기존 W4A16 GPU 평가기로 배치별 전체 모델을 teacher forcing으로 평가했다. 레이어별 오차가 후속 레이어를 거쳐 다음 토큰 예측에 미치는 효과를 포함한다. 내보낸 가중치와 고정 양자화 파라미터를 사용했으며 일부 연산은 GPU의 FP32 누산으로 HTP를 근사한다.

각 모델 안에서 세 배치에 동일한 WikiText-2 validation 8문서와 test 8문서를 사용했다. CL1024에서 문서당 다음 토큰 1,023개를 채점하고 전체 NLL 합을 split당 8,184로 나눈 뒤 지수를 취해 PPL을 계산했다. 세 모델의 validation 입력은 같고 test는 4B·8B끼리 같다. 1.7B test는 별도의 8문서다. Test 문서는 calibration과 분리했지만 과거 실험에서 이미 사용했다. 새 결과의 해석은 이 문서와 GPU 평가 조건에 한정한다. [기존 고정 배치 실험](../gain_kv_gpu/README.md)

144개 문서·배치 점수 중 4B와 8B의 Flexible 16건씩을 새로 측정했고 112건은 이전 점수를 검증해 재사용했다. 집계에 사용한 144건 전부에 대해 모델·배치·토큰 및 원시 결과의 해시를 검증했고 문서별 NLL에서 PPL을 다시 계산했다.

## 재현

이전 GPU 실험 아카이브에 있는 모델과 입력을 사용한다. 마스크 생성 시 calibration, 코덱 설정, 토큰과 기존 계획 파일의 해시를 확인한다. 평가기는 모델과 토큰, 전체 마스크가 일치하는 과거 점수를 검증해 재사용하고 나머지 입력을 GPU에서 채점한다. 문서별 결과에는 입력 해시, 정답 토큰 수, NLL 합 및 원시 결과의 해시가 포함된다. [프로토콜](protocol.json)

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
scripts_dir=scripts/llm/turboquant
run_dir=/mnt/d/ai-hub-models/binaries/turboquant/flexible_gain_kv_20261206
venv/bin/python "$scripts_dir/flexible_gain_plans.py" --root "$run_dir"
for model in qwen3_1_7b qwen3_4b qwen3_8b; do
    venv/bin/python "$scripts_dir/flexible_gain_kv_evaluate.py" --model-id "$model" --root "$run_dir/$model"
done
venv/bin/python "$scripts_dir/flexible_gain_report.py"
```
