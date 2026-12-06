# Qwen3-1.7B의 Attention 오차순 K/V 배치

**오차순 배치는 Early보다 평균 로컬 Attention 오차를 0.4255%p 줄였지만, test PPL은 19.6155에서 20.1993으로 2.98% 높아졌다.** Validation과 test 모두 Early의 전체 모델 NLL이 낮았다.

Qwen3-1.7B W4A16의 28개 레이어에 고정밀(K8/V4) 7개, 중간정밀(K4/V4) 7개, 저정밀(K4/V2) 14개를 배정했다. Early는 이 순서로 앞에서부터 배치한다. 비교 대상은 세 등급의 개수를 똑같이 유지하면서 각 레이어의 저정밀 Attention 출력 오차로 위치를 정한다. 두 배치 모두 평균 K5/V3이고, CL1024 캐시 형식의 할당량은 28.875 MiB다.

## 성능 비교

| 지표 | Early | 오차순 | 오차순 − Early |
| --- | ---: | ---: | ---: |
| Calibration 평균 Attention 상대 제곱오차 | 6.1761% | 5.7506% | −0.4255%p |
| Validation NLL (nats/token) | 2.802460 | 2.822943 | +0.020482 |
| Validation PPL | 16.4852 | 16.8263 | +0.3411 (+2.07%) |
| Test NLL (nats/token) | 2.976322 | 3.005647 | +0.029326 |
| Test PPL | 19.6155 | 20.1993 | +0.5838 (+2.98%) |

오차순 배치의 NLL이 더 낮은 문서는 validation 2/8개, test 1/8개였다. 두 배치를 같은 문서에서 비교했으며 Early는 모델·평가기·입력 토큰과 원시 점수의 해시가 일치하는 기존 GPU 결과 16건을 재사용했다. 오차순 배치의 16건은 새로 측정했다. 10개 레이어의 정밀도가 동시에 바뀌어 특정 레이어나 K·V 중 어느 변경에서 NLL 차이가 발생했는지는 이 비교로 분리할 수 없다.

![16개 문서별 오차순 배치와 Early의 NLL 차이 및 전체 PPL](quality_comparison.png)

[측정 결과 CSV](comparison.csv) · [문서별 점수 CSV](document_nll.csv) · [평가기 및 입력 해시](scoring_identity.json)

## 레이어 선택

RTX 3090에서 동일한 W4A16 모델의 FP16-KV 기준 궤적으로 수집한 WikiText-2 calibration 8문서의 기존 통계를 사용했다. 각 레이어의 같은 Q/K/V로 계산한 K4/V2 출력을 FP16-KV 출력과 비교했다. 해당 레이어의 모든 문서·query·head·좌표에서 제곱오차를 합하고, 같은 위치의 기준 출력 제곱합으로 나눠 백분율을 구했다. 이 값이 큰 순서로 1–7위는 고정밀, 8–14위는 중간정밀, 15–28위는 저정밀로 고정했다. 동점은 레이어 번호가 작은 순서로 처리한다. 배치를 적용할 때 모델의 실행 순서는 원래 레이어 순서와 같다. [GPU calibration 원자료](../relative_kv/attention_by_depth/layers.csv)

| 정밀도 | K/V | Early 레이어 (0-based) | 오차순 배치 레이어 (왼쪽부터 오차가 큰 순서) |
| --- | --- | --- | --- |
| 고정밀 | K8/V4 | 0–6 | 5, 0, 1, 3, 4, 2, 7 |
| 중간정밀 | K4/V4 | 7–13 | 10, 6, 9, 27, 15, 25, 26 |
| 저정밀 | K4/V2 | 14–27 | 23, 20, 24, 11, 14, 19, 21, 8, 12, 17, 22, 18, 13, 16 |

10번 레이어의 K4/V2 오차는 18.97%로 8위다. 마지막 고정밀 자리는 21.48%를 기록한 7번 레이어가 차지했다. Early와 등급이 달라진 레이어는 총 10개다.

![K4/V2 오차 순위와 실제 모델 깊이에서 Early 및 오차순 배치의 비교](layer_allocation.png)

[28개 레이어별 오차와 배정](layers.csv) · [배치 및 설정 해시](plans.json)

## 평가 조건

K8은 2구간 Structured K8, K4·V4·V2는 Lloyd–Max를 사용했다. 기존 Dense QR, norm correction, FP16 effective scale 및 current-KV 정책을 유지했다. RTX 3090의 기존 W4A16 전체 모델 평가기에서 문서마다 teacher forcing으로 정답 토큰의 NLL을 구했다. Validation 8문서와 test 8문서는 이전 1.7B 그룹 배치 실험과 동일한 입력이다. 두 집합은 calibration과 분리했고, 이번 배치는 두 집합의 점수를 보기 전에 고정했다. Test는 과거 실험에서 이미 평가한 문서다. [이전 실험 조건](../group_kv_budget/README.md)

각 split의 총 NLL을 8,184개 정답 토큰(8 × 1,023)으로 나누고 지수를 취해 PPL을 구했다. 배치의 평균 로컬 오차는 레이어마다 실제로 배정한 정밀도의 calibration 오차를 선택해 28개 레이어에 동일한 가중치를 준 값이다. 전체 모델의 NLL에는 앞선 레이어에서 발생한 변화가 이후 레이어를 거쳐 최종 예측에 미치는 영향도 포함된다.

## 재현

저장소 루트에서 기존 실험의 W4A16 자산과 문서별 점수가 있는 환경으로 실행한다. 같은 경로를 다시 실행하면 해시를 확인한 기존 결과를 재사용한다. 원시 문서별 결과는 `$run_dir/nll/`에 저장한다.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
scripts_dir=scripts/llm/turboquant
run_dir=/mnt/d/ai-hub-models/binaries/turboquant/ranked_kv_20261206
venv/bin/python "$scripts_dir/ranked_kv_plans.py" --root "$run_dir"
venv/bin/python "$scripts_dir/ranked_kv_evaluate.py" --root "$run_dir"
venv/bin/python "$scripts_dir/ranked_kv_figures.py"
```
