# Qwen3-4B·8B의 K5/V3 그룹 배치 비교

**4B의 validation NLL 최저 배치는 Early(H1_M2), 8B는 H1_M3였다.** 양쪽 모두 K8/V4는 첫 9개 레이어에 배치했다. K4/V4는 4B에서 9–17번, 8B에서 18–26번에 배치했다. 8B에서는 validation에서 선택한 H1_M3가 새 8문서에서도 Early 대비 PPL을 12.3359에서 12.2201로 낮췄다.

Qwen3-4B와 Qwen3-8B W4A16에서 평균 K5/V3를 유지하며 고정밀과 중간정밀을 어느 깊이에 두는지 비교했다. 두 모델 모두 36개 레이어여서 0–8번(G1), 9–17번(G2), 18–26번(G3), 27–35번(G4)으로 나눴다. 배치 이름에서 H는 K8/V4, M은 K4/V4, 나머지 두 그룹은 K4/V2다. 예를 들어 H1_M4는 처음에 K8/V4, 끝에 K4/V4를 주고 가운데 18개 레이어에는 K4/V2를 준다. 각 배치의 9개 K8과 18개 V4는 CL1024에서 **37.125 MiB**(인덱스 36 MiB와 FP16 scale 1.125 MiB)를 할당한다.

## Attention 출력 오차

![Qwen3-4B·8B의 36개 레이어별 FP16-KV 대비 출력 오차 및 9개 레이어 그룹 평균](attention_error.png)

같은 네 가지 K/V 상태 중 K4/V2는 두 모델 모두 0번 레이어에서 가장 큰 오차를 보였다(4B 43.10%, 8B 39.09%). G1의 K4/V2 평균도 각각 16.59%, 15.13%로 네 그룹 중 가장 높았다. 그림의 위 패널은 1%까지 선형, 1% 초과는 로그 축이다. 아래 패널은 공통 선형 축을 쓴다. [4B 레이어별 오차](qwen3_4b/layer_errors.csv) · [8B 레이어별 오차](qwen3_8b/layer_errors.csv)

![각 K5/V3 그룹 배치의 평균 로컬 오차](attention_by_placement.png)

행은 K8/V4를 쓸 그룹, 열은 K4/V4를 쓸 그룹이다. 4B에서 H1_M4는 Early(H1_M2)보다 오차가 0.01650%p 낮았다. 8B에서는 Early가 최소이고 H1_M4보다 0.01012%p 낮았다.

## 12개 그룹 배치의 validation 결과

| 배치 | 4B 로컬 오차 (%) | 4B NLL | 4B PPL | 8B 로컬 오차 (%) | 8B NLL | 8B PPL |
| --- | --- | --- | --- | --- | --- | --- |
| H1_M2 | 4.754 | 2.595692 | 13.4059 | 4.800 | 2.280288 | 9.7795 |
| H1_M3 | 4.915 | 2.616195 | 13.6836 | 4.914 | 2.278495 | 9.7620 |
| H1_M4 | 4.738 | 2.627867 | 13.8442 | 4.810 | 2.281487 | 9.7912 |
| H2_M1 | 6.215 | 2.619951 | 13.7351 | 5.966 | 2.294771 | 9.9222 |
| H2_M3 | 6.887 | 2.627113 | 13.8338 | 6.565 | 2.290740 | 9.8822 |
| H2_M4 | 6.710 | 2.644063 | 14.0703 | 6.461 | 2.303994 | 10.0141 |
| H3_M1 | 6.565 | 2.649023 | 14.1402 | 6.200 | 2.281769 | 9.7940 |
| H3_M2 | 7.076 | 2.656192 | 14.2420 | 6.686 | 2.291134 | 9.8861 |
| H3_M4 | 7.060 | 2.686027 | 14.6733 | 6.696 | 2.299972 | 9.9739 |
| H4_M1 | 6.173 | 2.678867 | 14.5686 | 5.876 | 2.286759 | 9.8430 |
| H4_M2 | 6.684 | 2.684540 | 14.6515 | 6.361 | 2.295612 | 9.9305 |
| H4_M3 | 6.845 | 2.702996 | 14.9244 | 6.475 | 2.300998 | 9.9841 |

4B는 로컬 오차 최소 배치 H1_M4의 validation NLL이 Early보다 0.032174 높았다. H1_M4가 Early보다 불리한 방향은 8문서 모두에서 관측됐다. 8B는 Early가 로컬 오차 최소여서 두 후보로 줄이는 방법으로는 H1_M3를 발견할 수 없었다. H1_M3는 Early에 비해 validation에서 4개 문서가 개선됐고 4개가 악화됐으며, 토큰 가중 평균 NLL은 0.001793 낮았다.

## 선택 후 독립 test

| 모델 | 배치 | NLL | PPL | Early 대비 NLL 차이 | Early보다 개선된 문서 |
| --- | --- | --- | --- | --- | --- |
| 4B | H1_M2 | 2.822705 | 16.8223 | +0.000000 | 기준 |
| 8B | H1_M2 | 2.512513 | 12.3359 | +0.000000 | 기준 |
| 8B | H1_M3 | 2.503082 | 12.2201 | -0.009431 | 5/8 |

4B에서는 두 선발 규칙 모두 Early를 선택해 독립 test에서 한 번만 평가했다. 8B H1_M3는 Early 대비 독립 test NLL이 0.009431, PPL이 0.1158(0.94%) 낮았다. 문서별 NLL 차이를 쌍으로 재표집한 탐색적 95% 백분위 구간은 [−0.02028, +0.00182] nats/token이다(8문서, NumPy default_rng 시드 20261204, 복원 표집 100,000회). 표본에서 개선 방향이 유지됐지만 구간이 0을 포함한다.

## 평가 비용

| 모델 | Validation 신규 | Validation 재사용 | Test 신규 | Test 재사용 | 신규 추론 합 (초) | 평가기 소요 (초) |
| --- | --- | --- | --- | --- | --- | --- |
| 4B | 88 | 8 | 8 | 0 | 620.93 | 748.55 |
| 8B | 96 | 0 | 16 | 0 | 944.19 | 1158.81 |

평가기 소요 시간에는 소스·가중치 검증, 모델 로딩, 신규 validation과 test 추론 및 결과 저장이 포함된다. 기존 로컬 오차 재사용, 입력 준비, 그림과 CSV 생성은 별도다.

[4B 구성별 점수](qwen3_4b/comparison.csv) · [4B 문서별 NLL](qwen3_4b/document_nll.csv) · [4B 선발 결과](qwen3_4b/selection.json)
[8B 구성별 점수](qwen3_8b/comparison.csv) · [8B 문서별 NLL](qwen3_8b/document_nll.csv) · [8B 선발 결과](qwen3_8b/selection.json)

## 실험 조건

- 각 모델의 기존 FP16-KV 기준 궤적에서 측정한 WikiText-2 calibration 8문서의 통계를 재사용했다. 레이어와 비트 조합별 오차는 `100 × Σ‖O_quant − O_ref‖² / (Σ‖O_ref‖² + 1e-12)`이다. 두 합은 같은 레이어의 모든 문서·토큰·헤드·좌표에 걸쳐 계산한다. 그룹 평균은 레이어에 동일한 가중치를 준다. 이 지표는 각 레이어에 같은 입력을 주었을 때 생기는 로컬 오차를 나타낸다.
- W4A16 전체 모델을 RTX 3090에서 teacher forcing으로 평가했다. K8에는 Structured 2구간 양자화기, K4·V4·V2에는 기존 Lloyd–Max 양자화기를 사용했다. Dense QR, norm correction, FP16 effective scale, current-KV와 Tile256을 고정했다.
- Validation에서 모델당 12개 배치를 동일한 8문서, CL1024, 문서당 1,023개 정답 토큰으로 채점했다. 총 NLL 합을 8,184로 나누고 여기에 지수를 취해 PPL을 계산했다. PPL을 문서 간 산술 평균하지 않았다.
- 독립 test의 문서·토큰을 validation 실행 전에 고정했다. 각 모델에서 12개 중 NLL 최저 배치와 Early·로컬 오차 최소만 비교했을 때의 승자를 각각 동결하고, 두 승자와 Early를 같은 test 문서에서 비교했다. 중복 마스크는 한 번만 평가했다. 선택과 모집단은 [프로토콜](protocol.json)에 기록했다.

Validation은 [이전 4B·8B 실험](../adjacent_kv_scaling/README.md)과 같은 8개 문서다. 새 test를 고를 때 1.7B 그룹 실험을 포함한 18개 기존 명세와 594개 토큰 파일의 문서 제목·본문 해시·연속 16토큰을 검사했다. 공식 WikiText-2 test에서 적격 문서가 3개여서 사전 규칙에 따라 공식 train에서 미사용 문서 8개를 골랐다. 두 모델 모두 원문을 해당 토크나이저로 다시 처리해 16개 입력의 토큰이 동일함을 확인했다. 공동 문서 명세의 SHA-256은 `23368693e19edd7d0f77eb45e0289775239112facd0981550aefee65dcf93eeb`이다.

## 재현

저장소 루트에서 실행한다. 아래 명령은 원래 실험의 제외 목록과 모델 자산을 재사용해 별도 경로에 결과를 기록한다. 모델별 `nll/`에 원시 점수, `timing.json`에 실제 평가 시간, `evaluation_identity.json`에 소스·설정 해시가 있다.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
scripts_dir=scripts/llm/turboquant
archive=/mnt/d/ai-hub-models/binaries/turboquant
prior="$archive/adjacent_kv_scaling_20261124"
original="$archive/group_kv_scaling_20261204"
study="$archive/group_kv_scaling_reproduction"
venv/bin/python "$scripts_dir/group_scaling_data.py" --root "$study" --inventory-from "$original/data_manifest.json"
for model in qwen3_4b qwen3_8b; do
    venv/bin/python "$scripts_dir/group_scaling_plans.py" --model-id "$model" --root "$study/$model" --prior "$prior/$model"
    venv/bin/python "$scripts_dir/group_scaling_evaluate.py" --model-id "$model" --root "$study/$model" --archive "$archive"
    venv/bin/python "$scripts_dir/report_group_scaling.py" --model-id "$model" --root "$study" --out "$study/report"
done
venv/bin/python "$scripts_dir/group_scaling_attention_report.py" --run-root "$study" --prior "$prior" --out "$study/report"
```
