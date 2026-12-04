# Qwen3-1.7B 그룹별 K/V 예산 배분 검증

**K5/V3 Early(A)가 validation에서 세 후보 중 가장 낮은 NLL을 기록했다.** K5/V3에서 K 배치를 고정하고 V4 일곱 개를 7–13번에서 21–27번으로 옮기면(B) calibration Attention 출력 상대 제곱오차는 0.2570%p 줄지만 validation NLL은 토큰당 0.009876, PPL은 0.1636 증가했다.

| Validation 후보 | 토큰 평균 NLL | PPL | A 대비 NLL | A보다 개선 / 악화한 문서 |
|---|---:|---:|---:|---:|
| A · K5/V3 Early | 2.802460 | 16.4852 | 기준 | 기준 |
| B · K5/V3, 뒤쪽 V4 | 2.812336 | 16.6488 | +0.009876 | 3 / 5 |
| C · K6/V2 Early | 2.822434 | 16.8177 | +0.019974 | 2 / 6 |

세 후보로 선택했을 때와 두 Early 후보(A·C)로만 선택했을 때 모두 A가 선택됐다. 이번 1.7B 검증에서는 로컬 오차 기반 후보 B를 추가한 데 따른 선택 이득이 없었다. 이 순위의 범위는 validation에서 전체 모델 NLL을 평가한 세 배치다.

독립 test에서 선택된 A의 **NLL은 2.976322, PPL은 19.6155**였다. 선택 결과와 기준선이 같은 마스크라서 사전 규칙대로 A 하나만 평가했다. 이 test로 B·C와의 품질 차이를 추정할 수는 없다. [구성별 결과](comparison.csv) · [문서별 점수와 A 대비 차이](document_nll.csv) · [선택된 레이어와 해시](selected_plan.json)

## 실험 조건

Qwen3-1.7B W4A16의 28개 레이어를 깊이 순서로 7개씩 묶었다. CL1024, 기존 Dense QR, norm correction, FP16 effective scale, current-KV 정책과 Tile256을 사용했다. K8에는 2구간 Structured 양자화기를, K4·V4·V2에는 Lloyd–Max를 썼다. 전체 모델 NLL은 RTX 3090에서 기존 W4A16 오프라인 평가기로 측정했다.

| 후보 | 평균 비트 | 0–6 | 7–13 | 14–20 | 21–27 | 로컬 상대 제곱오차 |
|---|---|---|---|---|---|---:|
| A · Early | K5/V3 | K8/V4 | K4/V4 | K4/V2 | K4/V2 | 6.1761% |
| B · 그룹 오차 최소 | K5/V3 | K8/V4 | K4/V2 | K4/V2 | K4/V4 | 5.9192% |
| C · 그룹 오차 최소, Early와 동일 | K6/V2 | K8/V2 | K8/V2 | K4/V2 | K4/V2 | 8.1173% |

K5/V3의 12개, K6/V2의 6개 그룹 배치에 [기존 레이어별 오차](../relative_kv/attention_by_depth/README.md)를 적용해 각 예산에서 평균 오차가 가장 작은 배치를 구했다. FP16-KV 참조 출력 에너지로 정규화한 제곱오차를 레이어별로 같은 가중치로 평균했다. NLL 평가 전에 세 후보와 동률 우선순위 A → B → C를 고정했다. 세 후보의 실제 할당량은 각각 28.875 MiB로, 압축 인덱스 29,360,128바이트와 FP16 scale 917,504바이트다. [사전 고정 프로토콜](protocol.json)

기존 validation 8문서의 입력을 바이트 단위로 재사용했다. 독립 test는 WikiText-2에서 이전 실험과 겹치는 문서 제목·본문 해시·16토큰 연속 구간을 제외하고 NLL 측정 전에 고정했다. 공식 test에서 적격 문서가 3개여서 사전 규칙에 따라 공식 train의 미사용 문서 8개를 사용했다. 각 문서는 1,024토큰이고, 문서별 정답 1,023개씩 총 8,184개를 채점했다. 전체 NLL은 토큰 가중 평균이고 PPL은 이 평균의 지수다.

## 측정 비용

모델·평가기·설정·입력 토큰·원시 점수 해시를 대조해 A의 기존 validation 8건을 재사용했다. B와 C의 validation 16건, A의 test 8건을 새로 실행했다. 평가기 소요 시간은 151.27초였다. 이 중 원자료와 소스 검증에 23.76초, 모델 로딩에 51.52초, 신규 validation 추론에 50.30초, test 추론에 25.19초가 걸렸다. 기존 calibration 측정, 문서 선정 및 보고서 생성 시간은 이 평가기 시간에서 제외했다.

## 재현

저장소 루트와 실험에 사용한 W4A16 자산이 있는 환경에서 실행한다. 아래 명령은 동결한 제외 목록을 읽고 별도 경로에 데이터를 생성한다. 산출물은 `$run_dir`에 보관되며 문서별 점수는 `nll/`, 시간은 `timing.json`, 실행 당시에 사용한 소스·설정·토큰 해시는 `evaluation_identity.json`과 `data_manifest.json`에 기록된다.

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
scripts_dir=scripts/llm/turboquant
archive=/mnt/d/ai-hub-models/binaries/turboquant
original="$archive/group_kv_budget_20261202"
run_dir="$archive/group_kv_budget_reproduction"
venv/bin/python "$scripts_dir/group_kv_plans.py" --root "$run_dir"
venv/bin/python "$scripts_dir/group_kv_data.py" --root "$run_dir" --inventory-from "$original/data_manifest.json"
venv/bin/python "$scripts_dir/evaluate_group_kv.py" --root "$run_dir"
venv/bin/python "$scripts_dir/report_group_kv.py" --root "$run_dir" --out "$run_dir/report"
```
