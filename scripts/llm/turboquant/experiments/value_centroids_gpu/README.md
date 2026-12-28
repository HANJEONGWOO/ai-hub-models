# Qwen3-1.7B의 V Decoder centroid 최적화

**KV Head별 LUT로 기존 H09 배치의 test PPL이 19.3136에서 19.1255로 0.97% 낮아졌다.** Layer별 LUT는 Attention MSE를 1.72% 낮췄지만 PPL은 0.49% 높아졌다. Head별 방식은 추가 검증 가치가 있다. 문서별 편차가 커서 이 결과만으로 HTP에 채택하거나 일반적인 개선을 주장하기는 어렵다.

## 전체 모델 품질

기존 동적 계획법으로 선택한 H09 배치를 고정하고 WikiText-2 test 8문서에서 다음 토큰을 채점했다. 평균 NLL은 전체 NLL 합을 8,184개 정답 토큰으로 나눈 값이다. PPL은 이 평균 NLL의 지수다. 감소율은 `100 × (기준 − 측정) / 기준`으로 계산해 양수가 개선이다.

| V 복원 방식 | 평균 NLL | PPL | Baseline 대비 NLL 감소 | Baseline 대비 PPL 감소 |
|---|---:|---:|---:|---:|
| 기존 공용 LUT | 2.960807 | 19.3136 | — | — |
| Layer-wise | 2.965695 | 19.4082 | −0.165% | −0.490% |
| KV Head-wise | **2.951022** | **19.1255** | **0.330%** | **0.974%** |

KV Head-wise는 Layer-wise보다 평균 NLL이 0.495%, PPL이 1.457% 낮았다. 아래의 ΔNLL은 비교 방식에서 기준을 뺀 값이므로 음수가 개선이다. 문서 쌍을 함께 복원추출해 95% 백분위 신뢰구간을 계산했다. 난수 시드는 42, 반복 횟수는 20,000회다.

| 비교 방식 − 기준 | ΔNLL | 95% 신뢰구간 | 개선 / 악화 문서 |
|---|---:|---:|---:|
| Layer − Baseline | +0.004887 | [−0.003478, +0.011512] | 1 / 7 |
| Head − Baseline | −0.009785 | [−0.029077, +0.011944] | 6 / 2 |
| Head − Layer | −0.014673 | [−0.030851, +0.002195] | 6 / 2 |

모든 신뢰구간에 0이 포함된다. 예를 들어 Head는 Baseline보다 문서 00에서 NLL이 0.0459 낮았고 문서 02에서는 0.0417 높았다. 다음 검증에는 새로운 문서를 추가하고 이 LUT와 배치를 그대로 쓰는 것이 좋다. 아래 그림은 양수가 개선이 되도록 기준에서 각 측정값을 뺀 방향으로 표시했다.

![조합별 Attention 출력 MSE 감소율과 H09 문서별 NLL 감소량](test_results.png)

[전체 모델 NLL·PPL](nll.csv) · [문서별 결과](document_nll.csv) · [문서별 대응 비교](paired.csv)

## Attention 출력 오차

Test 8문서의 각 셀에 **MSE (Relative MSE)** 를 표시했다. 첫 세 행은 각각 같은 조합을 28개 레이어의 고정 입력에서 평가한 결과다. 마지막 행은 H09 배치에서 실제로 선택한 조합의 오차만 집계했다. 모든 행에서 비교군에 같은 Q/K/V를 사용했다. 최종 모델의 NLL 측정에서는 각 방식의 출력이 다음 레이어로 전달된다.

| KV 조합 | Baseline | Layer-wise | KV Head-wise | Head의 Baseline 대비 MSE 감소 | Head의 Layer 대비 MSE 감소 |
|---|---:|---:|---:|---:|---:|
| K4/V2 | 0.495965 (9.6433%) | 0.486928 (9.4676%) | 0.478593 (9.3055%) | 3.50% | 1.71% |
| K4/V4 | 0.158695 (3.0856%) | 0.154043 (2.9951%) | 0.147411 (2.8662%) | 7.11% | 4.31% |
| PU-K8/V4 | 0.028085 (0.5461%) | 0.028052 (0.5454%) | 0.027848 (0.5415%) | 0.84% | 0.73% |
| H09 고정 배치 | 0.404297 (7.8609%) | 0.397358 (7.7260%) | 0.388073 (7.5455%) | **4.01%** | **2.34%** |

MSE는 제곱오차 합을 `8 × 28 × 16 × 1024 × 128`개 출력 원소로 나눈 값이다. Relative MSE는 모든 출력의 제곱오차 합을 FP16-KV 기준 출력의 제곱합으로 나눈 백분율이다. 레이어별 상대오차의 산술평균은 CSV에 별도 열로 기록했다. H09의 Baseline 대비 Head 오차 감소율은 calibration 4.15%, test 4.01%였다.

H09에서 Head의 오차는 28개 레이어 모두에서 Layer보다 작았다. 각 KV Head를 따로 보면 224개 중 213개에서 Baseline보다, 196개에서 Layer보다 작았다. Baseline 대비 제곱오차 감소분의 83.61%는 K4/V2 레이어 18개에서, 16.39%는 K4/V4 레이어 26 하나에서 나왔다. PU-K8/V4 레이어 9개의 기여는 약 0.002%였다. 이 비중은 해당 레이어들의 출력 에너지와 배치에도 의존하며 NLL 기여도로 볼 수 없다.

[조합별 calibration·test 오차](attention.csv) · [레이어·헤드별 원자료](head_sums.csv) · [H09에서의 기여도](h09_contribution.csv)

## Calibration 비용과 메모리

RTX 3090에서 8문서의 기준 Q/K/V·출력 수집에 33.57초, 통계 집계에 116.66초, 제약 최소제곱 풀이에 0.10초가 걸렸다. 저장을 포함해 **150.35초**이며 그래프 검증·로드 97.87초를 포함하면 **248.21초**다. 세 조합의 Layer-wise 84개, KV Head-wise 672개 LUT를 한 번에 구한 시간이다. 두 방식이 통계를 공유하므로 각 방식의 단독 실행시간으로 해석하지 않는다. Test 추출·채점과 아래 진단용 재시도는 제외했다.

| H09에서 쓰는 FP16 V 디코더 표 | 총 바이트 | Baseline 대비 추가 바이트 |
|---|---:|---:|
| Baseline | 40 | 0 |
| Layer-wise | 464 | 424 |
| KV Head-wise | 3,712 | 3,672 |

공용 표는 V2 4개와 V4 16개 항목을 한 번씩 저장한다. Layer-wise는 V2 18개 레이어와 V4 10개 레이어에서 `(18 × 4 + 10 × 16) × 2`바이트를 사용한다. KV Head-wise는 그 8배다. 이 수치는 선택한 배치에서 필요한 V 복원 상수의 크기다. 공통 Encoder 상수, 실험용 전체 후보 파일, HTP 정렬·복제 비용은 제외했다. 세 방식 모두 토큰당 추가 데이터가 없고 CL1024 호스트 KV 저장량은 30,277,632바이트(28.875 MiB)다.

## 실험 조건

- RTX 3090에서 기존 Qwen3-1.7B W4A16 그래프를 GPU로 재현했다. CL1024, AR128, Tile256, Dense QR 시드 K=42·V=542, 현재 토큰까지 압축하는 조건을 유지했다. HTP 실기기 측정은 포함하지 않았다.
- [기존 DP 선택 배치 H09](../dp_sweep_gpu/qwen3_1_7b/selected_plan.json)를 세 비교군에 공통 적용했다. 0부터 시작하는 레이어 번호에서 0–7과 10은 PU-K8/V4, 26은 K4/V4, 나머지 18개는 K4/V2다. 총 28개 레이어의 평균 K+V는 8비트다. K4·V4·V2는 기존 Lloyd–Max를 사용한다.
- 기존 WikiText-2 calibration 8문서로만 학습했다. 기존 test 8문서는 calibration과 제목·문서 해시·토큰 해시가 모두 다르다. 두 묶음은 모두 과거 연구에 사용한 문서다. 이번 실험에서 별도 후보 선택이나 test 기반 재학습은 없었다.
- **Baseline**은 기존 비트별 공용 LUT, **Layer-wise**는 레이어와 KV 조합별 LUT, **KV Head-wise**는 해당 레이어의 8개 KV Head마다 별도 LUT를 사용한다. K4/V4와 PU-K8/V4의 V4 테이블은 독립적으로 계산했다. 세 비교군 모두 Encoder의 경계값·인덱스·벡터 norm·보정용 centroid·FP16 effective scale이 같다.
- [평가 조건](protocol.json) · [배치·문서·환경·해시](run.json) · [전체 FP16 값 JSON](centroids.json) · [FP16 배열](centroids_fp16.npz) · [재계산용 FP64 통계](moments.npz)

## 최적화와 검증

같은 레이어 입력에서 FP16-KV 경로의 Attention 출력 `Y = AV`를 구했다. 이 기준 출력만 다음 레이어로 넘겼다. K4 또는 PU-K8로 재구성한 Key에서 해당 조합의 가중치 `Â`를 구했다. 기존 softmax, causal mask, W4A16 양자화 그리드와 GQA 순서를 유지했다. Q에는 그래프의 스케일링이 이미 적용돼 있다.

V 인덱스가 `n+j`이면 +1, `n-1-j`이면 −1, 나머지는 0인 부호 행렬을 `B_j`라고 두었다. 양의 크기 개수 `n`은 V2에서 2, V4에서 8이다. 각 열은 다음과 같다.

```text
X_j = vec((Â @ (scale * B_j)) @ R_V)
y   = vec(Y)
minimize ||X a - y||²,   0 ≤ a₁ ≤ … ≤ aₙ
```

`R_V`는 실제 FP16 반올림을 거친 V 좌표 복원 행렬이다. `scale`은 토큰마다 이미 정해진 기존 값이다. KV Head-wise는 같은 KV를 쓰는 Query Head 2개, Layer-wise는 16개 전부의 FP64 정규방정식 통계를 8문서에 걸쳐 합산했다. 오차를 head별로 정규화하지 않았다. 크기를 비음수 증가량의 누적합으로 표현해 제약 최소제곱을 풀었다. FP16 변환 시 동률은 다음으로 큰 표현 가능 값으로 조정하고 음수 쪽을 대칭 복사했다.

연속 최소제곱에서는 centroid 곱과 AV 누적, 최종 출력의 반올림을 생략한다. 결과표는 FP16 LUT와 실제 곱·타일 누적·좌표 복원 반올림이 적용된 출력으로 계산했다. 이산 FP16 공간에서의 전역 최적성은 보장하지 않는다. V 자체의 양자화 오차와 K 양자화에 따른 가중치 변화가 함께 반영되므로 K 오차만을 보상한 양으로 해석할 수 없다.

첫 재생에서 K를 연속 메모리로 읽어 기준 오차 일부가 달라졌다. 원래 그래프의 전치된 K 메모리 배치를 복원한 뒤 재학습했다. 첫 시도 통계와 로그는 원본 실행 폴더의 `diagnostic_contiguous_key`에 분리했다. 첫 시도의 최적화 시간은 113.56초였다. 최종 기준선은 과거 calibration 제곱오차 672개와 최대 상대 차이 4.10 × 10⁻¹⁶ 이내에서 일치했다. 기존 V 복원 코드와 신규 코드에 기존 LUT를 넣어 비교한 최대 절대 차이는 0이었다.

기존 H09의 test 문서별 NLL 합 8개가 모두 정확히 재현됐다. 저장한 정규방정식에서 FP16 LUT 756개를 다시 생성해 일치 여부를 확인했다. 관련 회귀 테스트 193개가 통과했다. 로컬 원본은 `/mnt/d/ai-hub-models/binaries/turboquant/value_centroids_20261228`에 보관했다. 임시 Q/K/V와 참조 출력은 검증 후 해제했다.

## 재현

저장소 루트에서 실행한다. 기존 W4A16·FP16-KV 그래프, 입력 토큰, 평가기 해시가 일치해야 한다. 실행마다 새 경로에 저장한다. 임시 Q/K/V와 참조 출력은 약 10.5 GiB를 사용하므로 여유 공간이 있는 경로를 지정한다. 이 실험에서는 `/dev/shm`을 사용했다.

```bash
set -e
p=scripts/llm/turboquant
export PYTHONPATH="src:$p" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
run=$(mktemp -d /mnt/d/ai-hub-models/binaries/turboquant/value_centroids_XXXXXXXX)
cache=$(mktemp -d /dev/shm/qwen-v-XXXXXXXX)
venv/bin/python "$p/value_centroid_inputs.py" --root "$run" --cache "$cache"
venv/bin/python "$p/value_centroid_fit.py" --root "$run" --cache "$cache"
venv/bin/python "$p/value_centroid_evaluate.py" attention --root "$run" --cache "$cache"
venv/bin/python "$p/value_centroid_evaluate.py" nll --root "$run"
venv/bin/python "$p/value_centroid_report.py" --root "$run" --output "$run/report"
find "$cache" -maxdepth 1 -type f -name '*.npy' -delete
rmdir "$cache"
```

저장된 통계에서 centroid를 다시 풀고 NLL·PPL과 Attention 오차를 검산하는 CPU 테스트는 다음 명령으로 실행한다.

```bash
CUDA_VISIBLE_DEVICES='' venv/bin/python -m pytest -q src/qai_hub_models/test/test_models/test_turboquant_value_centroid*.py
```
