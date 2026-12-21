# Llama W4A16의 레이어별 KV 정밀도와 Attention 출력 오차

Llama 3.2 3B Instruct와 Llama 3.1 8B Instruct의 **60개 레이어 모두에서 K4/V4가 K8/V2보다 Attention 출력 오차가 작았다.** 두 모델에서 같은 WikiText-2 8문서를 각각 1,024토큰씩 입력해 NVIDIA GeForce RTX 3090에서 단회 측정했다. 다음 값은 W4A16 모델의 FP16-KV 참조 출력 에너지 대비 제곱오차를 레이어별로 계산한 뒤 단순 평균한 결과다. [모델별 그래프·구간별 비교·수치 검증](results.md)

| 모델 | K8/V4 | K8/V2 | K4/V4 | K4/V2 |
| --- | ---: | ---: | ---: | ---: |
| Llama 3.2 3B | 0.526% | 7.090% | 1.928% | 8.438% |
| Llama 3.1 8B | 0.495% | 6.646% | 1.983% | 8.076% |

두 모델 모두 첫 1/4 구간에서 K와 V의 정밀도를 높일 때 평균 오차가 가장 많이 줄었다. 개별 레이어에는 예외가 있었다. 8B 마지막 31번 레이어에서 K4/V2를 기준으로 V만 4비트로 올리면 오차가 10.313%p 줄었고 K만 8비트로 올리면 0.632%p 줄었다. [3B 원자료](llama_v3_2_3b_instruct/layers.csv) · [8B 원자료](llama_v3_1_8b_instruct/layers.csv)

## 평균 8비트에서의 배분 해석

위 네 조합은 각각 12·10·8·6비트다. 같은 예산을 비교하기 위해 측정표에서 레이어별 오차 합을 최소화하는 배치를 계산했다. 동적 계획법에서 레이어를 하나씩 추가하며 K8과 V2의 누적 개수별로 최소 오차 합을 보존했다. K8이 k개일 때 V2가 2k개인 경우만 평균 8비트에 해당한다. 각 예산에서 가능한 모든 위치 조합을 고려한 최소 합을 레이어 수로 나눴다.

| 모델 | 평균 K4/V4 | 평균 K5/V3 | 평균 K6/V2 |
| --- | ---: | ---: | ---: |
| Llama 3.2 3B | 1.928% | 4.135% | 7.542% |
| Llama 3.1 8B | 1.983% | 3.889% | 7.137% |

중간 예산까지 포함해 3B의 15개, 8B의 17개 예산 중 두 모델 모두 전 레이어 K4/V4에서 로컬 오차 합이 최소였다. 이 계산은 FP16-KV 경로에서 고정한 레이어 입력을 사용한다. 레이어 간 오차 전파와 최종 NLL·PPL은 별도 실험이 필요하다.

2026년 12월 9일 13시 30분(KST)에 두 모델의 그래프와 결과표 생성이 완료됐다. 문서별 원시 제곱합에서 계산한 240개 오차가 모두 CSV와 일치했고, 첫·가운데·마지막 레이어 6곳에서 그래프 대조 기준을 통과했다. [로컬 실행 기록](/mnt/d/ai-hub-models/binaries/turboquant/llama_kv_attention_20261208/watch_status.json)

## 비교 조건

| 모델 | 레이어 수 | Q/KV 헤드 | 헤드 차원 | GQA 그룹 크기 | 깊이 구간 |
| --- | ---: | ---: | ---: | ---: | --- |
| Llama 3.2 3B Instruct | 28 | 24/8 | 128 | 3 | 0–6, 7–13, 14–20, 21–27 |
| Llama 3.1 8B Instruct | 32 | 32/8 | 128 | 4 | 0–7, 8–15, 16–23, 24–31 |

- Qualcomm에서 배포하는 W4A16 양자화 encodings와 같은 모델의 Meta 원본을 결합한다. 배포된 텐서별 비트 폭과 그리드를 유지한다. 예를 들어 3B의 LM head 가중치는 공개 encodings에서 8비트다. 릴리스, 파일 해시, 체크포인트 위치는 [입력 파일 목록](source-lock.json)에 고정했다.
- Qwen 실험에 쓴 8개 원문을 해시로 대조하고 원래 Qwen 시작 토큰이 가리킨 문자 및 UTF-8 바이트 위치를 기록했다. 동일 원문 위치부터 각 Llama의 tokenizer로 인코딩한다. 기존 시작점 뒤에 실제 토큰이 1,024개 미만인 경우에만 같은 문서 내에서 가능한 가장 가까운 앞쪽 토큰 경계로 옮긴다. 공식 tokenizer로 확인한 결과 7개 문서는 그대로 사용했다. 마지막 문서 *Residence of the United States Ambassador to the United Nations*는 원래 시작점에 993토큰이 남아 시작 바이트를 251에서 91로 옮겼다. 두 모델의 8개 토큰 입력은 각각 바이트 단위로 동일하다. [원문과 시작 위치](calibration_source.json)
- W4A16 기준 모델의 KV를 FP16으로 저장하고, 각 레이어의 동일한 RoPE 적용 후 Q/K와 V에서 네 가지 정밀도별 Attention을 다시 계산한다. K8은 2구간 Structured K8, K4·V4·V2는 기존 Lloyd–Max, K/V의 Dense QR 시드는 42/542로 고정한다. Norm correction, 벡터당 FP16 effective scale, 현재 KV 양자화 및 Tile256을 유지한다.
- 출력은 V의 좌표계를 복원한 뒤 `o_proj` 직전에서 비교한다. 다음 레이어에는 기준 출력만 전달한다. Llama 고유의 QK 곱 후 스케일 나눗셈, 스케일 전후의 서로 다른 양자화 그리드, –50 causal mask 및 GQA 헤드 순서를 원래 그래프와 대조한다.
- 각 레이어에서 8문서에 걸쳐 합한 제곱오차를 같은 입력의 FP16-KV 참조 출력 제곱합에 1e−12를 더한 값으로 나눈 뒤 100을 곱한다. 집계는 FP64로 한다. 4개 깊이 구간에서는 레이어 상대오차의 산술평균을 사용한다. CSV에 K 승격의 감소폭(V2와 V4 각각 고정)과 V 승격의 감소폭(K4와 K8 각각 고정)을 %p로 기록한다.
- 첫 문서의 0번·가운데·마지막 레이어에서 실제 FP16-KV ONNX 그래프의 Attention 구간을 독립 ONNX Runtime으로 실행해 GPU 재구현과 대조한다. 비교 조건은 상대 Frobenius 오차 ≤ 0.001 및 최대 절대오차 ≤ 0.002 + 0.002 × max|참조|이다. 파일럿 결과를 본 채점에 재사용해 문서당 참조 통과 횟수를 1회로 유지한다.

## 재현 명령

아래 명령은 같은 모델 원본에 접근 가능한 환경에서 저장소 루트를 기준으로 실행한다. 데이터 준비에는 로컬에 있는 기존 Qwen calibration 아카이브가 필요하다. 로컬 타이머가 이미 실행 중이면 다음 명령을 중복 실행할 필요가 없다.

```bash
run_dir=/mnt/d/ai-hub-models/binaries/turboquant/llama_kv_attention_20261208
scripts_dir=scripts/llm/turboquant
export_deps="$HOME/.cache/llama_kv_attention_20261208/export-deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=src
venv/bin/python -m pip install --no-deps --target "$export_deps" transformers==4.45.0 tokenizers==0.20.3 huggingface-hub==0.36.0
venv/bin/python "$scripts_dir/llama_kv_data.py" --root "$run_dir" --source-only
for model in llama_v3_2_3b_instruct llama_v3_1_8b_instruct; do
    PYTHONPATH="$export_deps:src" venv/bin/python "$scripts_dir/llama_kv_assets.py" --root "$run_dir" --model-id "$model"
    venv/bin/python "$scripts_dir/llama_kv_data.py" --root "$run_dir" --model "$model" --short-window shift-start --tokenizer "$run_dir/$model/meta/tokenizer.json"
    PYTHONPATH="$export_deps:src" venv/bin/python "$scripts_dir/llama_kv_attention.py" --root "$run_dir" --model-id "$model" --pilot-only
    PYTHONPATH="$export_deps:src" venv/bin/python "$scripts_dir/llama_kv_attention.py" --root "$run_dir" --model-id "$model"
    venv/bin/python "$scripts_dir/llama_kv_report.py" --root "$run_dir" --model-id "$model"
done
```
