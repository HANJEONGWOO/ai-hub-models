# Galaxy S26 Ultra의 Attention 출력 측정

레이어마다 동일한 Q/K/V를 사용해 FP16-KV, K4/V2, K4/V4, K8/V2, K8/V4의 출력을 Galaxy S26 Ultra의 Qualcomm HTP에서 계산한다. 출력은 각 query head의 AV 결과이며, TurboQuant에서는 V의 역회전을 적용한 후, 모델의 output projection을 적용하기 전에 읽는다.

## 실측 결과

100개 레이어 각각에 같은 8문서를 적용해 800개 레이어·문서를 측정했다. 아래 단위는 %이며, 한 레이어에서 모든 query 위치·head·좌표의 제곱오차합을 FP16-KV 출력 에너지로 나눈 후 레이어별 비율을 동일 가중치로 평균했다. H1_M4는 첫 그룹에 K8/V4, 마지막 그룹에 K4/V4를 둔 배치다. 기존 Early는 H1_M2이다.

| 모델 | HTP 로컬 오차 최소 배치 | H1_M2 | H1_M4 | 기존 GPU 로컬 오차 최소 배치 |
| --- | --- | ---: | ---: | --- |
| Qwen3-1.7B | H1_M4 | 6.2037 | 5.9435 | H1_M4 |
| Qwen3-4B | H1_M4 | 4.7746 | 4.7554 | H1_M4 |
| Qwen3-8B | H1_M2 | 4.8284 | 4.8359 | H1_M2 |

세 모델에서 고정밀 K8/V4를 첫 그룹에 둔 세 조합이 모두 상위 3개였다. 같은 조건에서 중간 정밀 K4/V4의 위치에 따른 1·2위 차이는 1.7B 0.2602%p, 4B 0.0192%p, 8B 0.0075%p였다. 이 순위의 근거는 레이어별 로컬 출력 오차이고 최종 언어 품질은 해당 배치의 전체 모델 NLL/PPL에서 판단한다. 기존 GPU replay와 비교한 레이어·정밀도별 최대 절대 차이는 각각 0.1148%p, 0.0782%p, 0.2741%p였다. [모델별 요약 CSV](attention/summary.csv)

같은 위치에서 FP16 및 양자화된 Attention 벡터를 어떻게 읽는지와, 그룹에 따라 정밀도의 효과가 어떻게 달라지는지는 아래 그림에서 확인할 수 있다. [실제 출력 벡터](attention/example_vector.png) · [레이어와 그룹별 오차](attention/attention_error.png) · [12개 배치별 오차](attention/attention_placements.png)

## 비교 조건

- 세 모델 모두 기존 W4A16의 FP16-KV 기준 경로와 동일한 CL1024 calibration 8문서를 사용한다. Q/K/V 입력은 원래 ONNX와 activation encoding을 재현한 CUDA 경로에서 추출한다. 저장된 문서별 입력의 SHA-256과 기존 실험의 FP16 출력 에너지 합을 점검한다.
- 각 문서에서 HTP가 AR128을 8번 처리한다. Dense QR 회전, index 결정, norm correction, FP16 effective scale, packing, Native HVX 복원, QK, causal mask, softmax와 AV를 실행한다. K8은 Structured arithmetic, K4와 V2/V4는 기존 Lloyd–Max LUT이다. 1.7B는 원래 그래프에서 scale을 적용한 FP16 query를 입력받는다. 4B/8B는 원래 체크포인트의 **각 query head별 UFXP16 입력 grid**를 복제한다. FP16-KV에서는 Q를 FP16으로 변환하고 K를 스케일링한다. TQ에서는 원래 Q를 스케일링한 후 회전한다. 컴파일된 모든 Q 입력의 dtype·scale·offset을 확인한다.
- TQ key와 value는 현 AR128 block에서 HTP로 encode·decode한 뒤, 해당 복원값을 같은 문서의 남은 block에서 재사용한다. 디코더는 저장된 index와 벡터별 scale만으로 각 행을 복원한다. QK와 AV에는 매 단계의 원래 896+128 위치, GQA 매핑, 유효 Tile256 경계와 AV 덧셈 순서, 원본 head별 score·mask·softmax grid를 적용한다. 배포 그래프의 앞 세 tile은 각각 추가하는 current 128열의 QK 점수를 잘라내고 AV의 해당 확률에 0을 채운다. 기본 probe는 그 여분 열을 생략한다. 별도 HTP 대조에는 실제 384열의 QK·AV와 crop·zero padding을 복제해 첫 레이어와 마지막 레이어의 8문서 4상태 오차합을 비교한다. 로컬 probe의 실행시간에는 동일 복원값을 재사용한 효과가 포함된다. TTFT·처리량은 별도의 전체 모델 runner에서 측정한다.
- QNN context, QAIRT 4개 기기 라이브러리, native op package, runner 및 전송한 입력의 hash를 기록한다. HTP native package의 SHA-256은 `27f35db9ed7b2bf69102361e3ad84f25da916b5c88e6c019d4bea79fe0778cb2`이다. 초기 패키지로 얻은 1.7B pilot는 외부 아카이브의 `qwen3_1_7b/attention/pilot_old_native/`에 별도로 보관했다.

## 그림과 표 읽기

레이어별 오차는 아래와 같이 계산한다. 모든 head, 1,024개 query 위치, 128개 좌표를 포함한다. 레이어별 비율의 분자와 분모를 구할 때 8문서의 제곱합을 각각 합산한다.

\[
100\cdot\frac{\sum_d\|O_{\mathrm{HTP},d}^{q}-O_{\mathrm{HTP},d}^{\mathrm{FP16\ KV}}\|_F^2}
{\sum_d\|O_{\mathrm{HTP},d}^{\mathrm{FP16\ KV}}\|_F^2}.
\]

- `attention/<모델>/attention_error.png`에서 레이어별 오차와 네 깊이 그룹의 평균을 확인할 수 있다. 1.7B는 7개 레이어씩, 4B와 8B는 9개 레이어씩 묶는다. 각 레이어의 가중치는 같다.
- `attention/<모델>/attention_placements.png`와 `per_placement_error_pct.csv`는 동일 K5/V3 예산의 12개 배치다. 행은 K8/V4를 둔 그룹, 열은 K4/V4를 둔 그룹이며 나머지는 K4/V2이다. 각 셀은 선택된 정밀도의 레이어별 오차를 평균한 값이다. 실제 누적오차와 언어 예측 품질은 별도로 측정한 전체 모델 NLL/PPL로 평가한다.
- `example_vector.png`와 `example_vector.csv`는 사전에 고정한 첫 calibration 문서·레이어 0·마지막 query 위치 1023·query head 0의 실제 HTP Attention 출력 128개 좌표이다. 모델 전체를 대표하는 오차 통계는 위의 레이어별 결과에서 확인한다.
- `per_document_error_sums.csv`에는 기기에서 FP64로 합산한 FP16 출력 에너지와 4개 구성의 제곱오차합이 있다. `provenance.json`에 원시 JSON 파일의 경로와 SHA-256을 기록한다. 원시 로그 경로는 실험 아카이브의 `<모델>/attention/results/`이다.

별도 수치 대조에 과거 1.7B 전체 HTP FP16-KV 모델이 내보낸 레이어 0의 실제 Q/K/V/AV를 사용했다. 같은 Q/K/V를 이번 probe에 입력한 16 heads × 1,024 queries × 128 좌표에서 FP16 AV의 상대 L2 오차는 0.000786, 최대 절대오차는 0.005859였다. 기존 상대 L2 허용 기준은 0.02다. 이 대조가 직접 검증한 범위는 1.7B 레이어 0의 해당 문서이다. 타일 padding 대조에서는 세 모델의 처음·마지막 레이어에 대해 6개 레이어 × 8문서 × 4상태의 오차합 192개가 모두 일치했다. 실험 자체의 세 모델 측정은 모두 HTP에서 수행한 로컬 Attention과 별도의 전체 모델 배치 측정으로 구성된다. [검증 수치 및 원본 해시](attention/controls.json)

## 재현

저장소 루트에서 먼저 상위 실험의 데이터와 12개 배치를 준비한다. 기기 런타임은 `group_htp_device.py`가 발행하는 `device/frozen_htp_runtime.json` 및 동일한 기기 디렉터리를 사용한다. 아래 각 명령은 완료된 단계의 해시를 점검해 재사용할 수 있다.

```bash
study=/mnt/d/ai-hub-models/binaries/turboquant/group_kv_htp_20261204
scripts_dir=scripts/llm/turboquant
export PYTHONPATH=src
venv/bin/python "$scripts_dir/group_htp_prepare.py" --root "$study"
"$scripts_dir/group_htp_attention_runner.sh" "$study"
venv/bin/python "$scripts_dir/group_htp_attention_workflow.py" inputs --root "$study"
venv/bin/python "$scripts_dir/group_htp_attention_workflow.py" build --root "$study" --workers 2
venv/bin/python "$scripts_dir/group_htp_attention_workflow.py" measure --root "$study"
venv/bin/python "$scripts_dir/group_htp_attention_control.py" --root "$study"
for model in qwen3_1_7b qwen3_4b qwen3_8b; do
    last=35
    if [[ "$model" == qwen3_1_7b ]]; then last=27; fi
    for layer in 0 "$last"; do
        venv/bin/python "$scripts_dir/group_htp_attention_padding.py" --root "$study" --model "$model" --layer "$layer"
    done
done
venv/bin/python "$scripts_dir/group_htp_attention_report.py" --root "$study" --out "$scripts_dir/experiments/group_kv_htp/attention"
```

기기 측정 명령은 전체 모델 runner와 같은 기기 lock을 사용한다. 모델당 그래프와 동결된 입력이 준비된 순서대로 빌드·측정을 병행할 수 있다. `group_htp_attention_report.py --watch`는 각 모델이 끝나는 시점에 그림과 CSV를 발행한다.
