# Galaxy S26 Ultra에서 평가하는 Qwen3 K5/V3 그룹 배치

Qwen3-1.7B, 4B, 8B의 W4A16 체크포인트를 같은 CL1024에서 평가한다. 각 모델을 깊이 순으로 네 그룹으로 나누고 고정밀 그룹 하나와 중간정밀 그룹 하나를 선택한다. H는 Structured K8/V4, M은 K4/V4, 나머지 두 그룹은 K4/V2다. K4, V4, V2에는 기존 Lloyd–Max를 사용한다.

| 모델 | 그룹당 레이어 수 | K8 레이어 | V4 레이어 | 예상 KV 할당량 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | 7 | 7 | 14 | 28.875 MiB |
| Qwen3-4B | 9 | 9 | 18 | 37.125 MiB |
| Qwen3-8B | 9 | 9 | 18 | 37.125 MiB |

`H1_M2`는 앞 두 그룹에 각각 H와 M을 배치한 Early다. H와 M의 위치를 달리한 12개 배치를 각 모델에서 비교한다. 원본 W4A16 가중치, Dense QR, norm correction, 벡터당 FP16 scale, 현재 토큰 압축과 Tile256을 고정한다. 실기기 로더에서 캐시 스트림의 dtype, 토큰당 바이트와 할당량을 검사한다. [고정한 실험 조건](protocol.json)

## Attention 출력

이전 GPU 실험과 같은 WikiText calibration 8문서에서 레이어마다 동일한 Q/K/V 입력을 확보한다. 이 입력은 W4A16 모델의 FP16-KV 기준 궤적을 CUDA에서 재생해 얻는다. 같은 입력을 Galaxy S26 Ultra의 HTP에 공급하고 FP16-KV, K4/V2, K4/V4, K8/V2, K8/V4의 Attention 출력을 비교한다. 측정 지점은 output projection 직전이다.

레이어별 상대 제곱오차(%)는 모든 문서·토큰·헤드·좌표에서 제곱오차를 합한 뒤 같은 범위의 FP16-KV 출력 에너지로 나누고 100을 곱한다. 그룹별 평균은 레이어마다 같은 가중치를 준다. 배치별 로컬 오차는 그 배치가 각 레이어에 할당한 K/V 상태의 오차를 평균한다. 전체 모델에서 앞선 레이어의 오차까지 전파된 결과는 별도의 teacher-forced NLL에서 확인한다.

## 배치별 품질과 속도

- Galaxy S26 Ultra SM-S948N에서 QAIRT 2.48.0.260626과 Qualcomm HTP를 사용한다. 원본 모델의 분할 경계를 유지하고, 두 배치에서 같은 가중치·연산·KV 설정을 쓰는 분할 바이너리를 공유한다.
- 모델마다 12개 배치를 같은 validation 8문서에서 측정한다. 문서별 1,023개 정답의 NLL 합을 모두 더해 8,184로 나누고 지수를 취해 PPL을 구한다.
- 모델별 validation NLL이 가장 낮은 배치를 고정한 뒤 기존 연구의 동일 held-out 8문서에서 HTP 선택 배치, Early, 기존 GPU 선택 배치를 비교한다. 겹치는 배치는 한 번만 측정한다. 1.7B의 기존 GPU 비교 자료에는 K5/V3 배치 두 개가 있다.
- 속도는 각 배치에서 같은 897-token prompt로 128개 토큰을 한 번 생성해 측정한다. 첫 생성 토큰은 prefill에 포함되므로 decode 구간은 127 step이고 마지막 KV 길이는 1,024다. 원시 로그에 TTFT, prefill·decode 처리량, KV·I/O 바이트, 실행 시각과 온도를 저장한다. 단회 속도 차이는 해당 실행의 관측값으로 해석한다.

## GPU에서 선택한 배치를 배포할 때의 품질과 비용

기존 GPU validation NLL이 최저인 배치와 이번 HTP validation NLL이 최저인 배치를 동일한 HTP에서 비교한다. 각 모델의 결과표에는 두 배치의 validation NLL 차이(nats/token)를 기록한다. 독립 test에서는 같은 두 배치와 Early의 PPL을 확인한다. 1.7B는 GPU에서 비교한 K5/V3 배치가 두 개이므로, 전체 HTP 후보 12개에서의 격차와 공통 후보 두 개에서의 격차를 각각 보고한다.

기존 RTX 3090 실험에서 4B의 validation 단계는 692.65초(88건 신규, 8건 재사용), 8B는 1,021.17초(96건 신규)가 걸렸다. 이 시간에는 평가기에서 모델을 불러오는 과정이 포함된다. Attention calibration 통계는 기존 결과를 재사용했으며, 새 모델에서 Q/K/V를 수집해 로컬 점수를 만드는 데 드는 시간은 따로 계산해야 한다. 12개 배치의 QNN 바이너리를 만드는 전수 검증 비용과 선택한 한 배치의 배포 비용도 구분한다. [GPU 실험 기록](../group_kv_scaling/README.md)

## 재현과 원본

저장소 루트에서 다음 명령을 사용한다. `group_htp_device.py --wait`는 완성된 바이너리가 준비되는 순서대로 기기에서 실행하므로 빌드와 병행할 수 있다.

```bash
study=/mnt/d/ai-hub-models/binaries/turboquant/group_kv_htp_20261204
scripts_dir=scripts/llm/turboquant
venv/bin/python "$scripts_dir/group_htp_prepare.py" --root "$study"
venv/bin/python "$scripts_dir/group_htp_build.py" --root "$study" --jobs 5
venv/bin/python "$scripts_dir/group_htp_device.py" --root "$study" --wait
venv/bin/python "$scripts_dir/group_htp_report.py" --root "$study" --watch
```

실행 중에는 `$study/status.md`에 완료 건수가, 모델별 `htp_runs/<배치>/`에 원시 기기 보고서와 로그가 쌓인다. 모델 하나의 validation과 test가 끝나면 해당 모델 디렉터리에 `results.md`, `quality.csv`, `document_nll.csv`, `performance.csv`를 생성한다. GPU와 HTP의 차이는 모델·배치 해시·토큰 해시·정답 수가 일치하는 문서끼리 계산한다.
