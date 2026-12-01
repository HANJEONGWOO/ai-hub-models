# Adjacent K/V budgets on Qwen3-4B and Qwen3-8B

**Early placement won at all six matched budgets on the 4B and 8B validation runs.** Qwen3-4B favored ten K8 and sixteen V4 layers, and Qwen3-8B favored seventeen K8 and two V4 layers. In the [previous Qwen3-1.7B study](../adjacent_kv/README.md), Early with seven K8 and fourteen V4 layers won overall. DP beat matched Early at one of the three 1.7B budgets.

The [protocol](protocol.json) fixes three adjacent K8 quotas and two placement policies per model. Quotas are based on the best Early budget in the [earlier cross-model comparison](../cross_model_pu_budget/offline_report.md). The 8B anchor already uses the maximum eighteen K8 layers, so both alternatives use fewer.

| Model | K8 layers | Corresponding V4 layers | Early anchor |
| --- | --- | --- | --- |
| Qwen3-4B | 8, 9, 10 | 20, 18, 16 | K8 × 9, V4 × 18 |
| Qwen3-8B | 16, 17, 18 | 4, 2, 0 | K8 × 18, V4 × 0 |

Both models have 36 layers, 32 query heads, eight KV heads and 128 coordinates per head. Each K8 layer uses the two-region structured quantizer with arithmetic reconstruction. Other K layers use Lloyd–Max K4. Each V layer uses Lloyd–Max V2 or V4. One K4→K8 promotion costs exactly two V4→V2 demotions. At CL1024, each allocation stores 37,748,736 packed-index bytes and 1,179,648 FP16-scale bytes, or **37.125 MiB** total. This measures allocated host KV capacity. Device I/O buffers, activations and weights are outside this figure.

## Qwen3-4B results

| K8 / V4 layers | Early NLL | DP NLL | Early PPL | DP PPL | Documents favoring DP over matched Early |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 / 20 | 2.593814 | 2.608657 | 13.38071 | 13.58080 | 2/8 |
| 9 / 18 | 2.595692 | 2.608094 | 13.40587 | 13.57316 | 1/8 |
| 10 / 16 | **2.583001** | 2.599863 | **13.23680** | 13.46189 | 3/8 |

Early with **K8 at layers 0–9 and V4 at 0–15** ranks first. Its mean payload is K5.111/V2.889. Against the prior Early K5/V3 anchor it reduces pooled NLL by 0.012691 nats/target and PPL by 1.26%, with a lower NLL on four of the eight documents. The DP masks reduced the local calibration objective by 9.23–14.15% relative to Early at the same quotas. All three had higher validation NLL. The proxy favored K8 × 8, whereas the lowest validation NLL occurred at K8 × 10. [All six masks and scores](qwen3_4b/comparison.csv), [per-document NLL](qwen3_4b/document_nll.csv), [layer relative errors](qwen3_4b/layer_scores.csv), [selected plan](qwen3_4b/selected_plan.json).

## Qwen3-8B results

| K8 / V4 layers | Early NLL | DP NLL | Early PPL | DP PPL | Documents favoring DP over matched Early |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 / 4 | 2.277055 | 2.289163 | 9.74793 | 9.86668 | 2/8 |
| 17 / 2 | **2.276202** | 2.289457 | **9.73961** | 9.86958 | 3/8 |
| 18 / 0 | 2.287296 | 2.295841 | 9.84828 | 9.93279 | 2/8 |

Early with **K8 at layers 0–16 and V4 at 0–1** ranks first. Its mean payload is K5.889/V2.111. Moving one K8 allocation from the prior K6/V2 Early anchor to two V4 layers reduced pooled NLL by 0.011095 nats/target and PPL by 1.10%, with a lower NLL on six of eight documents. Early with sixteen K8 layers finished just 0.00832 PPL behind the winner. DP reduced the local objective by 4.95–5.86% at matched counts, but all three DP placements had higher validation NLL than their matched Early placements. [All six masks and scores](qwen3_8b/comparison.csv), [per-document NLL](qwen3_8b/document_nll.csv), [layer relative errors](qwen3_8b/layer_scores.csv), [selected plan](qwen3_8b/selected_plan.json).

Across both models, minimizing the summed layer-local output error consistently favored placements with worse full-model validation NLL at the same budget. The budget shift from the historical anchor also differed in direction by model. The rankings apply to these candidates on the eight selection documents. Generalization to unseen documents and performance on the phone remain open.

## How placements are selected

One W4A16 FP16-KV reference forward per calibration document supplies the inputs and target attention output for all layers. At each layer the local replay evaluates K4/V2, K4/V4, K8/V2 and K8/V4 on that layer's inputs. For each state and layer, the score is the sum of squared output differences across the eight documents divided by the summed squared reference output plus `1e-12`. The dynamic program minimizes the sum of these 36 layer scores under the exact K8 and V4 quotas. Early assigns K8 to the first K8-quota layers and V4 to the first V4-quota layers independently.

Each of the six candidates is scored using teacher-forced full-model offline W4A16 replay on the same eight validation articles. Each article supplies 1,023 next-token targets. PPL is the exponential of total NLL divided by 8,184. The lowest unrounded mean NLL wins. Exact ties favor the model's Early anchor, then lexical plan ID. Calibration and validation use distinct WikiText-2 articles from the official training split. Each model's tokenizer reproduced all 16 original 1,024-token windows from the frozen article texts and offsets. The same validation windows were used to select the 1.7B plan.

## Evaluation cost and checks

| Stage, seconds on RTX 3090 | Qwen3-4B | Qwen3-8B |
| --- | ---: | ---: |
| Eight reference forwards including four local replays per layer | 53.14 | 67.71 |
| Calibration invocation including setup | 148.07 | 229.93 |
| 48 full-model validation forwards | 277.36 | 367.60 |
| Validation invocation including model load and result I/O | 374.48 | 531.60 |

Each model required 48 fresh validation forwards across six distinct configuration hashes. For each model, the first calibration document's local quantized outputs matched the original offline attention evaluator on layers 0 and 35 across all four states (maximum absolute difference 0). The exporter verified the 36 × 4 pooled layer scores against the eight per-document calibration records and reproduced every validation rank from the raw NLL sums. The calibration and validation invocation timings exclude data preparation, the one-time external weight audit, standalone plan construction and report export.

## Reproduction

Run from the repository root with the archived split W4A16 weights, the FP16-KV and TurboQuant graph exports, and the frozen WikiText-2 corpus available. Use a new run directory to reproduce the original measurements.

```bash
(
set -e
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
archive=/mnt/d/ai-hub-models/binaries/turboquant
prior="$archive/relative_kv_20261124"
study="$archive/adjacent_kv_scaling_reproduction"
tools_dir=scripts/llm/turboquant
venv/bin/python "$tools_dir/scaling_kv_data.py" --root "$study" --prior "$prior"
for model in qwen3_4b qwen3_8b; do
    run="$study/$model"
    venv/bin/python "$tools_dir/scaling_kv_attention.py" --model-id "$model" --root "$run" --prior "$prior" --archive "$archive"
    venv/bin/python "$tools_dir/scaling_kv_plans.py" --model-id "$model" --root "$run"
    venv/bin/python "$tools_dir/scaling_kv_evaluate.py" --model-id "$model" --root "$run" --prior "$prior" --archive "$archive"
    venv/bin/python "$tools_dir/scaling_kv_report.py" --model-id "$model" --root "$run" --prior "$prior" --out "$run/report"
done
)
```

The original per-document raw records, graph and weight identities, masks and local statistics are in `/mnt/d/ai-hub-models/binaries/turboquant/adjacent_kv_scaling_20261124/{qwen3_4b,qwen3_8b}`.
