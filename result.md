# Main Results: Confidence-Based JEV–LLM Verification

**Team: Group 16**

**Members:** WANG Hanyang, HE Yuequn, LUO Siwu, CHEN Yixuan

**Scope:** completed independent test evaluations on VitaminC v2 and RAGTruth QA.

We evaluated whether a verifier, JEV, can improve its predictions by asking an LLM to handle its low-confidence cases. We compared JEV alone, three LLMs alone, and three JEV–LLM cascades. The main findings are:

- **VitaminC v2:** JEV achieved the highest test accuracy, **83.90% (1,678/2,000)**. JEV + Qwen achieved **83.75% accuracy** with LLM calls on only **9.25%** of examples. Its Macro-F1 was **81.79%**, compared with **81.75%** for JEV.
- **RAGTruth QA:** DeepSeek alone achieved the highest observed hallucination F1 among the evaluated models, **55.33%**, with **71.66% accuracy (627/875)**. JEV achieved **53.02% hallucination F1** and **68.00% accuracy**. The F1 difference between DeepSeek and JEV was uncertain: **+2.31 percentage points, 95% CI [−0.23, +4.88]**.
- **Routing did not improve the primary test score over JEV on either dataset.** It reduced LLM calls relative to using an LLM for every example, but the results show a performance–resource tradeoff, not a demonstrated improvement in all objectives.

All scores below come from saved real API predictions. Figures were generated offline from the recorded results; no simulated model outputs are included.

## 1. Tasks, data, and evaluation protocol

| Item | VitaminC v2 | RAGTruth QA |
|---|---|---|
| Task | Fact verification | Response-level hallucination detection |
| Input | A claim and its evidence | A question, supplied passages, and an existing generated answer |
| Labels | S: supported; C: contradicted; I: insufficient evidence | H: at least one annotated hallucination; N: no annotated hallucination |
| Validation set | 2,000 examples from official dev-real; 277 pages | 1,157 responses from official training data; 200 question sources |
| Independent test set | 2,000 examples from official test-real; 291 pages | 875 responses from official test data; 150 question sources |
| Test class counts | S = 1,002; C = 575; I = 423 | H = 160; N = 715 |
| Primary selection metric | Accuracy | Hallucination-class F1 (H F1) |
| Grouping for uncertainty | Wikipedia page | Question source (`source_id`) |

**Dataset preparation.** VitaminC v2 removes label conflicts and duplicates, isolates connected groups defined by page/case/text-pair/ID, and limits each page to 20 examples in validation and test. Its test set also excludes previously evaluated v1 test pages and their connected groups. Sampling uses seed `20261109` without consulting predictions. The reserved 2,000-example calibration set was not used to calibrate confidence.

RAGTruth uses the QA task and keeps responses marked `quality=good`. Responses to the same question stay together across splits, and normalized question/material duplicates are checked. Its response-level H label includes any annotated hallucination span, including spans marked `implicit_true`; it does not measure span localization. The split seed is `20261112`. The original answer generators are distinct from the verifier models being evaluated here.

**Models and requests.** The recorded model identifiers are JEV `jev-1.14.0`, Qwen `qwen3.8-max`, DeepSeek `deepseek-v4.1-flash-1017`, and Kimi `kimi-k3.1-pro`. All three LLMs use the same task-specific label definitions, disabled thinking, and a maximum of 32 completion tokens. JEV uses its separate verification API. There is no model training or fine-tuning in this project.

**Cascade rule.** Every example first receives a JEV prediction. If its raw confidence is at or below the selected threshold, the cascade uses the LLM prediction; otherwise, it keeps JEV's prediction. Invalid LLM outputs count as wrong in standalone scoring and fall back to JEV in a cascade. Scores include all test examples, including invalid responses. VitaminC has one invalid standalone Qwen prediction; RAGTruth has one invalid standalone DeepSeek prediction.

Each LLM's threshold is selected independently on validation, with at most 20% of validation examples routed. Equal-confidence examples are processed together, and “no routing” is a candidate. VitaminC maximizes accuracy, breaking ties by fewer calls. RAGTruth maximizes H F1, then accuracy, then fewer calls. Five-fold grouped validation estimates performance when threshold selection and scoring use different groups. The final threshold is selected on the full validation set and frozen before independent testing.

Accuracy is the fraction of correct labels. Macro-F1 averages the per-class F1 scores with equal class weight. H precision measures how many flagged answers contain hallucinations; H recall measures how many hallucinated answers are detected. H F1 is their harmonic mean, balancing false alarms and missed hallucinations. All tables express these scores as percentages; differences use **percentage points (pp)**.

## 2. Main independent test results

### 2.1 VitaminC v2: fact verification

| Method | Correct / 2,000 | Accuracy (%) | Macro-F1 (%) | LLM calls / 2,000 |
|---|---:|---:|---:|---:|
| JEV only | 1,678 | **83.90** | 81.75 | 0 |
| Qwen only | 1,637 | 81.85 | 80.16 | 2,000 |
| JEV + Qwen | 1,675 | 83.75 | **81.79** | 185 (9.25%) |
| DeepSeek only | 1,548 | 77.40 | 74.48 | 2,000 |
| JEV + DeepSeek | 1,660 | 83.00 | 80.80 | 80 (4.00%) |
| Kimi only | 1,553 | 77.65 | 76.14 | 2,000 |
| JEV + Kimi | 1,675 | 83.75 | 81.62 | 4 (0.20%) |

Each cascade additionally requires 2,000 JEV calls. JEV outperformed each standalone LLM on accuracy in this dataset and request configuration. JEV + Qwen was only 0.15 pp below JEV in accuracy and had a slightly higher Macro-F1, but there is no evidence of an accuracy gain. JEV + Kimi rarely routed and therefore behaved almost identically to JEV.

### 2.2 RAGTruth QA: hallucination detection

| Method | Accuracy (%) | Macro-F1 (%) | H precision (%) | H recall (%) | H F1 (%) | LLM calls / 875 |
|---|---:|---:|---:|---:|---:|---:|
| JEV only | 68.00 | 64.38 | 36.24 | 98.75 | 53.02 | 0 |
| Qwen only | 61.14 | 58.50 | 31.78 | 98.12 | 48.01 | 875 |
| JEV + Qwen | 68.00 | 64.38 | 36.24 | 98.75 | 53.02 | 0 (0.00%) |
| DeepSeek only | **71.66** | **67.30** | **38.93** | 95.62 | **55.33** | 875 |
| JEV + DeepSeek | 67.20 | 63.58 | 35.54 | 97.50 | 52.09 | 142 (16.23%) |
| Kimi only | 70.51 | 66.31 | 37.93 | 96.25 | 54.42 | 875 |
| JEV + Kimi | 67.66 | 63.91 | 35.80 | 96.88 | 52.28 | 210 (24.00%) |

Each cascade additionally requires 875 JEV calls. JEV + Qwen performs **no routing** because this was the best validation policy; its predictions are exactly JEV's predictions, not evidence that combining two models helped.

**Class imbalance matters.** Predicting N for every test answer would yield **81.71% accuracy but 0% H F1**. Thus, none of the evaluated detectors beats this trivial baseline on accuracy; their value is in detecting hallucinations. JEV detected 158 of the 160 hallucinated answers, but also incorrectly flagged 278 of the 715 non-hallucinated answers. High recall with low precision is the main weakness. DeepSeek had the best observed H F1, although its F1 improvement over JEV was not established by the bootstrap interval.

![Independent test scores for VitaminC v2 and RAGTruth QA](assets/result_test_scores.png)

**Figure 1. Main test scores.** The vertical axis lists the evaluation methods. The horizontal axis shows VitaminC accuracy on the left and RAGTruth hallucination F1 on the right, both as percentages from 0 to 100; larger values are better. Colors distinguish JEV, standalone LLMs, and fixed cascades. The extra RAGTruth baseline always predicts “no hallucination” and has zero H F1. Compare methods within each panel: the two panels measure different tasks and metrics.

## 3. Threshold selection and uncertainty

The table separates scores on the same validation data used to choose the final threshold from **out-of-fold (OOF)** scores. For OOF evaluation, each fold uses a threshold selected using only the other four folds; the reported OOF metric is computed over all held-out predictions combined.

| Dataset / cascade | Final threshold | Validation routing (%) | Full-validation primary score (%) | OOF primary score (%) | Test routing (%) |
|---|---:|---:|---:|---:|---:|
| VitaminC / JEV + Qwen | 0.43 | 11.30 | 81.15 | 80.55 | 9.25 |
| VitaminC / JEV + DeepSeek | 0.30 | 4.55 | 80.65 | 80.15 | 4.00 |
| VitaminC / JEV + Kimi | 0.09 | 0.30 | 80.55 | 80.45 | 0.20 |
| RAGTruth / JEV + Qwen | No routing | 0.00 | 67.13 | 66.34 | 0.00 |
| RAGTruth / JEV + DeepSeek | 0.30 | 14.17 | 67.74 | 67.47 | 16.23 |
| RAGTruth / JEV + Kimi | 0.44 | 19.62 | 68.34 | 67.73 | 24.00 |

The primary score is **accuracy for VitaminC** and **H F1 for RAGTruth**. JEV's validation baselines are 80.45% accuracy and 67.13% H F1, respectively. RAGTruth Qwen's OOF score differs from its full-validation no-routing score because the folds independently selected their policies. The 20% constraint applies where the threshold is selected; Kimi's actual RAGTruth test routing rose to 24.00%. We report this change without retuning on the test set.

We estimated 95% percentile confidence intervals using **10,000 paired cluster bootstrap resamples**: entire pages for VitaminC and entire question sources for RAGTruth. Within each resample, all methods use the same selected groups. The seeds are `20261109` and `20261112`, respectively.

| Cascade | VitaminC accuracy difference vs. JEV, pp [95% CI] | RAGTruth H F1 difference vs. JEV, pp [95% CI] |
|---|---:|---:|
| JEV + Qwen | −0.15 [−1.05, +0.75] | 0.00 [0.00, 0.00] |
| JEV + DeepSeek | −0.90 [−1.45, −0.36] | −0.93 [−2.27, +0.36] |
| JEV + Kimi | −0.15 [−0.34, 0.00] | −0.74 [−2.47, +0.94] |

![Cascade score differences relative to JEV with paired bootstrap intervals](assets/result_cascade_differences.png)

**Figure 2. Does routing improve JEV?** The vertical axis lists the three fixed cascades. The horizontal axis is the cascade's score minus JEV's score, in percentage points: accuracy on the left and H F1 on the right. Points show observed differences; horizontal whiskers show their 95% intervals. Zero means the same score, left means lower, and right means higher. The RAGTruth Qwen interval is exactly zero because it uses the same predictions as JEV. An interval containing zero does not prove equal performance or acceptable performance loss. These intervals are not adjusted for multiple comparisons.

The correction counts explain the absence of test accuracy gains. On VitaminC, Qwen corrected 34 JEV errors but introduced 37 new errors; DeepSeek corrected 7 and introduced 25; Kimi corrected none and introduced 3. On RAGTruth, DeepSeek corrected 18 and introduced 25; Kimi corrected 35 and introduced 38. Low JEV confidence alone did not identify cases where the LLM would reliably do better.

## 4. Secondary results: calls, latency, and estimated cost

LLM call reductions should be compared with the **corresponding standalone LLM**, using the same examples. The following RAGTruth comparisons keep that baseline consistent. Latency is in seconds per response.

| Cascade vs. corresponding LLM | LLM call reduction | Accuracy difference (pp) | Mean latency: LLM → cascade | P95 latency: LLM → cascade |
|---|---:|---:|---:|---:|
| JEV + Qwen vs. Qwen | 100.00% | +6.86 | 1.752 → 0.967 | 2.732 → 1.471 |
| JEV + DeepSeek vs. DeepSeek | 83.77% | −4.46 | 1.153 → 1.138 | 1.887 → 2.196 |
| JEV + Kimi vs. Kimi | 76.00% | −2.86 | 2.721 → 1.612 | 5.236 → 4.678 |

P95 is the 95th percentile of recorded per-response latency. Cascades are reconstructed as JEV latency plus LLM latency on routed examples; they exclude retry, queueing, and orchestration overhead. These are not measurements of a separately deployed cascade service. Relative to JEV alone, the nonzero-routing cascades add requests and latency. All four models were actually run on every formal validation and test example to obtain complete baselines; fewer hypothetical cascade calls are not savings already realized during data collection.

**Cost scenario, not an actual-billing savings claim.** Using recorded tokens and the stored historical USD token prices, plus the reported JEV expense of $0.085 averaged over 2,080 RAGTruth requests, JEV + Kimi is estimated at **$0.34074 per 875 test responses**, versus **$1.27838 for Kimi alone**: a **73.35% estimated reduction**. Its reconstructed mean latency falls **40.77%**, while accuracy falls from **70.51% to 67.66%** and H F1 from **54.42% to 52.28%**. The paired accuracy difference CI is **[−4.56, −1.26] pp**, so the accuracy loss should not be described as absent. We did not predefine a tolerable loss or conduct a non-inferiority test.

The historical token prices are Qwen $2/$6, DeepSeek $0.15–$0.30/$0.60–$1.20, and Kimi $2/$10 per million input/output tokens; these are saved assumptions, not current quotes. Actual-billing reconciliation is documented separately and gives different cost conclusions. See the [USD scenario and inputs](code/ragtruth_final_results/cost_comparison.csv) and [billing reconciliation](docs/ragtruth_billing_reconciliation.md). VitaminC has no established JEV price for total-cost comparisons; its standalone Qwen observed-token subtotal is at least $0.66466 under the historical prices, with one request missing usage, so it is not a complete total.

## 5. Interpretation and limits

The evidence supports **task-dependent performance and a resource tradeoff**, rather than a universal model ranking. JEV is strongest on VitaminC accuracy in these runs; DeepSeek has the highest observed RAGTruth H F1. Raw JEV confidence is not a calibrated probability of correctness, and low confidence does not guarantee a better answer from an LLM. Validation gains did not produce an improvement over JEV in the primary independent test metric.

The earlier VitaminC v1 experiment is retained as exploratory history, not pooled with v2. Its audit found that one page accounted for 71.2% of validation examples and 18 of Qwen's 19 net corrections at the selected threshold. This motivated v2's page cap and fresh test sample. Because the evaluated populations changed, differences between v1 and v2 scores cannot establish an improvement caused by the method.

These experiments evaluate verification **given supplied evidence**. They do not evaluate our own retriever, generate new answers, repair hallucinations, or demonstrate an end-to-end RAG system. RAGTruth labels are reduced from annotated spans to whole-answer H/N decisions, and its validation/test hallucination prevalence differs (31.72% versus 18.29%). Results are conditional on these samples, annotations, prompts, API versions, and request settings; bootstrap intervals do not measure API randomness or resolve annotation ambiguity.

A useful next experiment would evaluate a routing model that predicts when an LLM will **correct a JEV error without introducing another**, rather than relying only on JEV confidence. That policy would require separate development data and another untouched test set. It has not been evaluated here.

## 6. Result files and reproducibility

| Evidence | VitaminC v2 | RAGTruth QA |
|---|---|---|
| Main test scores and resource counts | [summary.csv](code/final_eval_results_v2/summary.csv) | [summary.csv](code/ragtruth_final_results/summary.csv) |
| Per-class metrics and confusion matrices | [metrics.json](code/final_eval_results_v2/metrics.json) | [metrics.json](code/ragtruth_final_results/metrics.json) |
| Fixed validation thresholds and request settings | [selected_threshold.json](code/threshold_results_v2/selected_threshold.json) | [selected_threshold.json](code/ragtruth_validation_results/selected_threshold.json) |
| Test uncertainty estimates | [bootstrap.json](code/final_eval_results_v2/bootstrap.json) | [bootstrap.json](code/ragtruth_final_results/bootstrap.json) |
| Data preparation | [split_vitaminc.py](data/split_vitaminc.py) | [prepare_ragtruth.py](data/prepare_ragtruth.py) |

The [README](readme.md) contains the complete experimental history, detailed plots, and collection commands. Direct RAGTruth cascade-versus-LLM comparisons are saved in [tradeoff_comparisons.csv](code/ragtruth_final_results/tradeoff_comparisons.csv). This report's figures can be regenerated from the saved aggregate files without API access:

```bash
python code/plot_submission_results.py
```

With the local expanded data and request checkpoints present, independently recompute scores, routing, threshold choices, and bootstrap intervals:

```bash
python code/verify_v2.py
python code/verify_ragtruth_formal.py
```

These commands perform offline checks and do not issue new model requests. The plotting script requires Matplotlib; the independent verification scripts also require NumPy. Expanded datasets and request checkpoints are excluded from Git; the published aggregate results and submission figures remain available for review.
