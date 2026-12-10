# Results

Evaluation numbers for the detector, and the caveats that apply when quoting them.

[Back to README](../README.md) | [Pipeline](pipeline.md)

---

## What the numbers mean

The detector is evaluated with **EER** (equal error rate). Lower is better. At the EER point, the false-accept rate and false-reject rate are equal. An EER of 0.65% means roughly six or seven mistakes per thousand balanced decisions.

Matched-corpus segment-level EER:

| Model | Speaker-disjoint CV | Unseen generator (LOGO) |
|---|---|---|
| WavLM + linear | 0.65% | 2.95% |
| LFCC + GMM | 6.35% | 18.72% |
| eGeMAPS + SVM | 11.73% | 36.28% |

WavLM per batch:

| Batch | Speaker-disjoint CV | Unseen generator (LOGO) |
|---|---|---|
| AUDIO1 (old batch) | 0.52% | 3.06% |
| AUDIO2 (new batch) | 0.87% | 3.75% |

The clean-clone ablation (handcrafted baselines) is:

| Model | Speaker CV clean -> matched | LOGO clean -> matched |
|---|---|---|
| eGeMAPS + SVM | 9.78% -> 11.73% | 32.33% -> 36.28% |
| LFCC + GMM | 2.74% -> 6.35% | 19.95% -> 18.72% |

The matched condition is harder for speaker CV; the LOGO change is smaller and within the confidence interval. WavLM is evaluated on the matched corpus only.

These numbers come from held-out folds, not from the final bundle, which is refit on all data for deployment. Do not quote the final bundle's training EER; it is zero by construction.

## Reliability notes

- Authenticity probabilities are Platt-calibrated on 28,356 out-of-fold scores. The decision threshold is unchanged. The calibration prior reflects the corpus class balance (about 29% spoof), not an application-specific prior.
- The fluency head is gated at 0.55. Below that, the rubric-only fluency score is used and the interface says "(rubric)". The head is still trained on read speech, so it remains a proxy on spontaneous answers.
- ASR errors propagate into the transcript, content assessment, pace and pause metrics. Filler and repetition counts are approximate because Whisper tends to clean up disfluencies.
- Content assessment depends on the supplied model answer and key terms. Use aliases for synonyms and adjust the similarity thresholds in `configs/content.yaml` after trying real answers.
- The authenticity verdict is a research estimate, not proof of misconduct. Check the input-quality warning and per-window evidence.
