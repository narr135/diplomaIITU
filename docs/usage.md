# Using the dashboard

The dashboard is a local Gradio app. Start it with the development or production commands in [Install and deploy](install.md), then open the printed URL.

[Back to README](../README.md)

---

## What the dashboard shows

| Tab | What it is for |
|---|---|
| **Response** | Record or upload a response. Optional content fields: instructor model answer, key terms, and task presets. Optional question timing enables per-answer features and response latency. Shows the overall score, a metric table, the transcript, recommendations, content summary, pitch, loudness, MFCCs, a speech/pause timeline, and a criteria chart |
| **Vocal stability** | Record a sustained "ahh" for 4-6 seconds. Jitter, shimmer and HNR are only meaningful on a steady vowel, so they live in their own tab |
| **Report** | Build downloadable JSON, HTML and PDF reports from the last analyzed response, and export segment features/time series as CSV and JSON |
| **Authenticity** | Human-vs-AI estimate for the last response, including per-window scores and an input-quality warning |
| **Model** | Export the current detector as a zip, import another ONNX detector, validate it, activate it, set it as the default, or delete imported models |

The score is **formative feedback**, not an official grade. The authenticity result is a research estimate, not proof of misconduct.

## What is measured

**Acoustic analysis:** fundamental frequency (median, mean, spread, semitone variation), intensity (mean, variability, percentile range, dynamics), MFCCs, and input quality. Jitter, shimmer and HNR are measured on the separate sustained-vowel tab because they are only meaningful for steady phonation.

**Speech analysis:** words per minute, articulation rate, speech/pause proportion, pause count and duration, fillers/hesitations, repetitions, self-corrections, incomplete-phrase heuristics, and response latency when question timing is supplied.

## What "score" means

The 0-100 score combines five criteria:

| Criterion | Weight | Plain-language meaning |
|---|---|---|
| Content | 30% | Semantic similarity to the instructor model answer plus key-term coverage |
| Fluency | 30% | Pauses, filler words, repetitions |
| Pace | 15% | Words per minute compared with a comfortable band |
| Vocal stability | 15% | Pitch variation and, on the vowel tab, jitter/shimmer |
| Loudness | 10% | Consistency and clipping |

A fluency classifier trained on the public Speechocean762 corpus contributes to the fluency criterion. The rubric remains visible and adjustable in `configs/rubric.yaml`.

## Content assessment

Content assessment is optional and is enabled when you supply an instructor model answer in the Response tab. It combines:

- **semantic comparison** - both texts are split into sentence-like units, embedded with `all-MiniLM-L6-v2`, and compared with cosine similarity. The report shows model-answer coverage, response relevance, and whole-answer cosine.
- **key-term search** - normalized phrase matching with optional aliases (`term|alias`). The report lists found and missing terms.

The content score is 70% semantic and 30% key-term coverage by default. If no model answer is supplied, the content criterion is skipped and the remaining weights are renormalized. Optional task presets live in `configs/content.yaml`; the dashboard still accepts custom answers and terms.

---

## Feature and time-series export

After analysis, the **Report** tab can export a ZIP containing:

- `features.csv` and `features.json`;
- `time_series.csv` and `time_series.json`;
- all four files are also bundled as `feature_export.zip`.

The report JSON itself also contains the segment feature table under `features`.

Features are calculated for:

- the **entire spoken response**;
- the **beginning, middle and end** thirds of the response;
- fixed **5, 10 and 20 second** windows;
- up to 3 seconds **before and after every prolonged pause** (pause >= 1.0 s);
- **individual answers**, when question timing is supplied.

Each feature row includes fundamental-frequency statistics, words per minute, articulation rate, speech/pause proportion, pause durations, intensity statistics, filler/repetition/self-correction counts, incomplete-phrase heuristics, response latency for answers, and dynamic measures such as F0/intensity slope, local extrema and abrupt shifts.

### Question timing

Open **Question timing** in the Response tab and enter one boundary per line:

```text
Q1 | 0.0 | 4.2
Q2 | 5.0 | 9.3
```

The format is `id | question start | question end`; the two-column form `start | end` is also accepted. The answer window runs from the question end to the next question start (or the response end), and response latency is measured from the question end to the first word in that answer.

### Time series

The time-series table contains one row per acoustic contour sample:

| Column | Meaning |
|---|---|
| `time_s` | Time in seconds |
| `f0_hz` | Fundamental frequency, empty for unvoiced frames |
| `intensity_db` | Frame intensity in dBFS |
| `speech` | 1 inside an ASR word interval |
| `pause` | 1 inside a detected pause |

### Optional eGeMAPS

Tick **Include eGeMAPS 88 features** before exporting to add the eGeMAPSv02 functionals to every feature row. This requires openSMILE, which is included in the development image but not in the lean production image. The columns are prefixed with `egemaps_`.

Reference: [eGeMAPS parameter set](https://humlab-speech.github.io/superassp/reference/eGeMAPS.html) and the [original eGeMAPS paper](https://mediatum.ub.tum.de/doc/1523509/file.pdf).

### CLI export

The dashboard export is convenient for one recording. For reports saved as JSON, the same bundle can be produced from the command line:

```bash
docker exec -it diploma-jupyter python3 -m scripts.export_features \
  --report /workspace/reports/report.json \
  --output /workspace/reports/feature_export
```

Add eGeMAPS by passing the source audio and the flag:

```bash
docker exec -it diploma-jupyter python3 -m scripts.export_features \
  --report /workspace/reports/report.json \
  --audio /workspace/data/processed/16k/<speaker>/<recording>.wav \
  --output /workspace/reports/feature_export \
  --egemaps
```

---

## Offline detector CLI

The detector can also be run without the dashboard:

```bash
make predict INPUT=data/processed/16k/<speaker>/<recording>.wav
```

Or directly:

```bash
docker exec -it diploma-jupyter python3 -m scripts.predict \
  --input /workspace/data/processed/16k/<speaker>/<recording>.wav
```

The CLI prints a JSON object with the decision, spoof probability, raw score, threshold, window count and input quality. The path must be inside the mounted project (`/workspace/...`).

The predictor uses the ONNX graph when `models/spoof_bundle.onnx` exists, and the joblib bundle otherwise. This CLI is a development tool; the production image does not include the scripts directory.

---

## Running on a CPU-only laptop

Use the **production CPU image**; it contains only the runtime and starts the dashboard directly.

```bash
make build-prod-cpu
make prod-cpu
```

The dashboard defaults to `base.en`, greedy decoding (`beam=1`) and half the logical cores. On a 4-core / 8-thread laptop this is the recommended balance.

| Command | ASR | Decoding | Threads |
|---|---|---|---|
| `make prod-cpu` | `base.en` | beam 1 | automatic (half logical) |
| `make prod-cpu ASR_MODEL=tiny.en ASR_BEAM=1 ASR_THREADS=4` | `tiny.en` | beam 1 | 4 |
| `make prod-cpu ASR_MODEL=small.en ASR_BEAM=5` | `small.en` | beam 5 | automatic |

Add `PROD_PORT=7862` if port 7860 is already used by the development dashboard.

**Detector backend.** Production expects `models/spoof_bundle.onnx` and its `.onnx.json`. It has no PyTorch or scikit-learn, so there is no slow joblib fallback. Prepare the models in the development container first:

```bash
make export-onnx
make export-content-onnx
make export-fluency-json
```

or copy the whole `models/` directory from the training machine. In the Authenticity tab the detail should say `Feature: wavlm-onnx`.

Each analysis prints a line like:

```text
[timings] {'load_audio': 0.2, 'acoustic': 1.1, 'asr': 42.3, ...}
```

Use it to see whether ASR or the detector dominates. The first analysis downloads Whisper. Content assessment uses the local MiniLM ONNX encoder; no Hugging Face download is needed. Leave the model answer empty if content assessment is not needed.

The development dashboard (`make dashboard`) is still available for debugging, but it includes PyTorch and the full toolchain and is slower on CPU.
