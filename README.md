# Speaking Feedback and Speech Authenticity

A diploma project that listens to a student's spoken English response and does two things:

1. **Speaking feedback** - measures pace, pauses, filler words, pitch, loudness and vocal stability, then produces a 0-100 report with practical recommendations.
2. **Authenticity check** - estimates whether the recording is a real human voice or synthetic/cloned speech.

Everything runs locally. The final detector runs on CPU, including a self-contained ONNX export. No audio or transcript is sent to a cloud service.

This README is written for group members who do not work with machine learning. You do not need to understand the models to run the dashboard or reproduce the results.

---

## The short version

If you only want to try the dashboard:

```bash
cp .env.example .env
make build
make up
make export-onnx   # one-time: fast CPU detector
make dashboard
```

Then open <http://localhost:7860>. Record or upload an English response, press **Analyze response**, and read the report.

`make export-onnx` converts the included joblib detector into `models/spoof_bundle.onnx`. It downloads the WavLM weights once if they are not cached and takes about a minute. Without it, the dashboard falls back to the much slower PyTorch detector on CPU.

The first analysis downloads Whisper (about 500 MB). ONNX inference needs no WavLM download. Content assessment downloads all-MiniLM-L6-v2 (about 80 MB) the first time a model answer is supplied. After that, the dashboard works offline.

Stop the dashboard with `Ctrl+C`, then stop the container with `make down`. The full sequence, including background dashboards and the dedicated CPU dashboard container, is in “Stopping the dashboard and container” below.

---

## What you need

| Requirement | Notes |
|---|---|
| Linux | Tested on this machine; macOS should work with Docker Desktop, Windows via WSL2 is untested |
| Docker | Version 24 or newer; the `docker compose` plugin is not required |
| Make | The supported entry point for every command |
| Raw corpus | `DATASET/AUDIO1` and `DATASET/AUDIO2` (or set `DIPLOMA_DATA_DIR`); not included in this repository |
| GPU (optional) | Only needed for cloning/training. The dashboard uses the CPU by design |

The CPU image is enough for the dashboard and for scoring single files. The GPU image is used to generate synthetic speech and to extract WavLM embeddings for the full corpus. The dashboard itself always runs on CPU, so a GPU container does not make it faster.

---

## Quick start: dashboard on CPU

```bash
# 1. Optional local settings (Jupyter token, ports)
cp .env.example .env

# 2. Build the CPU image. First build takes roughly 5-15 minutes.
make build

# 3. Start the container (JupyterLab runs in the background)
make up

# 4. One-time: convert the included detector to ONNX for CPU speed
make export-onnx

# 5. In a second terminal, start the dashboard
make dashboard
```

`make export-onnx` writes `models/spoof_bundle.onnx` and its metadata from the included joblib bundle. It downloads WavLM once if needed. If you already have the ONNX files (for example copied from the training machine), skip this step. Without the ONNX files, the dashboard uses the slower PyTorch path.

Open <http://localhost:7860>. The JupyterLab URL is printed by `make url` (default <http://localhost:8888/lab?token=diploma>).

`make dashboard` runs in the foreground. Use a second terminal and leave it open.

Stop the dashboard with `Ctrl+C`. Stop and remove the container with `make down`. The complete shutdown sequence is in “Stopping the dashboard and container” below.

### Dashboard on the GPU image

```bash
make build-rocm
make up-rocm
make dashboard CONTAINER=diploma-jupyter-rocm
```

The commands target the CPU container (`diploma-jupyter`) by default. If only the ROCm container is running, pass `CONTAINER=diploma-jupyter-rocm` to every `make` command that uses `docker exec`:

```bash
make qa CONTAINER=diploma-jupyter-rocm
```

### If a port is already in use

```bash
make up JUPYTER_PORT=8890
make up DASHBOARD_PORT=7862
```

The dashboard inside the container always listens on 7860; `DASHBOARD_PORT` only changes the host port. Open <http://localhost:7862> in that example.

---

## Stopping the dashboard and container

`make dashboard` runs in the foreground. Press `Ctrl+C` in that terminal to stop the dashboard.

Then stop and remove the default containers:

```bash
make down
```

`make down` removes both `diploma-jupyter` (CPU) and `diploma-jupyter-rocm` (GPU) if they exist.

### Dashboard started in the background

If you used `docker exec -d` or started the dedicated CPU-only dashboard container, `Ctrl+C` is not available. Stop the app first:

```bash
docker exec diploma-jupyter pkill -f 'src.dashboard.app'
docker exec diploma-jupyter-rocm pkill -f 'src.dashboard.app'
```

Then stop the containers:

```bash
docker stop diploma-jupyter
docker stop diploma-jupyter-rocm
docker rm -f diploma-dashboard-cpu
```

The last command removes the dedicated CPU-only dashboard container used on some laptops. Adjust the name if you chose a different one.

Check what is still running:

```bash
docker ps
```

Your data, models and reports are stored on the host and are not deleted by stopping or removing the containers.

### Cleanup commands

| Command | Effect |
|---|---|
| `make down` | Stop and remove the default CPU/GPU containers |
| `docker rm -f diploma-dashboard-cpu` | Remove the dedicated CPU dashboard container |
| `make clean` | Stop containers and remove Python caches |
| `make clean-images` | Remove the built images |

---

## What the dashboard shows

| Tab | What it is for |
|---|---|
| **Response** | Record or upload a response. Optional content fields: instructor model answer, key terms, and task presets. Shows the overall score, a metric table, the transcript, recommendations, content summary, pitch, loudness, MFCCs, a speech/pause timeline, and a criteria chart |
| **Vocal stability** | Record a sustained "ahh" for 4-6 seconds. Jitter, shimmer and HNR are only meaningful on a steady vowel, so they live in their own tab |
| **Report** | Build downloadable JSON, HTML and PDF reports from the last analyzed response |
| **Authenticity** | Human-vs-AI estimate for the last response, including per-window scores and an input-quality warning |
| **Model** | Export the current detector as a zip, import another ONNX detector, validate it, activate it, set it as the default, or delete imported models |

The score is **formative feedback**, not an official grade. The authenticity result is a research estimate, not proof of misconduct.

### What "score" means

The 0-100 score combines five criteria:

| Criterion | Weight | Plain-language meaning |
|---|---|---|
| Content | 30% | Semantic similarity to the instructor model answer plus key-term coverage |
| Fluency | 30% | Pauses, filler words, repetitions |
| Pace | 15% | Words per minute compared with a comfortable band |
| Vocal stability | 15% | Pitch variation and, on the vowel tab, jitter/shimmer |
| Loudness | 10% | Consistency and clipping |

A fluency classifier trained on the public Speechocean762 corpus contributes to the fluency criterion. The rubric remains visible and adjustable in `configs/rubric.yaml`.

### Content assessment

Content assessment is optional and is enabled when you supply an instructor model answer in the Response tab. It combines:

- **semantic comparison** - both texts are split into sentence-like units, embedded with `all-MiniLM-L6-v2`, and compared with cosine similarity. The report shows model-answer coverage, response relevance, and whole-answer cosine.
- **key-term search** - normalized phrase matching with optional aliases (`term|alias`). The report lists found and missing terms.

The content score is 70% semantic and 30% key-term coverage by default. If no model answer is supplied, the content criterion is skipped and the remaining weights are renormalized. Optional task presets live in `configs/content.yaml`; the dashboard still accepts custom answers and terms.

---

## Repository contents

```text
.
├── Dockerfile                 One definition for the CPU and ROCm images
├── Makefile                   Supported entry point; no compose plugin needed
├── compose.yaml               Optional, for machines with docker compose
├── pyproject.toml             Tool configuration
├── .env.example               Copy to .env for local settings
├── .dockerignore              Keeps data/models/.git out of the image build
├── configs/
│   ├── paths.yaml             Where data and models live
│   ├── dataset.yaml           Sample rate, segmentation, labels, splits
│   ├── speakers.yaml          Speaker aliases, consent, unassigned files
│   ├── eval.yaml              Evaluation protocol and slice sizes
│   ├── rubric.yaml            Score weights and feedback thresholds
│   └── content.yaml           Content model, weights, key-term presets
├── docker/
│   ├── install-system.sh      apt packages and UID/GID-matched user
│   └── entrypoint.sh          JupyterLab launcher
├── requirements/
│   ├── base.txt               numpy, scipy, pandas, soundfile
│   ├── audio.txt              librosa, openSMILE, parselmouth, faster-whisper
│   ├── ml.txt                 scikit-learn, transformers, matplotlib
│   ├── export.txt             onnx, onnxruntime, optimum
│   ├── app.txt                gradio, fpdf2, jinja2
│   ├── dev.txt                notebook/test/lint tools
│   └── tts.txt                Optional Piper/Coqui synthesis stack
├── src/
│   ├── analysis/              Acoustic, speech, rubric and pipeline code
│   ├── dashboard/             Gradio app, model registry, active-model adapter
│   ├── eval/                  EER, protocols, reports, scoring CLI
│   ├── features/              eGeMAPS, LFCC, WavLM embeddings
│   ├── models/                SVM, GMM, linear heads
│   ├── preprocess/            Channel select, normalise, VAD, segmentation
│   ├── report/                Charts, HTML and PDF report builders
│   ├── asr.py                 faster-whisper wrapper with word timestamps
│   ├── audio.py               Probing and reading helpers
│   ├── config.py              Path and manifest settings
│   ├── export_onnx.py         ONNX export of encoder + head
│   ├── inference.py           Joblib and ONNX detector backends
│   └── speakers.py            Canonical speaker registry
├── scripts/                   Command-line entry points (see below)
├── tests/                     Unit and integration tests
├── notebooks/                 Dataset inventory notebook
├── models/                    Small trained bundles; large ONNX is ignored
├── reports/                   Summary and audits; large eval dumps are ignored
├── data/                      Generated data (ignored)
└── DATASET/
    ├── AUDIO1/              Old batch (64 files, 45 assigned speakers)
    └── AUDIO2/              New batch (43 files, 21 new speakers)
```

The small `models/*.joblib` bundles are included. The 361 MB `spoof_bundle.onnx` is not committed; generate it with `make export-onnx` after training.

---

## Data: what is included and what is not

Included in git:

- source code, configs, tests, notebooks;
- small trained bundles: `models/spoof_bundle.joblib`, `models/fluency_bundle.joblib`;
- headline results: `reports/summary.csv`;
- audits: `reports/audit_corpus_matched.json`, `reports/audit_corpus_clean.json`.

Not included in git:

- `DATASET/` - raw student recordings (personal data);
- `data/` - manifests, transcripts, normalised audio, synthetic audio, features;
- `models/*.onnx` - too large for a normal Git repository;
- `reports/eval_*/scores.csv` - large per-segment score dumps.

You can regenerate everything from the raw corpus with the commands below. The repository is intentionally not a snapshot of the dataset.

### Raw corpus facts

| Property | Value |
|---|---|
| Files | 107 (64 in `AUDIO1`, 43 in `AUDIO2`) |
| Duration | about 7.39 hours |
| Size | 5.1 GB |
| Format | WAV PCM s16le |
| Sample rate | 48 kHz (105 files), 44.1 kHz (2 files) |
| Channels | Stereo; one side is silent in 100 files |
| Active channel | Detected per file (right in 51, left in 56) |
| Speakers | 66 assigned, 2 unassigned |

Filename conventions:

- `AUDIO1`: `Surname_Name[_take].MOV.wav`.
- `AUDIO2`: `Surname Name (take).wav`.

`Nurlanuly Margulan` appears in both batches and is treated as one student, so both recordings stay in the same fold. The two `IMG_*.MOV.wav` files in `AUDIO1` cannot be mapped automatically and are excluded until assigned.

The new batch adds 21 speakers; the old batch is not replaced. The inventory scans `DATASET/` recursively, so both folders are picked up together.

---

## Full pipeline, step by step

The pipeline is numbered. Run each stage from the project root. Most commands print a summary of what they produced.

### 0. Place the raw data

```bash
# DATASET/ contains AUDIO1/ and AUDIO2/. Both are scanned recursively.
ls DATASET/AUDIO1 | head
ls DATASET/AUDIO2 | head
```

If the folder lives somewhere else, set `DIPLOMA_DATA_DIR` before running commands:

```bash
export DIPLOMA_DATA_DIR=/path/to/DATASET
```

### 1. Inventory and quality checks

```bash
make inventory
make qa
make manifest
```

What you get:

- `reports/dataset_inventory.{csv,json,md}` - file list, durations, levels;
- `reports/audio_qa.{csv,json,md}` - channel/silence checks;
- `data/manifests/human.csv` - one row per recording with speaker, consent, split and fold.

Expected time: under a minute.

### 2. Normalise and segment

```bash
make preprocess
```

What you get:

- `data/processed/16k/<speaker>/<recording>.wav` - 16 kHz mono;
- `data/manifests/segments_human.csv` - 4-second windows with offsets, speech ratio and level.

Current combined run: 107 recordings -> **10,202 segments** (11.3 hours of window-time).

Expected time: a few minutes; about 534 MB of normalised audio.

### 3. Transcribe

```bash
make transcribe
```

This uses faster-whisper `small.en`. To use a bigger model:

```bash
make transcribe MODEL=large-v3
```

What you get:

- `data/manifests/transcripts.csv` - one row per recording;
- `data/processed/transcripts/<speaker>/<recording>.json` - words with timestamps.

Current combined run: 105 transcriptions, all English, none empty.

Expected time: several minutes on CPU; the first run downloads the Whisper model.

### 4. Build the room-tone bank (optional but recommended)

```bash
make noise-bank
```

This collects quiet gaps from the human recordings. The synthetic clips use room tone from other folds, so the detector cannot learn "real recording vs clean studio".

Output: `data/channel/noise_bank.npz`.

### 5. Generate synthetic negatives (GPU and TTS stack)

This stage is only needed if you want to rebuild the training corpus. The dashboard does not need it.

The default image does not include Coqui TTS. On the ROCm image:

```bash
make build-rocm INSTALL_TTS=1
make up-rocm

docker exec -u root diploma-jupyter-rocm apt-get update
docker exec -u root diploma-jupyter-rocm apt-get install -y espeak-ng
docker exec diploma-jupyter-rocm pip install "coqui-tts==0.26.2"
```

The version pin matters: newer Coqui releases require `torchcodec`, which is not compatible with this ROCm PyTorch build.

Then generate the clones:

```bash
make piper CONTAINER=diploma-jupyter-rocm
make piper-matched CONTAINER=diploma-jupyter-rocm
make corpus-xtts CONTAINER=diploma-jupyter-rocm
```

What you get:

- `data/synthetic/piper_matched/...` - Piper voices;
- `data/synthetic/xtts_matched/...` - XTTS clips that imitate each student;
- `data/synthetic/xtts/...` - clean versions for the ablation;
- `data/manifests/segments_xtts_{clean,matched}.csv`, `segments_piper{,_matched}.csv`.

Expected time: the existing `AUDIO1` clones are reused; the 21 new speakers add roughly 2-4 hours on an RX 7800 XT. The first XTTS run downloads about 1.8 GB and asks you to accept the non-commercial CPML license once.

### 6. Build the evaluation slices

```bash
make slice-corpus CONTAINER=diploma-jupyter-rocm
make slice-corpus-clean CONTAINER=diploma-jupyter-rocm
```

This combines human segments, matched clones and a capped set of Piper clips into one manifest per condition. Each command also runs an audit that checks for duplicate IDs, groups crossing folds, label mistakes, missing files and clone/source fold mismatches.

Outputs:

- `data/manifests/segments_corpus_matched.csv`;
- `data/manifests/segments_corpus_clean.csv`;
- `reports/audit_corpus_{matched,clean}.json`.

### 7. Features and evaluation

The full matched-corpus pipeline:

```bash
make corpus-eval
```

This runs, in order:

1. `slice-corpus`;
2. eGeMAPS and LFCC feature extraction;
3. SVM and GMM evaluation in speaker-disjoint CV and leave-one-generator-out (LOGO);
4. WavLM embedding extraction;
5. linear-head evaluation;
6. `reports/summary.csv`.

The helper script defaults to the ROCm container. To use the CPU container:

```bash
CONTAINER=diploma-jupyter bash scripts/run_corpus_eval.sh
```

The clean ablation:

```bash
make clean-ablation
```

This runs the same features and SVM/GMM evaluation on the clean-clone slice. Compare it with the matched numbers to see how much the task depended on channel artefacts.

Expected time: roughly 30-60 minutes, dominated by WavLM and GMM.

### 8. Final detector and ONNX export

```bash
make train-final-wavlm SLICE=data/manifests/segments_corpus_matched.csv
make export-onnx
```

The first command fits the final WavLM + linear bundle on all matched-corpus segments. The second exports a self-contained ONNX graph and prints the parity check.

Outputs:

- `models/spoof_bundle.joblib` - portable bundle used when no ONNX exists;
- `models/spoof_bundle.onnx` and `models/spoof_bundle.onnx.json` - 361 MB, ignored by git.

`train-final-wavlm` deletes any stale ONNX next to the bundle, so always re-run `make export-onnx` after retraining.

### 9. Fluency head (optional)

The small `models/fluency_bundle.joblib` is included. Rebuild it only if you change the feature set.

Download Speechocean762 (CC BY 4.0, about 520 MB):

```bash
mkdir -p data/external
curl -L -o data/external/speechocean762.tar.gz \
  https://www.openslr.org/resources/101/speechocean762.tar.gz

make fluency-data
make fluency-train
```

Expected time: a few minutes; the feature build is parallel.

### 10. Aggregate results

```bash
make summary
```

`reports/summary.csv` collects pooled and per-generator EER, confidence intervals and recording-level results for every report in `reports/eval_*`.

---

## Command reference

| Command | What it does | Typical time |
|---|---|---|
| `make help` | List every target | instant |
| `make build` / `make build-rocm` | Build the CPU / GPU image | 5-15 min / much longer first time |
| `make up` / `make up-rocm` | Start the container | seconds |
| `make dashboard` | Start the Gradio dashboard on port 7860 | instant |
| `make down` | Stop and remove the containers | seconds |
| `make logs` | Follow container logs | - |
| `make shell` | Open bash inside the container | instant |
| `make inventory` | Scan DATASET and write the raw manifest | seconds |
| `make qa` | Per-file channel/level/silence checks | seconds |
| `make manifest` | Build `human.csv` and folds | seconds |
| `make preprocess` | 16 kHz, VAD, segment index | minutes |
| `make transcribe` | Whisper transcripts | minutes |
| `make noise-bank` | Build the room-tone bank | seconds |
| `make piper` | Generate Piper clips | minutes |
| `make piper-matched` | Generate channel-matched Piper clips | minutes |
| `make corpus-xtts` | Generate XTTS clones | hours |
| `make slice-corpus` / `slice-corpus-clean` | Build and audit slices | under a minute |
| `make features SLICE=...` | eGeMAPS + LFCC | minutes |
| `make features-wavlm SLICE=...` | WavLM embeddings | minutes on GPU |
| `make eval SLICE=...` | SVM + GMM, CV + LOGO | minutes |
| `make eval-wavlm SLICE=...` | Linear head on WavLM | minutes |
| `make corpus-eval` | Full matched-corpus pipeline | about an hour |
| `make clean-ablation` | Clean-slice comparison | minutes |
| `make train-final-wavlm` | Fit the final detector | seconds |
| `make export-onnx` | Export ONNX and verify parity | under a minute |
| `make fluency-data` / `fluency-train` | Fluency head | minutes |
| `make summary` | Aggregate reports | seconds |
| `make batch-summary` | Per-batch (AUDIO1/AUDIO2) EER breakdown | seconds |
| `make predict INPUT=path` | Score one WAV offline | seconds to a minute |
| `make test` | Run pytest | about a minute |
| `make lint` / `make fmt` | Ruff / black | seconds |

Any target that runs `docker exec` accepts `CONTAINER=...`; the default is `diploma-jupyter` (CPU).

---

## Offline detector CLI

```bash
make predict INPUT=data/processed/16k/<speaker>/<recording>.wav
```

Or directly:

```bash
docker exec -it diploma-jupyter python3 -m scripts.predict \
  --input /workspace/data/processed/16k/<speaker>/<recording>.wav
```

The CLI prints a JSON object with the decision, spoof probability, raw score, threshold, window count and input quality. The path must be inside the mounted project (`/workspace/...`).

The predictor uses the ONNX graph when `models/spoof_bundle.onnx` exists, and the joblib bundle otherwise.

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

### Reliability notes

- Authenticity probabilities are Platt-calibrated on 28,356 out-of-fold scores. The decision threshold is unchanged. The calibration prior reflects the corpus class balance (about 29% spoof), not an application-specific prior.
- The fluency head is gated at 0.55. Below that, the rubric-only fluency score is used and the interface says "(rubric)". The head is still trained on read speech, so it remains a proxy on spontaneous answers.
- ASR errors propagate into the transcript, content assessment, pace and pause metrics. Filler and repetition counts are approximate because Whisper tends to clean up disfluencies.
- Content assessment depends on the supplied model answer and key terms. Use aliases for synonyms and adjust the similarity thresholds in `configs/content.yaml` after trying real answers.
- The authenticity verdict is a research estimate, not proof of misconduct. Check the input-quality warning and per-window evidence.

---

## Running on a CPU-only laptop

The dashboard defaults to `base.en`, greedy decoding (`beam=1`) and half the logical cores. On a 4-core / 8-thread laptop this is the recommended balance.

| Command | ASR | Decoding | Threads |
|---|---|---|---|
| `make dashboard` | `base.en` | beam 1 | automatic (half logical) |
| `make dashboard-fast` | `tiny.en` | beam 1 | 4 |
| `make dashboard ASR_MODEL=small.en ASR_BEAM=5` | `small.en` | beam 5 | automatic |

**Check the detector backend.** In the Authenticity tab, the detail line shows `Feature: wavlm-onnx` or `Feature: wavlm`. If it says `wavlm`, the dashboard is using the joblib/PyTorch path, which is much slower on CPU and also triggers the scikit-learn version warning. Generate the ONNX bundle once:

```bash
make export-onnx
```

Alternatively, copy `models/spoof_bundle.onnx` and `models/spoof_bundle.onnx.json` from the training machine. Restart the dashboard; the ONNX Runtime path is used automatically.

Each analysis prints a line like:

```text
[timings] {'load_audio': 0.2, 'acoustic': 1.1, 'asr': 42.3, ...}
```

Use it to see whether ASR or the detector dominates. The first analysis downloads Whisper, and WavLM if the joblib is used; the first content assessment downloads MiniLM. Leave the model answer empty if content assessment is not needed.

---

## Tests and code quality

```bash
make test
make lint
```

Both run inside the container. If only the ROCm container is running:

```bash
make test CONTAINER=diploma-jupyter-rocm
make lint CONTAINER=diploma-jupyter-rocm
```

The suite covers metrics and splits, feature extraction, preprocessing, manifest audits, the analysis pipeline, content assessment, report rendering, the dashboard handlers, ONNX inference and the model registry. Current suite: 99 tests, passing in the CPU and ROCm images.

---

## Privacy and data use

- Raw student recordings and transcripts are **not** committed and are excluded from the Docker build context.
- The corpus is used with signed consent for voice cloning.
- Speechocean762 is licensed CC BY 4.0; the download is not committed.
- XTTS-v2 is used under the non-commercial CPML license.
- The authenticity model is trained on this corpus and synthetic clones. It is a research estimate and can be wrong, especially on poor-quality or out-of-domain audio. It is not proof of misconduct.

---

## Troubleshooting

### Docker and containers

**`docker: command not found` or permission denied**
Start Docker and make sure your user can run it:

```bash
docker ps
```

If that fails with a permission error, add your user to the `docker` group and log out/in.

**`docker compose` is missing**
Expected. The Makefile uses plain `docker`; ignore the compose file.

**The container name does not match**
The CPU container is `diploma-jupyter`; the ROCm container is `diploma-jupyter-rocm`. Commands default to the CPU name. If only the GPU container is running:

```bash
make preprocess CONTAINER=diploma-jupyter-rocm
```

**Files are owned by root or cannot be written**
Rebuild the image so it uses your UID/GID:

```bash
make build
```

The Makefile passes `id -u` and `id -g` automatically.

**Port 8888 or 7860 is already in use**

```bash
make up JUPYTER_PORT=8890
make up DASHBOARD_PORT=7862
```

The dashboard inside the container stays on 7860; only the host mapping changes.

**Jupyter asks for a password**
Use the token from `make url`, or set `JUPYTER_TOKEN` in `.env`.

### Dashboard

**`make dashboard` says the container is not running**
Run `make up` (CPU) or `make up-rocm` (GPU) first.

**The dashboard is slow on the first analysis**
The first request downloads Whisper `small.en` (about 500 MB), and if the joblib detector is used, WavLM (about 360 MB). The first content assessment downloads MiniLM-L6 (about 80 MB). Wait once; later requests reuse the cache.

**The dashboard cannot download models**
The first run needs internet access to Hugging Face. If the machine is offline, download the models elsewhere and mount `~/.cache/huggingface`, or use the self-contained ONNX graph.

**The authenticity panel says no model is loaded**
The dashboard looks for `models/spoof_bundle.onnx` or `models/spoof_bundle.joblib`. The joblib bundle is included; if it is missing, train one:

```bash
make train-final-wavlm SLICE=data/manifests/segments_corpus_matched.csv
```

**Model import is rejected**
The importer accepts self-contained ONNX detectors only, with input `input_values`, output `score`, and a metadata JSON containing `feature`, `threshold`, `scale` and `sample_rate`. Use the Model tab's exported zip as the reference format.

**Model import warns about missing smoke clips**
The validator uses two short clips under `data/dashboard/`. They are not committed because they contain student audio. If both are missing, validation falls back to a synthetic tone and the warning is informational; the model can still be imported. Create `smoke_human.wav` and `smoke_clone.wav` for a human/clone smoke check.

**Content assessment says "No model answer supplied"**
Fill the instructor model answer in the Response tab, or add a preset to `configs/content.yaml`. An empty model answer skips content and renormalizes the remaining score weights.

**Key terms are reported as missing**
Key terms are matched as normalized phrases. Add spelling variants as aliases with `|`, for example `synthetic speech|cloned speech|AI-generated speech`.

**The fluency row says "gated; rubric used"**
The fluency classifier was not confident enough, so the rule-based fluency score is used instead. Adjust `model_gate` in `configs/rubric.yaml` if the gate is too strict.

**The PDF looks plain**
That is intentional: the report is designed to be readable and printable, not decorative.

### Dataset and pipeline

**`DATASET/` is missing**
Place the raw corpus at `./DATASET` with `AUDIO1/` and `AUDIO2/` subfolders, or set `DIPLOMA_DATA_DIR` to the folder that contains both. The folder is read-only from the pipeline's point of view.

**`FileNotFoundError` in a later stage**
Run the stages in order: inventory, qa, manifest, preprocess, transcribe, noise-bank, then the synthetic/slice stages. Later stages read manifests produced by earlier ones.

**Stereo files with one silent channel**
The pipeline detects and keeps the active channel per file. Do not convert the corpus to mono beforehand; that would discard the wrong channel in about half the files.

**Whisper returns empty or very short text**
Check `reports/transcripts_summary.json`. A low-confidence recording usually means sparse speech or a noisy file; the pipeline flags it rather than silently accepting it.

### GPU, ROCm and TTS

**GPU is not visible in the container**

```bash
ls /dev/kfd /dev/dri
docker exec diploma-jupyter-rocm python3 -c \
  "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Make sure your user is in the `video` and `render` groups. `make up-rocm` passes the host GIDs automatically.

**The first ROCm build is enormous**
The `rocm/pytorch` base image is tens of gigabytes. Later builds reuse the cache.

**`import TTS` fails after installing Coqui**
Use Coqui 0.26.2:

```bash
docker exec diploma-jupyter-rocm pip install "coqui-tts==0.26.2"
```

Newer versions require `torchcodec`, which is not compatible with the ROCm PyTorch build used here.

**XTTS asks for a license**
The first run prompts for the non-commercial CPML terms. Answer `y` once. The downloaded model is cached under `data/synthetic/xtts/tts_home`.

**`espeak-ng` is missing**
XTTS needs it for phonemisation:

```bash
docker exec -u root diploma-jupyter-rocm apt-get update
docker exec -u root diploma-jupyter-rocm apt-get install -y espeak-ng
```

**The clone run is extremely slow on CPU**
Use the ROCm container for `corpus-xtts`. The CPU image can run it but will take far longer.

### Disk, memory and rebuilds

**The project directory is very large**
`DATASET/`, `data/`, `models/*.onnx` and `reports/eval_*/scores.csv` account for most of it. They are excluded from git and from the Docker build context. Remove old generated data if you need space.

**`pip` times out during a build**
PyPI can be slow. Retry the build; the cached layers are reused. For a manual install:

```bash
docker exec diploma-jupyter-rocm pip install --timeout 120 --retries 5 <package>
```

**After changing requirements, the image is stale**
Rebuild:

```bash
make build
make build-rocm
```

**I want a clean rebuild**
`make clean` stops containers and removes caches. `make clean-images` removes the images. Your data and models on disk are not deleted.

---

## Conventions for contributors

- Use `python3` in the ROCm container; the base image has no `python` alias.
- `PYTHONPATH=/workspace` is set in the image, so `from src...` imports work from notebooks.
- Manifests use `label=0` for human and `label=1` for synthetic.
- A `group_id` never crosses a train/test boundary. Clones inherit the source speaker's group and fold.
- Raw data is never modified.
- Reports are machine-readable first: `metrics.json`, `per_fold.csv`, `scores.csv`, `det.png`, `summary.csv`.

---

## License

The source code is provided for the diploma project. Third-party data and models keep their own licenses:

- Speechocean762: CC BY 4.0.
- XTTS-v2 / Coqui: non-commercial CPML.
- WavLM: MIT.
- Whisper: MIT.
- all-MiniLM-L6-v2: Apache 2.0.
- Piper voices: check the individual voice licenses.

Student recordings are not redistributed.
