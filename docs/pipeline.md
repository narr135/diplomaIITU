# Data and pipeline

This guide describes what the repository contains, the raw corpus, and every stage needed to rebuild manifests, synthetic data, features, models and reports.

[Back to README](../README.md)

---

## Data: what is included and what is not

Included in git:

- source code, configs, tests, notebooks;
- small trained bundles: `models/spoof_bundle.joblib`, `models/fluency_bundle.joblib`, `models/fluency_bundle.json`;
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

Expected time: the existing `AUDIO1` clones are reused; the 21 new speakers add roughly 2-4 hours on an RX 7800 XT. The first XTTS run downloads about 1.8 GB and asks you to accept the non-commercial CPML license once. XTTS uses the GPU when PyTorch can see it and falls back to CPU otherwise.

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

Expected time: roughly 30-60 minutes, dominated by WavLM and GMM. WavLM embedding extraction uses the GPU when PyTorch can see one; set `DIPLOMA_DEVICE=cpu` to force CPU. The WavLM encoder is frozen, and the linear head is fitted on CPU, so that part does not need a GPU.

### 8. Final detector and ONNX export

```bash
make train-final-wavlm SLICE=data/manifests/segments_corpus_matched.csv
make export-onnx
```

The first command fits the final WavLM + linear bundle on all matched-corpus segments. The second exports a self-contained ONNX graph and prints the parity check.

Outputs:

- `models/spoof_bundle.joblib` - portable bundle used by the development dashboard when no ONNX exists;
- `models/spoof_bundle.onnx` and `models/spoof_bundle.onnx.json` - 361 MB, ignored by git.

`train-final-wavlm` deletes any stale ONNX next to the bundle, so always re-run `make export-onnx` after retraining.

### 9. Fluency head (optional)

The small `models/fluency_bundle.joblib` is included. `make fluency-train` also writes `models/fluency_bundle.json`, the scikit-learn-free backend used by production. Rebuild only if you change the feature set.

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
