# Command reference

Every supported `make` target. All commands run from the project root.

[Back to README](../README.md) | [Install](install.md) | [Pipeline](pipeline.md)

---

| Command | What it does | Typical time |
|---|---|---|
| `make help` | List every target | instant |
| `make build` / `make build-rocm` | Build the CPU / ROCm **development** image | 5-15 min / much longer first time |
| `make up` / `make up-rocm` | Start the development container (JupyterLab) | seconds |
| `make build-prod-cpu` | Build the lean CPU production image | a few minutes |
| `make build-prod-cuda` | Build the lean CUDA production image | longer; pulls the CUDA base |
| `make build-prod-rocm` | Build the lean ROCm production image (MIGraphX) | pulls the ROCm runtime |
| `make prod-cpu` / `prod-cuda` / `prod-rocm` | Run the production dashboard | seconds |
| `make prod-down` | Stop and remove all production containers | seconds |
| `make prod-logs PROD_CONTAINER=...` | Follow production logs | - |
| `make dashboard` | Start the **development** Gradio dashboard on port 7860 | instant |
| `make down` | Stop and remove the development containers | seconds |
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
| `make export-onnx` | Export the detector ONNX and verify parity | under a minute |
| `make export-content-onnx` | Export MiniLM ONNX + tokenizer | a few minutes |
| `make export-fluency-json` | Export the fluency head to JSON | seconds |
| `make fluency-data` / `fluency-train` | Fluency head | minutes |
| `make summary` | Aggregate reports | seconds |
| `make batch-summary` | Per-batch (AUDIO1/AUDIO2) EER breakdown | seconds |
| `make predict INPUT=path` | Score one WAV offline | seconds to a minute |
| `make test` | Run pytest | about a minute |
| `make lint` / `make fmt` | Ruff / black | seconds |

Any development target that runs `docker exec` accepts `CONTAINER=...`; the default is `diploma-jupyter` (CPU). Production containers start the dashboard directly and do not use `docker exec`.

Platform convenience installers live in `scripts/install/`; see [Install and deploy](install.md#optional-install-scripts).

Export segment features and time series from a saved report:

```bash
docker exec -it diploma-jupyter python3 -m scripts.export_features \
  --report /workspace/reports/report.json \
  --output /workspace/reports/feature_export
```
