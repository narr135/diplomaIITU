# Development

Repository layout, tests, privacy, conventions and licenses.

[Back to README](../README.md)

---

## Repository contents

```text
.
├── README.md                  Project overview and quick start
├── docs/                      Install, usage, pipeline, commands, results, troubleshooting
├── Dockerfile                 Development image (Jupyter + full toolchain)
├── Dockerfile.prod            Lean production dashboard image (CPU/CUDA/ROCm)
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
│   ├── install-system.sh      Development apt packages and UID/GID-matched user
│   ├── install-runtime.sh     Minimal production apt packages and Python venv
│   └── entrypoint.sh          JupyterLab launcher
├── requirements/
│   ├── base.txt               numpy, scipy, pandas, soundfile
│   ├── audio.txt              librosa, openSMILE, parselmouth, faster-whisper
│   ├── ml.txt                 scikit-learn, transformers, matplotlib
│   ├── export.txt             onnx, onnxruntime, optimum
│   ├── app.txt                gradio, fpdf2, jinja2
│   ├── runtime.txt            Lean production dependencies
│   ├── dev.txt                notebook/test/lint tools
│   └── tts.txt                Optional Piper/Coqui synthesis stack
├── src/
│   ├── analysis/              Acoustic, speech, feature-export and rubric code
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
│   ├── runtime.py             Device and ONNX provider selection
│   └── speakers.py            Canonical speaker registry
├── scripts/                   Command-line entry points and platform installers
├── tests/                     Unit and integration tests
├── notebooks/                 Dataset inventory notebook
├── models/                    Small joblib/JSON bundles; ONNX and MiniLM exports
├── reports/                   Summary and audits; large eval dumps are ignored
├── data/                      Generated data (ignored)
└── DATASET/
    ├── AUDIO1/              Old batch (64 files, 45 assigned speakers)
    └── AUDIO2/              New batch (43 files, 21 new speakers)
```

Production needs `models/spoof_bundle.onnx`, `models/fluency_bundle.json` and `models/minilm/` in addition to the source code. The large ONNX files are not committed; create them with the export commands in [Install and deploy](install.md#step-2-prepare-deployment-models), or copy `models/` from the training machine. The development image can rebuild them at any time.

## Data: what is included and what is not

For corpus facts and the pipeline, see [Data and pipeline](pipeline.md#data-what-is-included-and-what-is-not).

## Tests and code quality

```bash
make test
make lint
```

Both run inside the **development** container. If only the ROCm development container is running:

```bash
make test CONTAINER=diploma-jupyter-rocm
make lint CONTAINER=diploma-jupyter-rocm
```

The production images do not include pytest or lint tools; they are runtime-only.

The suite covers metrics and splits, feature extraction, preprocessing, manifest audits, the analysis pipeline, content assessment, report rendering, the dashboard handlers, ONNX inference and the model registry. Current suite: 100 tests, passing in the CPU and ROCm development images.

## Privacy and data use

- Raw student recordings and transcripts are **not** committed and are excluded from the Docker build context.
- The corpus is used with signed consent for voice cloning.
- Speechocean762 is licensed CC BY 4.0; the download is not committed.
- XTTS-v2 is used under the non-commercial CPML license.
- The authenticity model is trained on this corpus and synthetic clones. It is a research estimate and can be wrong, especially on poor-quality or out-of-domain audio. It is not proof of misconduct.

## Conventions for contributors

- Use `python3` in the ROCm container; the base image has no `python` alias.
- `PYTHONPATH=/workspace` is set in the image, so `from src...` imports work from notebooks.
- Manifests use `label=0` for human and `label=1` for synthetic.
- A `group_id` never crosses a train/test boundary. Clones inherit the source speaker's group and fold.
- Raw data is never modified.
- Reports are machine-readable first: `metrics.json`, `per_fold.csv`, `scores.csv`, `det.png`, `summary.csv`.

## License

The source code is provided for the diploma project. Third-party data and models keep their own licenses:

- Speechocean762: CC BY 4.0.
- XTTS-v2 / Coqui: non-commercial CPML.
- WavLM: MIT.
- Whisper: MIT.
- all-MiniLM-L6-v2: Apache 2.0.
- Piper voices: check the individual voice licenses.

Student recordings are not redistributed.
