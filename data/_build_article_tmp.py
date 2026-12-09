import ast
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from scipy.special import expit

ROOT = Path("/workspace")
OUT = ROOT / "article_methods_results.docx"
REPORTS = ROOT / "reports"
TABLE = 0
FIGURE = 0

document = Document()
section = document.sections[0]
section.page_width = Cm(21.0)
section.page_height = Cm(29.7)
section.top_margin = Cm(2.0)
section.bottom_margin = Cm(2.5)
section.left_margin = Cm(3.0)
section.right_margin = Cm(1.0)

normal = document.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)
normal.paragraph_format.line_spacing = 1.0
normal.paragraph_format.space_before = Pt(0)
normal.paragraph_format.space_after = Pt(0)

for style_name, size in (("Heading 1", 12), ("Heading 2", 12)):
    try:
        style = document.styles[style_name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = False
        style.font.color.rgb = RGBColor(0, 0, 0)
    except KeyError:
        pass

footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = footer.add_run()
begin = OxmlElement("w:fldChar")
begin.set(qn("w:fldCharType"), "begin")
instr = OxmlElement("w:instrText")
instr.set(qn("xml:space"), "preserve")
instr.text = "PAGE"
end = OxmlElement("w:fldChar")
end.set(qn("w:fldCharType"), "end")
run._r.append(begin)
run._r.append(instr)
run._r.append(end)
run.font.name = "Times New Roman"
run.font.size = Pt(10)


def body(text, bold=False, italic=False, size=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    paragraph = document.add_paragraph()
    paragraph.alignment = align
    paragraph.paragraph_format.first_line_indent = Cm(1.25)
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)


def lead(label, text):
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.first_line_indent = Cm(1.25)
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(label)
    run.bold = False
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)
    run = paragraph.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)


def heading(text, level=1):
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run(text)
    run.bold = False
    run.italic = False
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)


def listing(text):
    for line in text.splitlines():
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.0
        run = paragraph.add_run(line if line else " ")
        run.font.name = "Courier New"
        run.font.size = Pt(8.5)


def table_caption(text):
    global TABLE
    TABLE += 1
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run(f"Table {TABLE}. {text}")
    run.italic = False
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)


def figure_caption(text):
    global FIGURE
    FIGURE += 1
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(f"Figure {FIGURE}. {text}")
    run.italic = False
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)


def add_table(headers, rows, caption, font_size=9):
    table_caption(caption)
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = ""
        run = cell.paragraphs[0].add_run(header)
        run.bold = False
        run.italic = False
        run.font.name = "Times New Roman"
        run.font.size = Pt(font_size)
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = ""
            run = cells[index].paragraphs[0].add_run(str(value))
            run.bold = False
            run.italic = False
            run.font.name = "Times New Roman"
            run.font.size = Pt(font_size)


def add_figure(path, caption, width=5.8):
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(width))
    figure_caption(caption)


REPORT_DIRS = {
    ("eGeMAPS + SVM", "Speaker CV"): "eval_corpus_matched_egemaps_svm_speaker_cv",
    ("eGeMAPS + SVM", "LOGO"): "eval_corpus_matched_egemaps_svm_logo",
    ("LFCC + GMM", "Speaker CV"): "eval_corpus_matched_lfcc_gmm_speaker_cv",
    ("LFCC + GMM", "LOGO"): "eval_corpus_matched_lfcc_gmm_logo",
    ("WavLM + linear", "Speaker CV"): "eval_corpus_matched_wavlm_linear_speaker_cv",
    ("WavLM + linear", "LOGO"): "eval_corpus_matched_wavlm_linear_logo",
}


def per_fold(report):
    return pd.read_csv(REPORTS / report / "per_fold.csv")


def fold_number(value):
    text = str(value)
    return int(text.rsplit("fold_", 1)[-1]) if "fold_" in text else int(text)


def make_per_fold_figure():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for axis, protocol in zip(axes, ("Speaker CV", "LOGO")):
        for model in ("eGeMAPS + SVM", "LFCC + GMM", "WavLM + linear"):
            frame = per_fold(REPORT_DIRS[(model, protocol)]).copy()
            frame["fold_num"] = frame["fold"].map(fold_number)
            grouped = frame.groupby("fold_num")["eer"].mean() * 100
            axis.plot(grouped.index, grouped.values, marker="o", label=model)
        axis.set_title(protocol)
        axis.set_xlabel("Speaker fold")
        axis.set_ylabel("Segment EER (%)")
        axis.set_xticks([0, 1, 2, 3, 4])
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    path = REPORTS / "article_per_fold_eer.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def make_score_histogram():
    frame = pd.read_csv(REPORTS / "eval_corpus_matched_wavlm_linear_speaker_cv" / "scores.csv")
    human = frame[frame["label"] == 0]["score"]
    xtts = frame[(frame["label"] == 1) & (frame["generator"] == "xtts_v2")]["score"]
    piper = frame[(frame["label"] == 1) & (frame["generator"] == "piper")]["score"]
    fig, axis = plt.subplots(figsize=(8, 4))
    bins = np.linspace(min(frame["score"]), max(frame["score"]), 60)
    axis.hist(human, bins=bins, alpha=0.65, label="human", density=True)
    axis.hist(xtts, bins=bins, alpha=0.65, label="XTTS clones", density=True)
    axis.hist(piper, bins=bins, alpha=0.65, label="Piper", density=True)
    axis.set_yscale("log")
    axis.set_xlabel("Detector decision score")
    axis.set_ylabel("Density (log)")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    fig.tight_layout()
    path = REPORTS / "article_score_histogram.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def calibration_data():
    metadata = json.loads((ROOT / "models/spoof_bundle.onnx.json").read_text())
    calibration = metadata["calibration"]
    frames = []
    for protocol in ("speaker_cv", "logo"):
        frame = pd.read_csv(REPORTS / f"eval_corpus_matched_wavlm_linear_{protocol}" / "scores.csv")
        frames.append(frame[["score", "label"]])
    frame = pd.concat(frames, ignore_index=True)
    frame["probability"] = expit(calibration["a"] * frame["score"].to_numpy() + calibration["b"])
    frame["bin"] = np.clip((frame["probability"] * 10).astype(int), 0, 9)
    bins = []
    ece = 0.0
    for index in range(10):
        subset = frame[frame["bin"] == index]
        if subset.empty:
            bins.append((f"{index / 10:.1f}-{(index + 1) / 10:.1f}", 0, 0.0, 0.0, 0.0))
            continue
        confidence = float(subset["probability"].mean())
        observed = float(subset["label"].mean())
        share = len(subset) / len(frame)
        ece += share * abs(observed - confidence)
        bins.append((f"{index / 10:.1f}-{(index + 1) / 10:.1f}", len(subset), confidence, observed, abs(observed - confidence)))
    return frame, bins, float(ece)


def make_reliability_figure(frame):
    fig, axis = plt.subplots(figsize=(5.6, 4.2))
    frame = frame.copy()
    centers, observed = [], []
    for index in range(10):
        subset = frame[frame["bin"] == index]
        centers.append(float(subset["probability"].mean()) if not subset.empty else index / 10 + 0.05)
        observed.append(float(subset["label"].mean()) if not subset.empty else 0.0)
    axis.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    axis.plot(centers, observed, marker="o", linewidth=1.5)
    axis.set_xlabel("Calibrated spoof probability")
    axis.set_ylabel("Observed spoof fraction")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.grid(alpha=0.25)
    fig.tight_layout()
    path = REPORTS / "article_reliability.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def error_analysis():
    from src.eval.metrics import eer as _eer

    rows = []
    for protocol in ("speaker_cv", "logo"):
        frame = pd.read_csv(REPORTS / f"eval_corpus_matched_wavlm_linear_{protocol}" / "scores.csv")
        threshold = _eer(frame["score"].to_numpy(), frame["label"].to_numpy()).threshold
        human = frame[frame["label"] == 0]
        human_fa = int((human["score"] >= threshold).sum())
        for generator in ("xtts_v2", "piper"):
            spoof = frame[(frame["label"] == 1) & (frame["generator"] == generator)]
            if spoof.empty:
                continue
            false_rejects = int((spoof["score"] < threshold).sum())
            rows.append(
                (
                    "Speaker CV" if protocol == "speaker_cv" else "LOGO",
                    generator,
                    f"{human_fa} / {len(human)}",
                    f"{false_rejects} / {len(spoof)}",
                    f"{100.0 * false_rejects / len(spoof):.2f}",
                )
            )
    return rows


PER_FOLD_FIGURE = make_per_fold_figure()
SCORE_HIST = make_score_histogram()
CALIB_FRAME, CALIB_BINS, ECE = calibration_data()
RELIABILITY_FIGURE = make_reliability_figure(CALIB_FRAME)
ERRORS = error_analysis()


def make_logo_histogram():
    frame = pd.read_csv(REPORTS / "eval_corpus_matched_wavlm_linear_logo" / "scores.csv")
    fig, axis = plt.subplots(figsize=(8, 4))
    bins = np.linspace(min(frame["score"]), max(frame["score"]), 60)
    axis.hist(frame[frame["label"] == 0]["score"], bins=bins, alpha=0.65, label="human", density=True)
    axis.hist(
        frame[(frame["label"] == 1) & (frame["generator"] == "xtts_v2")]["score"],
        bins=bins,
        alpha=0.65,
        label="XTTS clones",
        density=True,
    )
    axis.hist(
        frame[(frame["label"] == 1) & (frame["generator"] == "piper")]["score"],
        bins=bins,
        alpha=0.65,
        label="Piper",
        density=True,
    )
    axis.set_yscale("log")
    axis.set_xlabel("Detector decision score")
    axis.set_ylabel("Density (log)")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    fig.tight_layout()
    path = REPORTS / "article_score_histogram_logo.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def make_generator_bar():
    frame = pd.read_csv(REPORTS / "summary.csv")
    frame = frame[
        (frame["slice"] == "corpus_matched")
        & (frame["level"] == "segment")
        & (frame["scope"].isin(["generator:xtts_v2", "generator:piper"]))
    ]
    frame["model_label"] = frame["feature"].str.upper() + " + " + frame["model"].str.upper()
    fig, axis = plt.subplots(figsize=(8, 4))
    labels = ["XTTS", "Piper"]
    width = 0.12
    models = sorted(frame["model_label"].unique())
    for index, model in enumerate(models):
        values = []
        for generator in ("generator:xtts_v2", "generator:piper"):
            subset = frame[(frame["model_label"] == model) & (frame["scope"] == generator)]
            values.append(float(subset["eer"].mean() * 100) if not subset.empty else 0.0)
        positions = np.arange(len(labels)) + index * width
        axis.bar(positions, values, width=width, label=model)
    axis.set_xticks(np.arange(len(labels)) + width * (len(models) - 1) / 2)
    axis.set_xticklabels(labels)
    axis.set_ylabel("Pooled EER (%)")
    axis.legend(fontsize=7)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = REPORTS / "article_generator_eer.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def make_batch_bar():
    frame = pd.read_csv(REPORTS / "batch_breakdown.csv")
    frame = frame[(frame["feature"] == "wavlm") & (frame["generator"] == "all")]
    fig, axis = plt.subplots(figsize=(7.5, 3.8))
    batches = ["AUDIO1", "AUDIO2"]
    width = 0.34
    for index, protocol in enumerate(("speaker_cv", "logo")):
        values = []
        for batch in batches:
            subset = frame[(frame["batch"] == batch) & (frame["protocol"] == protocol)]
            values.append(float(subset["eer"].iloc[0] * 100) if not subset.empty else 0.0)
        axis.bar(np.arange(len(batches)) + index * width, values, width=width, label=protocol)
    axis.set_xticks(np.arange(len(batches)) + width / 2)
    axis.set_xticklabels(batches)
    axis.set_ylabel("EER (%)")
    axis.legend(fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = REPORTS / "article_batch_eer.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def make_calibration_histogram():
    fig, axis = plt.subplots(figsize=(7.5, 3.8))
    axis.hist(CALIB_FRAME[CALIB_FRAME["label"] == 0]["probability"], bins=40, alpha=0.65, label="human", density=True)
    axis.hist(CALIB_FRAME[CALIB_FRAME["label"] == 1]["probability"], bins=40, alpha=0.65, label="spoof", density=True)
    axis.set_yscale("log")
    axis.set_xlabel("Calibrated spoof probability")
    axis.set_ylabel("Density (log)")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    fig.tight_layout()
    path = REPORTS / "article_calibration_histogram.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def confusion_rows():
    from sklearn.metrics import brier_score_loss, log_loss
    from src.eval.metrics import eer as _eer

    rows = []
    summary = []
    for protocol in ("speaker_cv", "logo"):
        frame = pd.read_csv(REPORTS / f"eval_corpus_matched_wavlm_linear_{protocol}" / "scores.csv")
        threshold = _eer(frame["score"].to_numpy(), frame["label"].to_numpy()).threshold
        human = frame[frame["label"] == 0]
        spoof = frame[frame["label"] == 1]
        fa = int((human["score"] >= threshold).sum())
        tn = len(human) - fa
        fr = int((spoof["score"] < threshold).sum())
        tp = len(spoof) - fr
        rows.append(
            (
                "Speaker CV" if protocol == "speaker_cv" else "LOGO",
                f"{threshold:.3f}",
                fa,
                tn,
                fr,
                tp,
                f"{(tn + tp) / len(frame):.4f}",
                f"{tp / (tp + fa):.4f}",
                f"{tp / (tp + fr):.4f}",
            )
        )
        summary.append((protocol, len(frame), int(frame["label"].sum()), threshold))
    return rows, summary


def calibration_summary():
    from sklearn.metrics import brier_score_loss, log_loss

    probability = CALIB_FRAME["probability"].to_numpy()
    labels = CALIB_FRAME["label"].to_numpy()
    return [
        ("Scored segments", f"{len(CALIB_FRAME):,}"),
        ("Base spoof rate", f"{labels.mean():.4f}"),
        ("Mean calibrated probability", f"{probability.mean():.4f}"),
        ("Brier score", f"{brier_score_loss(labels, probability):.5f}"),
        ("Log loss", f"{log_loss(labels, probability):.5f}"),
        ("Expected calibration error", f"{ECE:.5f}"),
        ("Mean probability, human", f"{probability[labels == 0].mean():.4f}"),
        ("Mean probability, spoof", f"{probability[labels == 1].mean():.4f}"),
    ]


def per_fold_balance_rows():
    audit = json.loads((REPORTS / "audit_corpus_matched.json").read_text())
    rows = []
    for fold, counts in sorted(audit["folds"].items()):
        rows.append((fold, counts["human"], counts["xtts_v2"], counts["piper"], sum(counts.values())))
    return rows


def per_generator_auc_rows():
    frame = pd.read_csv(REPORTS / "summary.csv")
    rows = []
    for feature, model in (("egemaps", "svm"), ("lfcc", "gmm"), ("wavlm", "linear")):
        for scope, label in (("generator:xtts_v2", "XTTS"), ("generator:piper", "Piper")):
            subset = frame[
                (frame["slice"] == "corpus_matched")
                & (frame["feature"] == feature)
                & (frame["model"] == model)
                & (frame["protocol"] == "logo")
                & (frame["scope"] == scope)
                & (frame["level"] == "segment")
            ]
            if not subset.empty:
                rows.append(
                    (
                        f"{feature.upper()} + {model.upper()}",
                        label,
                        f"{float(subset['eer'].iloc[0]) * 100:.2f}",
                        f"{float(subset['auc'].iloc[0]):.4f}",
                        f"{float(subset['min_dcf'].iloc[0]):.3f}",
                    )
                )
    return rows


def per_batch_generator_rows():
    frame = pd.read_csv(REPORTS / "batch_breakdown.csv")
    frame = frame[(frame["feature"] == "wavlm") & (frame["generator"] == "all")]
    rows = []
    for protocol, label in (("speaker_cv", "Speaker CV"), ("logo", "LOGO")):
        for batch in ("AUDIO1", "AUDIO2"):
            subset = frame[(frame["protocol"] == protocol) & (frame["batch"] == batch)]
            if not subset.empty:
                rows.append(
                    (
                        label,
                        batch,
                        f"{float(subset['eer'].iloc[0]) * 100:.2f}",
                        f"{float(subset['auc'].iloc[0]):.4f}",
                    )
                )
    return rows


def speaker_rows():
    human = pd.read_csv(ROOT / "data/manifests/human.csv")
    segments = pd.read_csv(ROOT / "data/manifests/segments_human.csv")
    human = human[human["fold"] >= 0]
    grouped = human.groupby("speaker_id").agg(
        recordings=("recording_id", "nunique"),
        hours=("duration_s", lambda values: values.sum() / 3600.0),
        fold=("fold", "first"),
    )
    counts = segments.groupby("speaker_id").size()
    rows = []
    for speaker, item in grouped.sort_values(["fold", "speaker_id"]).iterrows():
        rows.append(
            (
                speaker,
                int(item["recordings"]),
                f"{float(item['hours']):.2f}",
                int(counts.get(speaker, 0)),
                int(item["fold"]),
            )
        )
    return rows


def inventory_rows():
    human = pd.read_csv(ROOT / "data/manifests/human.csv")
    qa = pd.read_csv(REPORTS / "audio_qa.csv", dtype={"flags": str})
    flags = dict(zip(qa["rel_path"], qa["flags"].fillna("")))
    rows = []
    for item in human.sort_values(["fold", "speaker_id", "take"]).itertuples(index=False):
        batch = str(item.rel_path).split("/")[0]
        flag = flags.get(item.rel_path, "")
        take = "-" if pd.isna(item.take) else str(int(item.take))
        rows.append(
            (
                item.speaker_id,
                batch,
                take,
                f"{float(item.duration_s):.1f}",
                int(item.fold),
                flag if flag else "none",
            )
        )
    return rows


LOGO_HIST = make_logo_histogram()
GENERATOR_BAR = make_generator_bar()
BATCH_BAR = make_batch_bar()
CALIB_HIST = make_calibration_histogram()
CONFUSION_ROWS, _ = confusion_rows()
CALIB_SUMMARY = calibration_summary()
FOLD_BALANCE = per_fold_balance_rows()
GENERATOR_AUC = per_generator_auc_rows()
BATCH_GENERATOR = per_batch_generator_rows()
SPEAKER_ROWS = speaker_rows()
INVENTORY_ROWS = inventory_rows()
SPEAKER_CODES = {speaker: f"S{index + 1:02d}" for index, speaker in enumerate(sorted({row[0] for row in INVENTORY_ROWS}))}


def human_false_accept_rows():
    from src.eval.metrics import eer as _eer

    frame = pd.read_csv(REPORTS / "eval_corpus_matched_wavlm_linear_speaker_cv" / "scores.csv")
    threshold = _eer(frame["score"].to_numpy(), frame["label"].to_numpy()).threshold
    human = frame[frame["label"] == 0]
    grouped = human.groupby(["speaker_id", "fold"]).agg(
        segments=("score", "size"),
        false_accepts=("score", lambda values: int((values >= threshold).sum())),
    )
    rows = []
    for (speaker, fold), item in grouped.sort_values(["fold", "speaker_id"]).iterrows():
        segments = int(item["segments"])
        false_accepts = int(item["false_accepts"])
        rows.append(
            (
                SPEAKER_CODES.get(speaker, speaker),
                int(fold),
                segments,
                false_accepts,
                f"{100.0 * false_accepts / segments:.2f}",
            )
        )
    return rows


HUMAN_FA_ROWS = human_false_accept_rows()



REFERENCE = []
for base in (ROOT / "src", ROOT / "scripts"):
    for path in sorted(base.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        module = str(path.relative_to(ROOT))
        module_doc = (ast.get_docstring(tree) or "").splitlines()
        functions = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                signature = f"{node.name}({ast.unparse(node.args)})"
                node_doc = (ast.get_docstring(node) or "").splitlines()
                functions.append(("fn", signature, node_doc[0] if node_doc else ""))
            elif isinstance(node, ast.ClassDef):
                class_doc = (ast.get_docstring(node) or "").splitlines()
                functions.append(("class", node.name, class_doc[0] if class_doc else ""))
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        signature = f"{node.name}.{sub.name}({ast.unparse(sub.args)})"
                        node_doc = (ast.get_docstring(sub) or "").splitlines()
                        functions.append(("method", signature, node_doc[0] if node_doc else ""))
        if not functions:
            REFERENCE.append((module, "module", module_doc[0] if module_doc else ""))
        else:
            for kind, signature, text in functions:
                REFERENCE.append((module, f"{kind}: {signature}"[:110], text[:110]))

CONFIG_ROWS = []


def flatten(prefix, value):
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(f"{prefix}.{key}" if prefix else str(key), item)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            flatten(f"{prefix}[{index}]", item)
    else:
        CONFIG_ROWS.append((prefix, str(value)[:120]))


for name in ("paths.yaml", "dataset.yaml", "eval.yaml", "rubric.yaml", "content.yaml"):
    path = ROOT / "configs" / name
    if path.exists():
        flatten(name, yaml.safe_load(path.read_text(encoding="utf-8")) or {})

TREE = """.
  Dockerfile
  Makefile
  compose.yaml
  pyproject.toml
  .env.example
  .dockerignore
  .gitignore
  configs/
    paths.yaml
    dataset.yaml
    speakers.yaml
    eval.yaml
    rubric.yaml
    content.yaml
  docker/
    install-system.sh
    entrypoint.sh
  requirements/
    base.txt
    audio.txt
    ml.txt
    export.txt
    app.txt
    dev.txt
    tts.txt
  src/
    asr.py
    audio.py
    config.py
    export_onnx.py
    inference.py
    speakers.py
    analysis/
      acoustic.py
      content.py
      fluency.py
      pipeline.py
      rubric.py
      speech.py
    dashboard/
      app.py
      fluency.py
      models.py
      spoof.py
    eval/
      metrics.py
      protocol.py
      report.py
      run.py
    features/
      egemaps.py
      lfcc.py
      wavlm.py
    models/
      gmm.py
      linear.py
      svm.py
    preprocess/
      channel.py
      normalize.py
      pipeline.py
      segment.py
      vad.py
    report/
      builder.py
      charts.py
      html.py
      pdf.py
  scripts/
    inventory_dataset.py
    qa_audio.py
    build_human_manifest.py
    transcribe.py
    summarize_transcripts.py
    build_noise_bank.py
    make_piper_spoof.py
    make_xtts_spoof.py
    build_slice.py
    audit_slice.py
    extract_features.py
    extract_wavlm.py
    train_final.py
    export_onnx.py
    train_fluency.py
    build_fluency_dataset.py
    summarize_evaluations.py
    summarize_batches.py
    predict.py
    run_corpus_eval.sh
    run_clean_ablation.sh
  tests/
    test_acoustic.py
    test_asr.py
    test_audit.py
    test_batches.py
    test_channel.py
    test_content.py
    test_dashboard.py
    test_eval.py
    test_features.py
    test_fluency.py
    test_inference.py
    test_inventory.py
    test_manifest.py
    test_model_registry.py
    test_models.py
    test_pipeline.py
    test_preprocess.py
    test_report.py
    test_run_linear.py
    test_slice.py
    test_speakers.py
    test_summary.py
    test_wavlm.py
  notebooks/
    01_dataset_inventory.ipynb
  models/                     small joblib bundles; ONNX ignored
  reports/                    summary, audits, evaluation reports
  data/                       generated manifests, audio, features (ignored)
  DATASET/                    AUDIO1/ and AUDIO2/ raw recordings (local)"""

heading("Methods", 1)
heading("Overview and design constraints", 2)
body(
    "The system addressed two tasks on the same oral-response recording. The first "
    "was a binary authenticity decision: bonafide human speech versus synthetic or "
    "cloned speech. The second was formative speaking feedback: acoustic and "
    "linguistic measurements, content comparison against an instructor model "
    "answer, a weighted 0-100 score, and written recommendations. Both tasks were "
    "required to run locally and offline. The deployed detector had to execute on "
    "CPU, without a GPU or a cloud service, while training and synthetic-data "
    "generation could use the available AMD ROCm GPU. Study details that are not "
    "present in the repository are marked [[PLACEHOLDER]]."
)
body(
    "The design separated data preparation, detector training, speaking analysis, "
    "report generation, and the browser interface. The detector operates on "
    "4-second segments and aggregates segment scores per recording. Speaking "
    "analysis operates on the whole response using word-level transcripts. Content "
    "assessment compares the transcript with an instructor answer. The dashboard "
    "exposes all components through one application and exports machine-readable "
    "and human-readable reports. All student audio remains local; raw recordings "
    "and transcripts are excluded from version control."
)

heading("Definitions and notation", 2)
body(
    "The table below defines the main terms used throughout the manuscript. The definitions "
    "are operational: they describe how each quantity is computed in this system, "
    "not a broader survey of the literature."
)
add_table(
    ["Term", "Operational definition"],
    [
        ("Bonafide / spoof", "Human speech (label 0) versus synthetic or cloned speech (label 1)."),
        ("Segment", "A 4 s window with a 2 s hop and at least 60% detected speech."),
        ("Recording score", "Mean detector score over the segments of one recording."),
        ("FAR / FRR", "False-accept rate among human trials / false-reject rate among spoof trials."),
        ("EER", "Threshold at which FAR equals FRR, obtained by interpolation between operating points."),
        ("AUC", "Rank-based area under the ROC curve; ties count as half."),
        ("min-DCF", "Minimum normalised detection cost with p_target=0.05, c_miss=1, c_fa=10."),
        ("Speaker-disjoint CV", "Five folds in which no speaker (and no clone of that speaker) crosses the train/test boundary."),
        ("LOGO", "Leave-one-generator-out: one TTS family is held out and the other generator plus human speech are used for training."),
        ("F0", "Fundamental frequency estimated with Praat between 75 and 500 Hz."),
        ("Jitter / shimmer", "Cycle-to-cycle frequency / amplitude perturbation of a sustained vowel."),
        ("HNR", "Harmonics-to-noise ratio of a sustained vowel."),
        ("MFCC", "Mel-frequency cepstral coefficients; 40 coefficients in the speaking analysis."),
        ("eGeMAPS", "Extended Geneva Minimalistic Acoustic Parameter Set, 88 functionals."),
        ("LFCC", "Linear-frequency cepstral coefficients; 20 cepstra excluding c0 plus deltas."),
        ("WavLM embedding", "Mean and standard deviation of the last hidden layer of frozen WavLM-base-plus; 1,536 dimensions."),
        ("Cosine similarity", "Normalised dot product between two embedding vectors."),
        ("Coverage", "Mean, over model-answer units, of the maximum cosine similarity to a response unit."),
        ("Relevance", "Mean, over response units, of the maximum cosine similarity to a model-answer unit."),
        ("Channel matching", "AAC round-trip and cross-fold room tone added to synthetic speech."),
        ("Cluster bootstrap", "Resampling of speakers (groups), not segments, to obtain confidence intervals."),
        ("Platt calibration", "Logistic mapping from detector score to probability, fitted on out-of-fold scores."),
    ],
    "Definitions and notation.",
)

heading("Corpus and data collection", 2)
body(
    "The analysis used 107 English oral-response recordings from 66 speakers, "
    "totalling 7.39 h. The recordings were organised in two batches. AUDIO1 "
    "contained 64 recordings from 45 assigned speakers; AUDIO2 contained 43 "
    "recordings from 21 new speakers and one speaker who also appeared in AUDIO1. "
    "The overlapping speaker was treated as one student, and all recordings from "
    "that student were assigned to one speaker group and one fold. Multi-take "
    "recordings were grouped by speaker. AUDIO1 used take suffixes such as _2 and "
    ".MOV filenames; AUDIO2 used parenthesised take suffixes such as (1) and (2). "
    "Both forms were parsed as takes rather than as separate speakers."
)
body(
    "Recordings were WAV PCM s16le. Of the 107 files, 105 were sampled at 48 kHz "
    "and two at 44.1 kHz. All files were stereo, and one channel was predominantly "
    "silent in 100 files; the active channel differed between files. Two "
    "camera-named files in AUDIO1 could not be attributed to a speaker and were "
    "excluded from cross-validation. The remaining assigned speakers were 66, "
    "distributed across five speaker-disjoint folds of 14, 13, 13, 13, and 13 "
    "speakers. The exact recruitment procedure, ethical approval, consent form, "
    "participant demographics, language background, recording devices, and "
    "recording environment are [[PLACEHOLDER]]. The speaking task and prompts are "
    "[[PLACEHOLDER]]. Voice-cloning consent and the associated approval are "
    "[[PLACEHOLDER]]."
)

heading("Fold composition and recording statistics", 2)
body(
    "The fold assignment is speaker-disjoint, but the folds are not equal in "
    "duration or recording count. Fold 0 contains 14 speakers and 24 recordings; "
    "the remaining folds contain 13 speakers each and between 15 and 25 "
    "recordings. The table below gives the composition of each fold after "
    "preprocessing. The two unassigned recordings are listed separately as fold -1 "
    "and never enter training or evaluation. The number of segments is larger than "
    "the number of unique audio hours because segments are 4 s windows with a 2 s "
    "hop, so adjacent windows overlap by half."
)
add_table(
    ["Fold", "Speakers", "Recordings", "Recording hours", "Segments", "Segment hours"],
    [
        ("0", "14", "24", "1.63", "2,370", "2.63"),
        ("1", "13", "15", "1.09", "1,529", "1.70"),
        ("2", "13", "25", "1.64", "2,145", "2.38"),
        ("3", "13", "20", "1.41", "2,020", "2.24"),
        ("4", "13", "21", "1.51", "1,941", "2.16"),
        ("-1 (excluded)", "2", "2", "0.13", "197", "0.22"),
        ("Total", "66 (+2)", "107", "7.39", "10,202", "11.34"),
    ],
    "Speaker-disjoint fold composition after preprocessing.",
    font_size=8.5,
)
body(
    "Recording duration was heterogeneous. Across the 107 files the mean duration "
    "was 248.8 s, the standard deviation 89.9 s, the minimum 40.4 s, the median "
    "223.5 s, and the maximum 510.9 s. The interquartile range was 188.0-322.1 s. "
    "This spread matters for recording-level metrics because each recording "
    "contributes one mean score regardless of how many segments it contains. A "
    "long recording is therefore represented by many correlated segment scores in "
    "the segment-level metric but by a single value in the recording-level metric. "
    "The segment-level confidence intervals use a cluster bootstrap over speakers "
    "to avoid treating those correlated segments as independent observations."
)
body(
    "The table below summarises the segment-level distributions that the detector "
    "sees. Every retained window is exactly 4.0 s. The speech-ratio median is 0.82, "
    "and the 5th percentile is 0.63, which is just above the 0.60 retention rule. "
    "The RMS level has a median of -25.2 dBFS and a 5th-95th percentile range of "
    "-31.9 to -22.5 dBFS. These values describe the normalised corpus; raw "
    "recording levels were removed by RMS normalisation before segmentation."
)
add_table(
    ["Statistic", "Duration (s)", "Speech ratio", "RMS (dBFS)"],
    [
        ("Mean", "4.00", "0.820", "-25.79"),
        ("Standard deviation", "0.00", "0.114", "2.88"),
        ("Minimum", "4.00", "0.600", "-45.63"),
        ("5th percentile", "4.00", "0.632", "-31.92"),
        ("Median", "4.00", "0.820", "-25.21"),
        ("95th percentile", "4.00", "1.000", "-22.46"),
        ("Maximum", "4.00", "1.000", "-17.43"),
    ],
    "Segment-level descriptive statistics for the 10,202 human windows.",
    font_size=8.5,
)

heading("Software environment and project structure", 2)
body(
    "The project used Python 3.12 inside Docker. Two images shared one Dockerfile: "
    "a CPU image based on python:3.12-slim-bookworm and a ROCm image based on "
    "rocm/pytorch. The CPU image installs CPU-only PyTorch; the ROCm image reuses "
    "the bundled ROCm PyTorch. System packages included ffmpeg, libsndfile, sox, "
    "espeak-ng, and build tools. Python dependencies were split into base, audio, "
    "ML, export, app, dev, and optional TTS requirement files. The table below lists the "
    "main libraries and versions used for the reported results."
)
add_table(
    ["Library / component", "Version / role"],
    [
        ("Python", "3.12"),
        ("Docker", "29.x, CPU and ROCm images"),
        ("ROCm / PyTorch", "ROCm 10.1, torch 2.14.0+rocm10.1.0"),
        ("NumPy / SciPy", "2.5.5 / 1.18.1"),
        ("pandas / pyarrow", "2.3.3 / parquet support"),
        ("scikit-learn", "1.9.1"),
        ("soundfile / soxr", "0.14.0 / 1.2.0"),
        ("librosa", "1.0.1"),
        ("openSMILE", "2.6.0"),
        ("Praat via parselmouth", "0.4.7"),
        ("faster-whisper", "1.2.1"),
        ("transformers", "4.51.3"),
        ("torch / torchaudio", "2.14.0+rocm10.1.0 / 2.11.0.3+rocm10.1.0"),
        ("ONNX / ONNX Runtime", "1.23.2 / 1.32.0"),
        ("Gradio", "5.50.0"),
        ("fpdf2 / Jinja2", "2.9.0 / 3.1.6"),
        ("matplotlib", "3.11.2"),
        ("PyYAML", "6.0.3"),
        ("ffmpeg", "system package"),
        ("Coqui TTS / XTTS-v2", "coqui-tts 0.26.2"),
    ],
    "Main libraries and components.",
)
body(
    "The repository separates reusable source code from command-line entry points, "
    "configuration, generated data, trained artefacts, and reports. The directory "
    "listing below shows the structure; generated data and raw recordings are "
    "excluded from version control."
)
listing(TREE)
body(
    "The table below summarises the data artefacts and whether they are committed to the "
    "repository. Large audio, features, and ONNX files are generated locally. The "
    "small joblib bundles are included so the dashboard can run immediately; the "
    "ONNX graph is exported separately because it is 361 MB."
)
add_table(
    ["Path", "Content", "Committed"],
    [
        ("DATASET/AUDIO1, AUDIO2", "Raw student recordings", "No (personal data)"),
        ("data/manifests", "Recording, segment, transcript and slice manifests", "No"),
        ("data/processed/16k", "16 kHz normalised audio", "No"),
        ("data/processed/transcripts", "JSON transcripts with word timestamps", "No"),
        ("data/synthetic", "XTTS/Piper clean and matched audio", "No"),
        ("data/features", "eGeMAPS, LFCC, WavLM feature caches", "No"),
        ("data/channel", "Room-tone noise bank", "No"),
        ("data/external", "Speechocean762 download", "No"),
        ("models/*.joblib", "Small detector and fluency bundles", "Yes"),
        ("models/*.onnx + .json", "361 MB ONNX export and metadata", "No"),
        ("reports/summary.csv, audits", "Headline metrics and manifest audits", "Yes"),
        ("reports/eval_*/scores.csv", "Per-segment scores for every report", "No (large)"),
        ("notebooks, tests, configs", "Analysis notebook, tests, YAML configs", "Yes"),
    ],
    "Data and artefact inventory.",
)

heading("Inventory, quality assurance, and manifests", 2)
body(
    "The inventory stage scanned the dataset recursively, probed every audio file "
    "with ffprobe, computed SHA-256 hashes, parsed speaker names and take numbers, "
    "encoded the active channel, and wrote a raw manifest and a corpus report. "
    "Speaker identifiers were generated with a Unicode-aware slugifier, then "
    "normalised through configs/speakers.yaml, which contains aliases for spelling "
    "variants and a list of unassigned camera files. The quality-assurance stage "
    "checked channel levels, silent channels, sample rate, clipping, and silence "
    "ratio. The manifest builder assigned unique recording identifiers, applied "
    "consent defaults, marked unassigned recordings as excluded, and assigned "
    "speaker-disjoint folds with seed 1337."
)
body(
    "Manifests use explicit schemas rather than implicit tuples. The table below lists the "
    "main columns. Segment manifests are offsets into normalised recordings rather "
    "than thousands of small audio files; synthetic rows follow the same schema "
    "with generator and channel fields."
)
add_table(
    ["Manifest", "Main columns"],
    [
        ("human.csv", "recording_id, path, rel_path, speaker_id, speaker_raw, take, duration_s, sample_rate, channels, consent, unassigned, split, fold"),
        ("segments_human.csv", "segment_id, recording_id, path, speaker_id, generator, label, split, fold, start_s, end_s, duration_s, speech_ratio, rms_dbfs, consent"),
        ("segments_xtts_*.csv", "Synthetic clone rows; adds generator=xtts_v2 and channel=clean|matched"),
        ("segments_piper*.csv", "Piper rows; generator=piper and channel=clean|matched"),
        ("transcripts.csv", "recording_id, speaker_id, split, fold, duration_s, language, n_words, text"),
        ("scores.csv", "segment_id, recording_id, speaker_id, group_id, generator, label, score"),
    ],
    "Manifest schemas.",
)

heading("Preprocessing, voice activity detection, and segmentation", 2)
body(
    "For each recording, the active channel was selected by RMS because the corpus "
    "was stereo with one predominantly silent side. The selected channel was "
    "resampled to 16 kHz with soxr, high-pass filtered with a fourth-order "
    "Butterworth filter at 60 Hz, and RMS-normalised to -23 dBFS with a peak "
    "ceiling of 0.99. RMS normalisation used speech-active frames: the tenth "
    "percentile of frame energy plus 10 dB was used as a floor, and the mean level "
    "of frames above that floor defined the gain. This removed level differences "
    "between recordings without using the synthetic condition."
)
body(
    "Speech activity was detected with an adaptive energy VAD. The signal was "
    "split into 20 ms frames with a 10 ms hop. The threshold was the maximum of a "
    "-45 dB floor and the smaller of (10th percentile + 10 dB) and (median - 5 dB). "
    "Active frames were merged across gaps of up to 0.25 s, and regions shorter "
    "than 0.20 s were discarded. Segments were 4 s windows with a 2 s hop; a "
    "window was retained when at least 60% of its duration overlapped a speech "
    "region. The speech ratio and RMS level were stored for every window. The "
    "pipeline produced 10,202 segments; 197 came from the two unassigned "
    "recordings, leaving 10,005 human segments for cross-validation."
)
body(
    "The preprocessing and segmentation functions are implemented in "
    "src/preprocess/normalize.py, vad.py, segment.py, and pipeline.py. The pipeline "
    "is idempotent: existing normalised files and the segment index can be reused, "
    "and a force option rebuilds them. The raw dataset is never modified. The table "
    "below collects the numerical settings so the preprocessing chain can be "
    "reproduced without reading the source."
)
add_table(
    ["Stage", "Parameter", "Value"],
    [
        ("Resampling", "Target rate / resampler", "16,000 Hz / soxr"),
        ("Filtering", "High-pass cutoff / order", "60 Hz / fourth-order Butterworth"),
        ("Level", "Target active RMS / peak ceiling", "-23 dBFS / 0.99"),
        ("Level", "Energy floor for active frames", "10th percentile + 10 dB"),
        ("VAD", "Frame length / hop", "20 ms / 10 ms"),
        ("VAD", "Absolute floor", "-45 dB"),
        ("VAD", "Adaptive threshold", "min(10th percentile + 10 dB, median - 5 dB)"),
        ("VAD", "Gap merge / minimum region", "0.25 s / 0.20 s"),
        ("Segmentation", "Window / hop", "4.0 s / 2.0 s"),
        ("Segmentation", "Minimum speech ratio", "0.60"),
    ],
    "Preprocessing, voice activity detection, and segmentation parameters.",
    font_size=8.5,
)

heading("Transcription", 2)
body(
    "Transcription used faster-whisper small.en with word-level timestamps. The "
    "decoder used beam size 5, VAD filtering, word timestamps, and "
    "condition_on_previous_text=False. Audio was passed to the model as a "
    "waveform rather than as a file path, avoiding the PyAV metadata issue "
    "observed in this container. The transcription wrapper is in src/asr.py; the "
    "batch command is scripts/transcribe.py, which writes one JSON per recording "
    "and a CSV index. Each JSON contains segments, words with start/end times and "
    "probabilities, the language, and the number of words."
)
body(
    "The corpus produced 105 English transcripts, none empty. One recording was "
    "flagged as low-confidence (34.6% low-confidence words) because speech was "
    "sparse; it was retained. The transcript summary was frozen as "
    "reports/transcripts_summary.json and .csv. Word timestamps feed the speaking "
    "analysis; the punctuated segment text feeds content assessment. ASR errors "
    "therefore propagate to both modules, and this is treated as a limitation "
    "rather than corrected by a second recogniser."
)

heading("Synthetic negatives", 2)
body(
    "Synthetic negatives were generated to match the human condition on speaker, "
    "content, language, and channel. For each of the 66 speakers, one recording "
    "was selected (the longest transcript) and its transcript was truncated to "
    "2,000 characters. A 15 s reference was cut from the first speech of the "
    "normalised recording. XTTS-v2 synthesised the text with the reference "
    "speaker. The text was split into 200-character chunks at word boundaries to "
    "respect the model's token limit; the speaker conditioning latents were "
    "computed once per speaker, and each chunk was generated with those latents. "
    "Chunks were concatenated with 0.08 s of silence. This produced 66 clean "
    "recordings in the student's own voice reading their own content."
)
body(
    "A second, independent family used Piper. Five low-quality voices were used: "
    "en_US-amy-low, en_US-danny-low, en_US-kathleen-low, en_US-lessac-low, and "
    "en_GB-alan-low. One voice was assigned to each speaker fold, and 12 "
    "transcripts were synthesised per voice. The voices are generic rather than "
    "student-specific, so they test a different failure mode from clones. The "
    "matched slice capped Piper at 10 segments per recording, yielding 600 "
    "segments, to prevent the generic family from dominating the negatives."
)
body(
    "Each synthetic recording was segmented with the same VAD and 4 s/2 s rules as "
    "the human audio. The XTTS manifest contained 3,591 clean and 3,573 matched "
    "segments; Piper contributed 600 segments per slice. Clones inherited the "
    "source speaker's group_id and fold. This prevents a clone from appearing on "
    "the opposite side of a speaker-disjoint split from the student it imitates. "
    "The cloning consent and ethical approval are [[PLACEHOLDER]]."
)

heading("Channel matching", 2)
body(
    "The human corpus was recorded on consumer devices and compressed, whereas "
    "synthetic audio is clean PCM. A detector could therefore separate the classes "
    "using codec and room tone rather than synthesis artefacts. Channel matching "
    "reduced this shortcut. Clean synthetic audio was encoded to AAC at 64, 96, or "
    "128 kbps with a 48 kHz work rate, decoded back, mixed with room tone, and "
    "re-normalised. Room tone was sampled from quiet gaps of human recordings in "
    "other folds, so a test speaker's own room tone was not used for their clone. "
    "The SNR was sampled between 20 and 34 dB relative to the synthetic speech-"
    "active level."
)
body(
    "The room-tone bank was built by scripts/build_noise_bank.py from low-energy "
    "4 s chunks between speech regions. Each chunk was tagged with speaker and "
    "fold. The matched condition for a synthetic recording used only chunks from "
    "other folds. The bank used in the reported experiment contained 5.9 MB of "
    "audio and covered all five folds. The clean condition was retained to "
    "quantify the channel effect through an ablation; the matched condition is the "
    "primary evaluation condition."
)
body(
    "The channel simulator is implemented in src/preprocess/channel.py. It exposes "
    "AAC round-trip, additive noise at a target SNR, noise extraction, bank "
    "construction, and a seeded channel_match function. Seeding makes synthetic "
    "generation reproducible across reruns."
)

heading("Acoustic and text features", 2)
body(
    "Three feature representations were used for the detector. eGeMAPS v02 "
    "functionals were extracted with openSMILE, producing 88 values per 4 s "
    "segment. LFCCs used a 25 ms Hamming window, a 10 ms hop, a 512-point FFT, 30 "
    "linearly spaced triangular filters, a log, and a DCT-II; the first 20 cepstra "
    "excluding c0 plus first-order deltas formed a 40-dimensional frame vector. c0 "
    "was removed because it mainly carries gain and channel information. WavLM "
    "embeddings used the frozen microsoft/wavlm-base-plus encoder. The last hidden "
    "layer was pooled by mean and standard deviation over the valid frames, giving "
    "1,536 dimensions per segment. The encoder was not fine-tuned."
)
body(
    "The three representations target different shortcuts. eGeMAPS summarises "
    "prosodic and spectral functionals and is a standard anti-spoofing baseline. "
    "LFCC preserves fine spectral detail and is used with a frame-level GMM. WavLM "
    "provides a large pretrained speech representation that captures synthesis "
    "artefacts not explicit in handcrafted features. The table below lists the dimensions "
    "and storage formats."
)
add_table(
    ["Feature", "Dimension", "Level", "Storage"],
    [
        ("eGeMAPS v02", "88", "segment", "Parquet; segment_id + 88 columns"),
        ("LFCC + deltas", "40", "frame", "NPZ; segment_ids, offsets, frames"),
        ("WavLM-base-plus mean+std", "1,536", "segment", "Parquet; segment_id + 1,536 columns"),
        ("Speaking MFCCs", "40", "frame/segment summary", "In-memory; heatmap and mean/std"),
        ("Content sentence embeddings", "384", "sentence unit", "In-memory; MiniLM-L6"),
    ],
    "Feature dimensions and storage.",
)
body(
    "The feature extractors are implemented in src/features/egemaps.py, lfcc.py, "
    "and wavlm.py. eGeMAPS and WavLM group segments by recording so each WAV is "
    "decoded once. LFCC stores a flat frame array with offsets, which keeps a "
    "corpus in one file. Feature caches are keyed by manifest name and can be "
    "rebuilt with --force."
)

heading("Detectors, training, and calibration", 2)
body(
    "Three segment-level detectors were compared. The SVM used StandardScaler and "
    "an RBF kernel with C=1, gamma=scale, and balanced class weights. The GMM "
    "trained one diagonal-covariance Gaussian mixture per class, with 8 components, "
    "regularisation 1e-3, up to 200,000 frames per class sampled deterministically, "
    "and 200 EM iterations; the score was the mean log-likelihood ratio. The final "
    "WavLM detector used StandardScaler and L2 logistic regression with C=1, lbfgs, "
    "2,000 iterations, and balanced class weights. A segment score was the "
    "decision function; a recording score was the mean over its segments."
)
body(
    "Class imbalance was handled with balanced class weights for SVM and logistic "
    "regression. The GMM sampled up to 200,000 frames per class from a shuffled "
    "order with a fixed random state. Hyperparameters were fixed before the final "
    "evaluation and were not tuned on the test folds. The final WavLM bundle was "
    "refit on all matched segments after evaluation, so the deployment model uses "
    "all available data. Its training EER is zero by construction and is not "
    "reported as a result."
)
body(
    "Probabilities were calibrated with Platt scaling. Out-of-fold scores from the "
    "speaker-disjoint and LOGO evaluations were pooled; 28,356 scores were used. A "
    "one-dimensional logistic regression fitted p = 1 / (1 + exp(-(a s + b))) with "
    "a=0.783 and b=2.194. The decision threshold remained 3.6907. The calibrated "
    "probability is a posterior under the corpus class balance (about 29% spoof), "
    "not a universal prior."
)
body(
    "The ONNX export includes the frozen encoder, mean+std pooling, scaler, and "
    "linear head in one graph. It uses opset 17, dynamic sample length, and one "
    "float32 input named input_values with one output named score. The file is "
    "361 MB, and the maximum absolute difference from PyTorch on three held-out "
    "chunks was 3.1e-5. ONNX Runtime executes on CPU. The table below summarises the "
    "detector configurations."
)
add_table(
    ["Component", "Configuration"],
    [
        ("eGeMAPS + SVM", "88 functionals; StandardScaler; RBF-SVM, C=1, gamma=scale, balanced"),
        ("LFCC + GMM", "40 dimensions; 8 diagonal components; reg=1e-3; 200,000 frames/class; 200 iterations"),
        ("WavLM + linear", "Frozen WavLM-base-plus; mean+std (1,536); StandardScaler; logistic C=1, lbfgs, 2,000 iterations, balanced"),
        ("Calibration", "Platt scaling; a=0.783, b=2.194; 28,356 out-of-fold scores"),
        ("Decision", "Threshold 3.6907; score scale 14.899"),
        ("ONNX", "Opset 17; 361 MB; maximum parity 3.1e-5; CPU Runtime"),
    ],
    "Detector, calibration, and export configurations.",
)

heading("Evaluation protocol and metrics", 2)
body(
    "Evaluation used speaker-disjoint five-fold cross-validation with seed 1337. "
    "The 66 assigned speakers were shuffled once and assigned to five folds of 14, "
    "13, 13, 13, and 13 speakers. A fold was held out; the other folds trained the "
    "detector. Clones inherited the source speaker's fold, so no group straddled "
    "the boundary. Leave-one-generator-out evaluation held out either XTTS or "
    "Piper and crossed the held-out family with the speaker folds: training used "
    "human speech plus the other generator, and testing used human speech plus the "
    "held-out generator. The protocol therefore tests both unseen speakers and an "
    "unseen generator family."
)
body(
    "The primary metric was equal error rate. Operating points were obtained by "
    "sorting scores and computing FAR and FRR at every threshold. EER was the "
    "interpolated threshold at which FAR = FRR. Rank AUC was computed with the "
    "Mann-Whitney formulation, with ties counted as half. Normalised minimum "
    "detection cost used p_target=0.05, c_miss=1, and c_fa=10, divided by the "
    "minimum of c_miss p_target and c_fa (1 - p_target). Confidence intervals were "
    "95% percentile intervals from a cluster bootstrap over speakers: 1,000 "
    "resamples for the main reports and 400 for per-generator summaries. Segment-"
    "level and recording-level EER are reported; recording scores are means over "
    "segments."
)
body(
    "A descriptive per-batch breakdown (AUDIO1 vs AUDIO2) was computed from pooled "
    "scores. It answers whether the newer batch is harder but is not a held-out "
    "batch protocol. The clean-clone ablation used the same folds and the same "
    "handcrafted detectors on clean clones; WavLM was evaluated on the matched "
    "corpus only. The final deployment bundle's training EER is not used as a "
    "performance estimate."
)
add_table(
    ["Setting", "Value"],
    [
        ("Speaker folds", "5; 14/13/13/13/13 speakers"),
        ("Fold seed", "1337"),
        ("LOGO families", "XTTS-v2 and Piper"),
        ("Leakage rule", "A group_id never crosses train/test"),
        ("Segment metric", "EER; rank AUC; normalized min-DCF"),
        ("Recording metric", "EER of mean segment scores"),
        ("Bootstrap", "1,000 resamples; 400 per-generator"),
        ("Confidence level", "95%"),
        ("Cost parameters", "p_target=0.05; c_miss=1; c_fa=10"),
    ],
    "Evaluation settings.",
)

heading("Statistical analysis considerations", 2)
body(
    "The unit of observation differs between the detector and the feedback modules. "
    "Detector metrics are computed on segments, but segments from one speaker are "
    "not independent. Treating every segment as an independent trial would "
    "understate the variance and produce intervals that are too narrow. The cluster "
    "bootstrap therefore resamples speaker groups with replacement, keeps all "
    "segments of a sampled group, and recomputes EER on the resampled pool. The "
    "resulting percentile interval reflects speaker-level variability. The same "
    "logic explains why per-fold EER can be more variable than the pooled interval: "
    "a fold contains only 13 or 14 speakers, and one unusual voice can move the "
    "fold estimate substantially."
)
body(
    "No correction for multiple comparisons is applied because the comparison of "
    "the three detectors was planned and the reported intervals are descriptive. "
    "The three models differ in feature representation and classifier family, so "
    "the comparison is not a controlled ablation of one factor. The clean-versus-"
    "matched comparison is closer to an ablation because the folds, labels, and "
    "classifiers are fixed and only the channel simulation changes. Even there, the "
    "two slices contain different synthetic recordings, so the contrast includes "
    "sampling variation. The reported differences should therefore be read as "
    "effect sizes with intervals, not as significance tests."
)
body(
    "The EER threshold is a summary operating point, not a recommended deployment "
    "threshold. A real application must choose a threshold from the relative cost "
    "of a false accusation and a missed detection, and from the expected base rate "
    "of synthetic submissions. The calibrated probability is supplied to make that "
    "choice interpretable, but the calibration itself depends on the corpus class "
    "balance. If the deployment prior differs from the corpus prior, the "
    "probability should be adjusted before it is shown to an instructor. The "
    "system therefore reports both the score and the calibrated probability, and "
    "it states that the decision is advisory."
)

heading("Data governance and operational workflow", 2)
body(
    "All raw recordings, normalised audio, transcripts, and feature caches remain "
    "on the local machine. The repository excludes them through .gitignore and "
    ".dockerignore. The version-controlled artefacts are source code, tests, "
    "configuration, small joblib bundles, aggregate reports, and figures. A "
    "reviewer can inspect the pipeline and the reported metrics without receiving "
    "any student audio. The ONNX graph is excluded because of its size, and it is "
    "regenerated by a Make target. The consent and ethics documentation for the "
    "corpus and for voice cloning is [[PLACEHOLDER]]."
)
body(
    "The operational workflow has five steps. First, the instructor records or "
    "uploads a response through the dashboard. Second, the application decodes the "
    "file, normalises it, and segments it for the detector while keeping the "
    "original waveform for the acoustic analysis. Third, ASR produces word "
    "timestamps and text; the acoustic, speech, fluency, and content modules run on "
    "those outputs. Fourth, the active authenticity model scores each window and "
    "aggregates a recording decision with a calibrated probability. Fifth, the "
    "report builder assembles the score, criteria, recommendations, transcript, "
    "content comparison, plots, and authenticity panel into JSON, HTML, and PDF."
)
body(
    "The workflow is deliberately advisory. The dashboard does not block a "
    "submission, does not write to a gradebook, and does not retain audio after the "
    "session unless the user downloads a report. The authenticity panel includes a "
    "disclaimer that a high score is not proof of misconduct. A human instructor "
    "remains responsible for interpreting the evidence and for following the "
    "institution's academic-integrity procedure. The interface does not attempt to "
    "identify the generator, the voice, or the student's intent."
)

heading("Deployment, maintenance, and failure modes", 2)
body(
    "The CPU image is the deployment target. It contains CPU-only PyTorch, ONNX "
    "Runtime, faster-whisper, sentence-transformers, Gradio, and the report "
    "libraries. The ROCm image is a development and training environment and is not "
    "required at inference. The dashboard binds to 0.0.0.0:7860 inside the "
    "container and is published on the host. Startup loads the default detector "
    "from the registry; if the ONNX file is missing, the application falls back to "
    "the joblib bundle or reports a clear error instead of silently using an "
    "unvalidated model."
)
body(
    "The main failure modes are a missing model file, an unsupported ONNX opset, a "
    "corrupt or malicious archive, an audio format that ffmpeg cannot decode, an "
    "ASR failure on very noisy audio, and a transcript with no sentence "
    "punctuation. Each has an explicit path. Model import validates the graph, "
    "metadata, opset, archive members, checksum, and a smoke-test score before "
    "activation. Audio decoding raises a user-facing error. Content assessment "
    "falls back to word windows when punctuation is absent. If the fluency head is "
    "uncertain, the rubric uses the rule-based score. If the detector is "
    "unavailable, the feedback modules still run and the authenticity panel is "
    "marked unavailable."
)
body(
    "Maintenance has two parts. The detector must be refreshed as synthesis systems "
    "improve; a frozen WavLM model trained on XTTS and Piper will not necessarily "
    "generalise to a new commercial system. The correct procedure is to add new "
    "negatives, rerun the speaker-disjoint and leave-one-generator-out protocols, "
    "recalibrate on out-of-fold scores, and re-export the ONNX graph. The feedback "
    "rubric must be recalibrated if the speaking task or the student population "
    "changes, because the WPM and pause bands were estimated on this corpus. Both "
    "procedures are supported by the Make targets and the configuration files."
)

heading("Speaking-feedback analysis", 2)
body(
    "Acoustic analysis used Praat for F0 and vocal stability. F0 was estimated "
    "with a 10 ms step between 75 and 500 Hz. The analysis reported median F0, "
    "mean and standard deviation in Hz, semitone standard deviation, the 5th-95th "
    "semitone range, voiced ratio, and mean pitch strength. Loudness used a "
    "frame-energy contour and reported the mean active level, standard deviation, "
    "10th/90th percentiles, and silence ratio. MFCCs used librosa with 40 "
    "coefficients, a 25 ms window, a 10 ms hop, a 512-point FFT, and 40 mel bands; "
    "the dashboard shows a heatmap and per-coefficient means and standard "
    "deviations. Input quality reported SNR, clipping ratio, DC offset, and "
    "duration."
)
body(
    "Jitter, shimmer, and HNR were computed with Praat from a sustained vowel. "
    "Local jitter and local shimmer used the standard Praat period and amplitude "
    "perturbation definitions; HNR used the harmonicity object. These metrics are "
    "only meaningful for steady phonation, so they are reported on the dedicated "
    "vowel tab and are not interpreted on running speech. Running-speech vocal "
    "stability is represented by pitch variability and voiced ratio, and the rubric "
    "marks the approximation."
)
body(
    "Speech analysis used word timestamps. Speaking span was the time from the "
    "first word start to the last word end. WPM was words divided by span times 60; "
    "audio-duration WPM used the full recording. Articulation rate excluded pauses "
    "of at least 0.3 s. Pauses were inter-word gaps of at least 0.3 s, summarised "
    "by count, total duration, mean, maximum, and proportion of speaking span; "
    "leading and trailing silence were reported separately. Filler words used a "
    "lexicon of hesitations (um, umm, uh, er, erm, ah, hmm), discourse markers "
    "(well, like, so, right, okay, actually, basically), and phrases (you know, I "
    "mean, sort of, kind of). Repetitions included immediate word repeats, repeated "
    "2- and 3-grams, and self-correction phrases (I mean, sorry, let me start over, "
    "no wait, or rather). Counts were normalised per minute."
)
body(
    "The fluency head was trained on Speechocean762, which contains 5,000 English "
    "utterances from 250 non-native speakers with human fluency scores from 0 to "
    "10. Scores were binned into low (0-5), medium (6-7), and high (8-10). Features "
    "were speaking rate, F0 statistics, energy statistics, silence ratio, and 40 "
    "MFCC means and standard deviations. Speaker-grouped five-fold "
    "cross-validation compared StandardScaler+logistic regression with histogram "
    "gradient boosting; logistic regression was selected. Accuracy was 0.704, "
    "macro-F1 0.630, and the majority baseline 0.669. A 0.55 gate suppresses "
    "low-confidence model levels and falls back to the rule-based fluency score. "
    "When the model is retained, its level is blended 50/50 with the rule-based "
    "fluency score. The head is a proxy because the training data are read "
    "sentences, not spontaneous answers."
)
body(
    "The rubric combines five criteria: content 30%, fluency 30%, pace 15%, vocal "
    "stability 15%, and loudness 10%. Pace uses a target band of 60-120 WPM, "
    "calibrated on the student corpus. Pauses and fillers use thresholds from the "
    "corpus distribution. Vocal stability uses jitter, shimmer, and HNR when a "
    "vowel is available; otherwise it uses pitch variability and voiced ratio. "
    "Loudness uses the energy standard deviation and a clipping penalty. The score "
    "is 0-100; when content is absent, the remaining weights are renormalised. "
    "Recommendations are rule-based and point to the metric that triggered them. "
    "The table below gives the scoring bands and the direction of each criterion."
)
add_table(
    ["Criterion", "Weight", "Inputs", "Mapping"],
    [
        ("Content", "0.30", "Semantic coverage and relevance; key terms", "0.7 semantic + 0.3 key terms; similarity 0.20-0.70 maps to 0-100"),
        ("Fluency", "0.30", "Pause ratio; fillers/min; repetitions/min", "Pauses 0.5, fillers 0.3, repetitions 0.2; good/bad bands 0.20-0.45, 2-10, 0.5-4; model level 20/60/90 blended 50/50"),
        ("Pace", "0.15", "Words per minute", "100 inside 60-120 WPM; linear fall to 0 at 40 WPM outside the band"),
        ("Vocal stability", "0.15", "Jitter, shimmer, HNR; pitch fallback", "Jitter 1-3%, shimmer 3.5-8%, HNR 20-10 dB; fallback semitone SD 1.2-6 and voiced ratio 0.35-0.95"),
        ("Loudness", "0.10", "Energy standard deviation; clipping", "100 at 2 dB, 0 at 8 dB; clipping penalty up to 30 points"),
    ],
    "Rubric criteria, weights, and scoring bands.",
    font_size=8.5,
)
body(
    "The fluency head uses an 87-dimensional vector rather than the full acoustic "
    "object. The vector contains seven scalar measures and the first 40 MFCC means "
    "and standard deviations. Filler and repetition counts are deliberately "
    "excluded because the public training corpus does not provide word timestamps; "
    "including them would create a train-test mismatch. The table below lists the "
    "vector. The model outputs a level and a probability; the rubric uses the level "
    "only when the maximum class probability is at least 0.55, and the 50/50 blend "
    "prevents the model from overriding the transparent rule score."
)
add_table(
    ["Block", "Features", "Dimensions"],
    [
        ("Rate", "wpm", "1"),
        ("Pitch", "voiced_ratio, semitone_std, semitone_range", "3"),
        ("Energy", "energy_mean_dbfs, energy_std_db, silence_ratio", "3"),
        ("Spectral", "MFCC mean 00-39 and MFCC std 00-39", "80"),
        ("Total", "", "87"),
    ],
    "Fluency feature vector.",
    font_size=8.5,
)

heading("Content assessment", 2)
body(
    "Content assessment compares the student transcript with an instructor model "
    "answer. Both texts are split into sentence-like units at sentence punctuation, "
    "with an 80-word fallback for unpunctuated speech. Each unit is embedded with "
    "all-MiniLM-L6-v2, a 384-dimensional sentence encoder, and L2-normalised. For "
    "each model-answer unit, the maximum cosine similarity to a response unit is "
    "computed; the mean of these maxima is model-answer coverage. For each response "
    "unit, the maximum similarity to a model-answer unit is computed; the mean is "
    "response relevance. The semantic similarity is 0.7 coverage + 0.3 relevance. "
    "The semantic score maps a cosine similarity of 0.20-0.70 to 0-100, clipped to "
    "the range."
)
body(
    "Key-term detection uses normalised phrase matching. Input terms may include "
    "aliases written as term|alias1|alias2. Text is case-folded, punctuation is "
    "replaced by spaces, and each alias is matched with word boundaries. Found and "
    "missing terms are reported. Key-term coverage is found terms divided by total "
    "terms. The content score is 0.7 semantic score + 0.3 key-term coverage. Model "
    "answers and key terms are optional instructor inputs; presets are stored in "
    "configs/content.yaml. The task set, model answers, key terms, validation set, "
    "and the individual response used for the illustrative example are "
    "[[PLACEHOLDER]]."
)
body(
    "The content module is implemented in src/analysis/content.py and integrated "
    "into the analysis pipeline. If no model answer is supplied, content is skipped "
    "and the rubric renormalises. The system does not claim a validated content "
    "score without a proper study; the reported content result is an illustrative "
    "single case. The table below states the intermediate quantities and their "
    "ranges so the output can be recomputed from a transcript."
)
add_table(
    ["Quantity", "Definition", "Range"],
    [
        ("Model-answer units", "Sentence-like spans split at . ! ? or 80 words", "1 to n"),
        ("Response units", "Sentence-like spans split at . ! ? or 80 words", "1 to m"),
        ("Coverage", "Mean over answer units of max cosine to a response unit", "0 to 1"),
        ("Relevance", "Mean over response units of max cosine to an answer unit", "0 to 1"),
        ("Semantic similarity", "0.7 coverage + 0.3 relevance", "0 to 1"),
        ("Semantic score", "Linear map of 0.20-0.70 cosine to 0-100, clipped", "0 to 100"),
        ("Key-term coverage", "Found terms divided by requested terms", "0 to 1"),
        ("Content score", "0.7 semantic score + 0.3 key-term coverage x 100", "0 to 100"),
    ],
    "Content-assessment quantities.",
    font_size=8.5,
)

heading("Dashboard architecture", 2)
body(
    "The browser interface is a Gradio Blocks application. It runs offline and "
    "binds to port 7860 inside the container. It provides four tabs: Response, "
    "Vocal stability, Report, and Authenticity, plus a Model tab for detector "
    "management. The application is intentionally CPU-only: ASR, WavLM, MiniLM, "
    "ONNX Runtime, and report rendering all run on CPU. The same dashboard runs in "
    "the CPU and ROCm images."
)
add_table(
    ["Tab", "Components", "Function"],
    [
        ("Response", "Microphone/upload; content accordion (preset, model answer, key terms); Analyze button", "Runs acoustic, speech, fluency, content and authenticity analysis; shows score, metrics, transcript, recommendations, content summary, and five plots"),
        ("Vocal stability", "Microphone/upload; Measure button", "Computes jitter, shimmer, HNR and pitch from a sustained vowel"),
        ("Report", "Build report button; file outputs", "Exports JSON, self-contained HTML and PDF from the last analysis"),
        ("Authenticity", "Summary, window table, detail", "Shows human-vs-AI decision, calibrated probability, per-window scores, input quality"),
        ("Model", "Model card, export, import, registry, activate/default/delete", "Exports or imports ONNX detectors, validates them, and switches the active model"),
    ],
    "Dashboard tabs and components.",
)
body(
    "The analyze handler decodes the audio, runs ASR, computes the acoustic and "
    "speech measures, applies the fluency gate, optionally runs content "
    "assessment, runs the active authenticity model, builds the report object, and "
    "renders the plots. The vowel handler runs the sustained-vowel analysis. The "
    "report handler renders the stored report into JSON, HTML, and PDF. The "
    "content-preset handler fills the model-answer and key-term fields from "
    "configs/content.yaml."
)
add_table(
    ["Handler", "Purpose"],
    [
        ("analyze", "Full response analysis and report object"),
        ("check_vowel", "Jitter/shimmer/HNR and pitch for a sustained vowel"),
        ("build_files", "JSON, HTML and PDF report from the stored report"),
        ("export_current_model", "Zip export of the active ONNX model and metadata"),
        ("import_model_handler", "Upload, validate, and register an ONNX model"),
        ("activate_model_handler", "Switch the session's active detector"),
        ("set_default_model_handler", "Persist the startup default pointer"),
        ("delete_model_handler", "Delete an imported model and fall back if needed"),
        ("load_content_preset", "Fill content fields from a task preset"),
    ],
    "Dashboard handlers.",
)
body(
    "The Model tab maintains a registry under models/imported/<name>/. An imported "
    "model is accepted only if it is a single ONNX graph with input input_values "
    "and output score, a metadata JSON containing feature, threshold, scale, and "
    "sample_rate, a supported opset, and a finite score on a smoke test. Zip "
    "members are checked for absolute paths, parent traversal, and symlinks. The "
    "validator also checks the SHA-256, size, and ONNX checker result. A failed "
    "import leaves the current model untouched. Activation is per session; a "
    "default pointer can persist across restarts. The table below lists the registry "
    "checks."
)
add_table(
    ["Check", "Rule"],
    [
        ("Format", "ONNX only; joblib/pickle import is rejected"),
        ("Input / output", "input_values and score names"),
        ("Metadata", "feature, threshold, scale, sample_rate=16000"),
        ("Opset", "Supported by ONNX Runtime (13-21)"),
        ("Runtime", "CPU session and finite score on smoke input"),
        ("Archive", "No absolute paths, parent traversal, or symlinks"),
        ("Integrity", "SHA-256 recorded; size limit 1.5 GB"),
        ("Activation", "Per session; optional persisted default"),
    ],
    "Model registry checks.",
)
body(
    "The report builder stores the evaluation, acoustic, speech, ASR, fluency, "
    "content, and spoof fields. Charts are pitch, loudness, MFCC, pause timeline, "
    "and criteria. The HTML report is a self-contained document with base64 images. "
    "The PDF is generated with fpdf2 and embeds the same charts. JSON is the "
    "machine-readable artefact used by the summary scripts."
)

heading("Reproducibility and commands", 2)
body(
    "A Makefile is the supported entry point; docker compose is not required. "
    "Targets wrap the command-line scripts and pass the container name. The full "
    "pipeline is deterministic given the corpus, the seed 1337, and the fixed "
    "hyperparameters. Synthetic generation is seeded per speaker and condition. "
    "The table below lists the principal commands."
)
add_table(
    ["Command", "Purpose"],
    [
        ("make inventory", "Scan DATASET; raw manifest and corpus report"),
        ("make qa", "Channel, level, silence and clipping checks"),
        ("make manifest", "human.csv, unique recording ids, speaker folds"),
        ("make preprocess", "16 kHz normalisation, VAD, 4 s/2 s segments"),
        ("make transcribe", "faster-whisper transcripts with word timestamps"),
        ("make noise-bank", "Room-tone bank from other-fold gaps"),
        ("make piper / piper-matched", "Piper clean / channel-matched clips"),
        ("make corpus-xtts", "XTTS clean and matched clones for every speaker"),
        ("make slice-corpus / clean", "Matched / clean evaluation manifests and audits"),
        ("make features / features-wavlm", "eGeMAPS+LFCC / WavLM feature caches"),
        ("make eval / eval-wavlm", "SVM+GMM / linear-head CV and LOGO"),
        ("make train-final-wavlm", "Refit the final WavLM bundle"),
        ("make export-onnx", "Export and parity-check the ONNX graph"),
        ("make fluency-data / train", "Speechocean762 features and fluency head"),
        ("make corpus-eval / clean-ablation", "Full matched / clean pipelines"),
        ("make summary / batch-summary", "Pooled and per-batch EER tables"),
        ("make dashboard", "Run the Gradio application"),
        ("make predict INPUT=...", "Score one WAV with the offline detector"),
        ("make test / lint", "Pytest and ruff"),
    ],
    "Principal commands.",
)
body(
    "The reported experiment used a 16-core CPU host with about 24 GB of RAM and "
    "an AMD RX 7800 XT GPU for synthetic generation and WavLM extraction. The "
    "dashboard and ONNX inference used CPU only. The exact wall-clock times for "
    "the complete study are [[PLACEHOLDER]]; the observed clone generation and "
    "feature extraction were the dominant training costs."
)

heading("Testing", 2)
body(
    "The suite uses pytest and covers metrics and splits, preprocessing, manifests, "
    "feature extraction, model training, reports, content assessment, the dashboard "
    "handlers, ONNX inference, and the model registry. The table below lists the test "
    "files and their scope. The suite contains 96 tests and passes in both the CPU "
    "and ROCm images; ruff checks the source tree."
)
add_table(
    ["Test file", "Scope"],
    [
        ("test_eval.py", "EER, AUC, min-DCF, bootstrap, splits, leakage"),
        ("test_preprocess.py", "Normalisation, VAD, segmentation"),
        ("test_features.py", "eGeMAPS, LFCC shapes and offsets"),
        ("test_wavlm.py", "Pooling and feature names"),
        ("test_models.py", "SVM, GMM, linear separability"),
        ("test_inference.py", "Joblib/ONNX predictors, calibration"),
        ("test_acoustic.py", "Pitch, energy, MFCC, jitter/shimmer"),
        ("test_speech.py", "Pauses, fillers, repetitions"),
        ("test_fluency.py", "Feature vector, class order, bins"),
        ("test_content.py", "Coverage, relevance, key terms"),
        ("test_rubric.py", "Criteria, weights, content, gate"),
        ("test_pipeline.py", "End-to-end analysis with fake ASR"),
        ("test_report.py", "JSON, HTML and PDF content"),
        ("test_dashboard.py", "Handlers and Blocks construction"),
        ("test_model_registry.py", "Import, validation, activation, deletion"),
        ("test_inventory.py / manifest.py", "Take parsing, identifiers, folds"),
        ("test_slice.py / audit.py", "Slice caps and manifest audits"),
        ("test_batches.py", "Per-batch EER mapping"),
        ("test_run_linear.py", "Linear model end-to-end"),
        ("test_summary.py", "Cross-report summary"),
    ],
    "Test suite coverage.",
)

heading("Module and function reference", 2)
body(
    "The listing below enumerates the modules, classes, functions, and methods in "
    "src/ and scripts/. Each line gives the module, the callable signature, and the "
    "first line of its docstring where available. Internal helpers are included "
    "because they implement the reproducible pipeline. The listing serves as the "
    "code-level reference for the methods described above."
)
for module, signature, text in REFERENCE:
    if signature == "module":
        listing(f"{module} :: {text}")
    else:
        listing(f"{module} :: {signature} :: {text}")

heading("Detailed module descriptions", 2)
body(
    "The module listing above is intentionally compact. This subsection expands the "
    "implementation responsibilities of the major packages, including the inputs, "
    "outputs, and failure modes that matter for reproduction."
)
lead(
    "Core plumbing. ",
    "src/config.py resolves project paths and environment overrides, defines the "
    "manifest column contract, and exposes a Settings object used by every entry "
    "point. DIPLOMA_ROOT changes the project root and DIPLOMA_DATA_DIR changes the "
    "raw corpus location; relative paths are always resolved against the project "
    "root. src/audio.py wraps ffprobe and soundfile, reads audio as a two-channel "
    "array, computes channel RMS, selects the active channel, and measures dBFS. "
    "src/speakers.py applies the alias, consent, and unassigned-speaker registry so "
    "spelling variants do not create duplicate groups. src/asr.py wraps "
    "faster-whisper, passes waveforms directly to avoid PyAV, and returns segments, "
    "word timestamps, language, and confidence."
)
lead(
    "Preprocessing and channel simulation. ",
    "src/preprocess/normalize.py implements active-channel selection, soxr "
    "resampling, a fourth-order Butterworth high-pass at 60 Hz, and speech-active "
    "RMS normalisation to -23 dBFS. vad.py computes 20 ms frame energy with a 10 ms "
    "hop, an adaptive threshold, gap merging, and optional Silero; segment.py turns "
    "regions into 4 s windows with a 2 s hop and a 60% speech-ratio rule. "
    "channel.py implements AAC round-trip at three bitrates, quiet-gap extraction, "
    "cross-fold noise sampling, SNR-scaled mixing, a compressed noise bank, and a "
    "seeded channel_match function. pipeline.py coordinates the stages and writes "
    "the normalised WAVs and segment index idempotently. Raw recordings are only "
    "read, never modified."
)
lead(
    "Feature extraction. ",
    "src/features/egemaps.py loads openSMILE eGeMAPSv02 at the functionals level and "
    "extracts 88 values per 4 s segment; work is grouped by recording and "
    "parallelised across recordings. lfcc.py builds a linear triangular filterbank, "
    "applies a windowed FFT, log, DCT-II, and first-order deltas; c0 is dropped to "
    "reduce gain sensitivity. The extractor writes a flat frame array plus segment "
    "offsets, which avoids thousands of small files. wavlm.py loads "
    "microsoft/wavlm-base-plus, pools the last hidden layer with mean and standard "
    "deviation over the attention mask, and stores 1,536-dimensional vectors in "
    "Parquet. All extractors are cached by manifest name and expose a force rebuild."
)
lead(
    "Detectors and inference. ",
    "src/models/svm.py wraps StandardScaler and an RBF SVC with balanced class "
    "weights and scores with decision_function. gmm.py trains one diagonal GMM per "
    "class, samples up to 200,000 frames per class deterministically, and scores the "
    "mean log-likelihood ratio. linear.py wraps StandardScaler and L2 logistic "
    "regression for the frozen WavLM embeddings. src/inference.py is the runtime "
    "adapter: it segments an arbitrary waveform, extracts the selected feature, "
    "supports joblib and ONNX backends, applies Platt calibration when present, and "
    "returns a decision, calibrated probability, score, threshold, per-window rows, "
    "and input quality. src/export_onnx.py builds a wrapper around the encoder, "
    "pooling, scaler, and linear head, exports opset 17, checks the ONNX model, and "
    "measures parity."
)
lead(
    "Evaluation. ",
    "src/eval/metrics.py implements ROC operating points, interpolated EER, "
    "Mann-Whitney AUC, normalized minimum detection cost, and a cluster bootstrap "
    "over speakers. protocol.py loads manifests, builds speaker-disjoint and "
    "leave-one-generator-out folds, and asserts that no group_id crosses a split. "
    "run.py merges a manifest with a feature table or frame cache, fits each fold, "
    "scores held-out segments, and writes metrics, per-fold rows, scores, and a DET "
    "plot. report.py writes the JSON/CSV artefacts and the probit DET image. "
    "summarize_evaluations.py aggregates all reports into summary.csv, and "
    "summarize_batches.py maps recordings and clone groups to AUDIO1/AUDIO2."
)
lead(
    "Speaking analysis. ",
    "src/analysis/acoustic.py computes F0, energy, MFCCs, input quality, and "
    "voice stability. Praat provides F0 and jitter/shimmer/HNR; librosa provides "
    "MFCCs; a frame-energy pass provides loudness. speech.py turns word timestamps "
    "into WPM, articulation rate, pause statistics, filler events, repetitions, and "
    "self-corrections. fluency.py defines the 87-dimensional feature vector, the "
    "low/medium/high bins, the trained model, and prediction. rubric.py combines "
    "criteria, thresholds, recommendations, and the weighted score. content.py "
    "implements sentence embedding, coverage, relevance, key-term matching, and the "
    "content score. pipeline.py runs the full response analysis, applies the "
    "fluency gate, optionally runs content assessment, and calls the rubric."
)
lead(
    "Reporting. ",
    "src/report/builder.py turns an analysis into a report dictionary and renders "
    "five matplotlib figures. charts.py provides pitch, loudness, MFCC, pause "
    "timeline, criteria, and score visuals. html.py uses a Jinja2 template with "
    "inline CSS and base64 images, producing a self-contained file. pdf.py uses "
    "fpdf2 with a text-first layout, tables, and embedded charts. write_json "
    "produces the machine-readable report. The report includes the score, criteria, "
    "recommendations, transcript, content section, acoustic charts, and the "
    "authenticity panel with a disclaimer."
)
lead(
    "Dashboard and model registry. ",
    "src/dashboard/app.py defines the Gradio Blocks interface, tabs, inputs, "
    "handlers, and session state. Content inputs are optional and presets are read "
    "from configs/content.yaml. spoof.py caches predictors by path and modification "
    "time; fluency.py loads the fluency bundle. models.py implements the on-disk "
    "registry, zip export, safe extraction, ONNX/metadata validation, smoke testing, "
    "SHA-256, activation, default pointer, and deletion. The interface is CPU-only "
    "and offline; the same code runs in the CPU and ROCm images."
)
lead(
    "Command-line scripts. ",
    "scripts/ contains one entry point per reproducible stage: inventory, QA, "
    "manifest, transcription, transcript summary, noise bank, Piper, XTTS, slice "
    "construction, slice audit, eGeMAPS/LFCC and WavLM extraction, SVM/GMM and "
    "linear evaluation, final training, ONNX export, fluency data and training, "
    "evaluation summaries, batch summaries, and single-file prediction. The shell "
    "scripts run_corpus_eval.sh and run_clean_ablation.sh chain the Make targets for "
    "the matched and clean experiments. All scripts accept explicit paths and print "
    "a machine-readable or tabular summary."
)
lead(
    "Tests and quality control. ",
    "The pytest suite covers metrics, splits, preprocessing, features, models, "
    "inference, calibration, acoustic and speech analysis, fluency, content, the "
    "rubric, the pipeline, reports, dashboard handlers, the model registry, "
    "manifests, slice audits, and batch summaries. Tests use fixed seeds and fake "
    "ASR/encoder objects where a model download would otherwise be required. The "
    "suite contains 96 tests and passes in both images; ruff checks the source tree. "
    "The Makefile targets test, lint, and fmt provide the same checks for reviewers."
)

heading("Configuration reference", 2)
body(
    "Configuration is kept in YAML so paths, thresholds, weights, and presets can "
    "change without code edits. The listing expands the flattened keys used by the "
    "pipeline, evaluation, rubric, content assessment, and speaker registry."
)
for key, value in CONFIG_ROWS:
    listing(f"{key} = {value}")

heading("Recording quality assurance in detail", 2)
body(
    "The quality-assurance stage produced one row per recording and a flag string "
    "for every anomaly. The flags are not mutually exclusive. Ninety-four files "
    "carry silent_channel, six carry no flag, three combine silent_channel with "
    "high_silence, two combine unassigned_speaker with silent_channel, one combines "
    "silent_channel with non_48k, and one combines non_48k with high_silence. The "
    "table below expands the flag counts. A silent channel is expected because the "
    "recordings are stereo camera captures with one microphone channel unused; it "
    "is not a defect for this corpus, but it must be resolved before feature "
    "extraction."
)
add_table(
    ["Flag", "Recordings", "Interpretation"],
    [
        ("silent_channel", "94", "One channel at least 60 dB below the other; active channel selected"),
        ("none", "6", "Both channels carry usable signal"),
        ("silent_channel; high_silence", "3", "Unused channel and more than 65% silence"),
        ("unassigned_speaker; silent_channel", "2", "Camera-named files with no speaker identity"),
        ("silent_channel; non_48k", "1", "Unused channel and 44.1 kHz sample rate"),
        ("non_48k; high_silence", "1", "44.1 kHz and more than 65% silence"),
    ],
    "Quality-assurance flags across the 107 recordings.",
    font_size=8.5,
)
body(
    "The continuous quality measures are summarised below. Clipping was absent: the "
    "clip fraction was zero in every file and the DC offset was effectively zero. "
    "The peak amplitude reached 1.0 in a few files, but the fraction of samples at "
    "full scale remained below the rounding precision of the report, so no "
    "clipping penalty was applied. Silence ratio varied widely because some "
    "students paused for several seconds before speaking and others stopped the "
    "recorder immediately. The VAD and segmentation stages remove leading and "
    "trailing silence, so this variation affects the recording-level duration but "
    "not the segment-level content."
)
add_table(
    ["Measure", "Mean", "SD", "Minimum", "Median", "Maximum"],
    [
        ("Duration (s)", "248.8", "89.9", "40.4", "223.5", "510.9"),
        ("Silence ratio", "0.452", "0.126", "0.150", "0.448", "0.807"),
        ("Peak amplitude", "0.426", "0.241", "0.062", "0.377", "1.000"),
        ("Clip fraction", "0.000", "0.000", "0.000", "0.000", "0.000"),
        ("DC offset", "0.000", "0.000", "0.000", "0.000", "0.000"),
    ],
    "Continuous quality measures for the 107 recordings.",
    font_size=8.5,
)

heading("Speaker identity and take resolution", 2)
body(
    "Speaker identity was the most delicate part of corpus construction. Folder and "
    "file names were written by different people over two collection periods, so "
    "the same student could appear with a transliterated spelling variant, a "
    "different separator, or a take suffix. The inventory stage generated a "
    "Unicode-aware slug and then applied configs/speakers.yaml, which maps aliases "
    "to canonical identifiers and lists the camera files that cannot be assigned. "
    "Without this step, a spelling variant would become a separate speaker, leak "
    "that speaker across folds, and inflate the apparent number of voices."
)
body(
    "Sixty-six speakers remained after alias resolution. The mean number of "
    "recordings per speaker was 1.59, the standard deviation 0.88, and the maximum "
    "four. Twenty-four speakers contributed more than one take. The number of "
    "segments per speaker ranged from 20 to 437, with a median of 146.5 and a mean "
    "of 150.0. This range is larger than the range of recording counts because "
    "recording duration and speech density differ. The table below gives the "
    "distribution. Every take of a speaker was assigned to the same fold, so "
    "multi-take speakers do not create a train-test bridge."
)
add_table(
    ["Quantity", "Minimum", "25th percentile", "Median", "75th percentile", "Maximum"],
    [
        ("Recordings per speaker", "1", "1", "1", "2", "4"),
        ("Segments per speaker", "20", "98.5", "146.5", "191", "437"),
        ("Recording hours per speaker", "0.027", "0.085", "0.101", "0.133", "0.272"),
    ],
    "Speaker-level recording and segment distribution.",
    font_size=8.5,
)
body(
    "The overlapping speaker who appeared in both AUDIO1 and AUDIO2 deserves "
    "separate mention. The two batches were collected at different times and the "
    "newer batch contains 21 speakers who do not appear in the older batch plus "
    "this one returning student. The returning student was mapped to one canonical "
    "identifier and one group_id, and all of that student's recordings were kept in "
    "fold 3. A clone generated from either batch inherits the same group and fold. "
    "This is the correct behaviour for a speaker-disjoint protocol, but it means "
    "that the per-batch descriptive split is not fully independent: fold 3 contains "
    "recordings from both batches for that student."
)

heading("Manifest field contract", 2)
body(
    "Manifests are CSV files with explicit columns and stable types. The recording "
    "manifest describes one row per source file. The segment manifest describes one "
    "row per 4 s window and is the join key for features and scores. The synthetic "
    "manifests extend the segment schema with generator and channel. The table "
    "below lists the fields that downstream code may rely on; additional columns "
    "are permitted and ignored."
)
add_table(
    ["Field", "Applies to", "Type", "Contract"],
    [
        ("recording_id", "recording, segment", "string", "Unique; stable across reruns"),
        ("path", "recording", "string", "Absolute or project-relative source path"),
        ("rel_path", "recording", "string", "Path relative to DATASET; batch is the first component"),
        ("speaker_id", "recording, segment", "string", "Canonical slug after alias resolution"),
        ("speaker_raw", "recording", "string", "Original name before normalisation"),
        ("take", "recording", "integer", "Take number; 1 when no suffix is present"),
        ("duration_s", "recording, segment", "float", "Seconds; positive"),
        ("sample_rate", "recording", "integer", "Source rate in Hz"),
        ("channels", "recording", "integer", "Source channel count"),
        ("consent", "recording, segment", "boolean", "False excludes the row from evaluation"),
        ("unassigned", "recording", "boolean", "True for camera files with no speaker"),
        ("split", "recording, segment", "string", "train, test, or exclude"),
        ("fold", "recording, segment", "integer", "0-4 for assigned speakers; -1 for excluded"),
        ("segment_id", "segment", "string", "Unique within a slice"),
        ("start_s, end_s", "segment", "float", "Offsets into the normalised recording"),
        ("speech_ratio", "segment", "float", "Fraction of the window covered by VAD regions"),
        ("rms_dbfs", "segment", "float", "Level of the window in dBFS"),
        ("generator", "segment", "string", "human, xtts_v2, or piper"),
        ("channel", "segment", "string", "human, clean, or matched"),
        ("label", "segment", "integer", "0 bonafide, 1 spoof"),
        ("group_id", "segment", "string", "Speaker group used by the split"),
        ("score", "scores", "float", "Detector decision score for the segment"),
    ],
    "Manifest field contract.",
    font_size=7.5,
)

heading("Voice activity detection procedure", 2)
body(
    "The VAD is an adaptive energy detector rather than a learned model. The choice "
    "was deliberate: the corpus contains several recording devices and room "
    "conditions, and a simple detector with an explicit floor is easy to audit and "
    "reproduce. The procedure below is the exact order of operations. The threshold "
    "uses the tenth percentile of frame energy as a noise estimate and the median as "
    "a speech estimate, and it never falls below -45 dB."
)
listing(
    """INPUT: waveform x at 16 kHz, frame=20 ms, hop=10 ms
1. frame the signal; compute RMS energy per frame in dB
2. e10 = percentile(energy, 10); e50 = percentile(energy, 50)
3. threshold = max(-45, min(e10 + 10, e50 - 5))
4. active[t] = energy[t] >= threshold
5. merge active runs separated by <= 0.25 s
6. drop merged runs shorter than 0.20 s
7. return speech regions as (start_s, end_s) pairs"""
)
body(
    "Two details matter for reproducibility. First, the threshold is computed per "
    "recording, not per corpus, so a quiet recording and a loud recording each "
    "receive an appropriate threshold. Second, the merge step is applied before the "
    "minimum-duration filter; otherwise a sequence of short bursts separated by "
    "brief gaps would be discarded even though it contains continuous speech. The "
    "same VAD is applied to human and synthetic audio, which prevents the "
    "segmentation from becoming a classifier cue."
)

heading("Segmentation geometry and correlation", 2)
body(
    "Segments start at the first speech region and advance by 2 s until the last "
    "region is covered. A window is retained when at least 60% of its 4 s duration "
    "overlaps a speech region; otherwise it is skipped and the next window is "
    "tested. This policy keeps windows that begin or end in a short pause while "
    "rejecting windows that are mostly silence. Windows are not padded at the end "
    "of a recording: a final partial window is retained only if it meets the same "
    "60% rule, and its duration is still the full 4 s because the normalised "
    "recording extends beyond the last speech region."
)
body(
    "Adjacent windows overlap by 2 s, so segment scores are correlated. The "
    "correlation is useful at inference because it gives a smooth within-recording "
    "trajectory, but it is a liability for evaluation because treating 10,005 "
    "segments as independent trials would overstate precision. The evaluation "
    "therefore reports segment-level and recording-level metrics and uses a "
    "speaker-level cluster bootstrap. The recording score is the arithmetic mean of "
    "its segment scores; no weighting by duration or speech ratio is applied. This "
    "keeps the aggregation transparent and avoids giving long windows more "
    "influence than short ones."
)

heading("Transcription configuration and corpus statistics", 2)
body(
    "Transcription used faster-whisper small.en. The model was selected because it "
    "runs on CPU, provides word-level timestamps, and is small enough to load "
    "alongside WavLM and MiniLM in the dashboard. The decoder settings below were "
    "fixed before the corpus was transcribed. Audio was passed as a float waveform "
    "rather than as a path because the container's PyAV build failed to read some "
    "metadata; passing the waveform avoids that failure and keeps the sample rate "
    "under the caller's control."
)
add_table(
    ["Setting", "Value"],
    [
        ("Model", "faster-whisper small.en"),
        ("Device / compute type", "CPU / int8"),
        ("Beam size", "5"),
        ("VAD filter", "enabled"),
        ("Word timestamps", "enabled"),
        ("Condition on previous text", "False"),
        ("Language", "English, fixed"),
        ("Input", "16 kHz float32 waveform"),
    ],
    "Automatic speech recognition configuration.",
    font_size=8.5,
)
body(
    "The corpus produced 105 English transcripts and no empty transcript. The total "
    "transcribed word count was 30,559. Words per minute, computed over the full "
    "recording duration, had a mean of 71.4, a standard deviation of 21.3, a minimum "
    "of 23.6, and a maximum of 152.4. The mean fraction of low-confidence words was "
    "0.102. One recording, kenesbek_kuanys, reached 0.346 low-confidence words and "
    "was retained because its transcript was still usable and because dropping it "
    "would remove a speaker from a fold. The table below summarises the transcript "
    "corpus."
)
add_table(
    ["Statistic", "Value"],
    [
        ("Transcripts", "105"),
        ("Empty transcripts", "0"),
        ("Total words", "30,559"),
        ("WPM mean / SD", "71.4 / 21.3"),
        ("WPM minimum / maximum", "23.6 / 152.4"),
        ("Mean low-confidence fraction", "0.102"),
        ("Maximum low-confidence fraction", "0.346"),
    ],
    "Transcript corpus statistics.",
    font_size=8.5,
)

heading("Synthetic speech generation parameters", 2)
body(
    "Synthetic negatives were generated in two families so that the detector could "
    "be tested against both a speaker-matched clone and a generic text-to-speech "
    "voice. The table below lists the generation parameters. For XTTS, one "
    "recording per speaker was selected by longest transcript, the transcript was "
    "truncated to 2,000 characters, and a 15 s reference was cut from the first "
    "speech region. The reference was used to compute speaker latents once, and "
    "each 200-character chunk was synthesised with those latents. Chunks were "
    "joined with 0.08 s of silence. For Piper, five low-quality voices were "
    "assigned across folds and 12 transcripts were synthesised per voice."
)
add_table(
    ["Parameter", "XTTS-v2", "Piper"],
    [
        ("Speakers / voices", "66 speakers", "5 voices"),
        ("Text source", "Longest transcript per speaker", "12 transcripts per voice"),
        ("Text limit", "2,000 characters, 200-character chunks", "Full transcript"),
        ("Reference audio", "15 s from first speech", "Not applicable"),
        ("Speaker conditioning", "Latents computed once per speaker", "Voice model"),
        ("Chunk separator", "0.08 s silence", "Model default"),
        ("Clean segments", "3,591", "600 per slice"),
        ("Matched segments", "3,573", "600 per slice"),
        ("Fold inheritance", "Source speaker group and fold", "Voice fold and speaker group"),
    ],
    "Synthetic speech generation parameters.",
    font_size=8.5,
)
body(
    "The two families test different failure modes. XTTS is the harder condition "
    "because it copies the student's voice and reads the student's own content. "
    "Piper is easier because its voices are generic, but it is useful as a control: "
    "a detector that fails on Piper is failing on a clearly synthetic signal. The "
    "matched slice caps Piper at 10 segments per recording so that the generic "
    "family does not dominate the class balance. XTTS is not capped because it is "
    "the primary attack of interest and because its segment count is already close "
    "to the human count per speaker."
)

heading("Channel simulation model", 2)
body(
    "Channel matching is a composition of three operations: codec round-trip, "
    "additive room tone, and re-normalisation. The codec step encodes the clean "
    "synthetic waveform to AAC at a bitrate drawn from {64, 96, 128} kbps, decodes "
    "it back at 48 kHz, and resamples to 16 kHz. The noise step mixes room tone "
    "from a quiet gap of a human recording in another fold. If s is the speech "
    "signal and n is the noise, the mixture is y = s + n * 10^(-SNR/20) * "
    "rms(s)/rms(n), with SNR drawn uniformly between 20 and 34 dB. The mixture is "
    "then RMS-normalised to the same target as the human audio."
)
body(
    "The cross-fold rule is essential. If a clone used room tone from the same "
    "speaker's recording, the detector could learn a speaker-specific noise "
    "signature that would not exist for a real attacker. The noise bank is indexed "
    "by speaker and fold, and the sampler rejects chunks whose fold equals the "
    "clone's fold. The bank used in the reported experiment contained 5.9 MB of "
    "audio and covered all five folds. The clean condition was retained so that the "
    "effect of channel matching could be measured as an ablation. The table below "
    "lists the channel parameters."
)
add_table(
    ["Stage", "Parameter", "Value"],
    [
        ("Codec", "Format / work rate", "AAC / 48 kHz"),
        ("Codec", "Bitrate", "64, 96, or 128 kbps"),
        ("Noise", "Source", "Quiet gaps between speech regions"),
        ("Noise", "Fold rule", "Never the clone's own fold"),
        ("Mixing", "SNR range", "20-34 dB"),
        ("Mixing", "Reference level", "Synthetic speech-active RMS"),
        ("Output", "Target rate / level", "16 kHz / -23 dBFS"),
        ("Bank", "Size / coverage", "5.9 MB / all five folds"),
    ],
    "Channel-matching parameters.",
    font_size=8.5,
)

heading("Feature extraction mathematics", 2)
body(
    "The three detector features differ in locality and in the amount of pretrained "
    "knowledge they contain. eGeMAPS is a compact functionals representation. LFCC "
    "is a frame-level spectral representation. WavLM is a contextual neural "
    "representation. Keeping all three made it possible to separate the effect of "
    "the classifier from the effect of the representation, and it produced a "
    "meaningful handcrafted baseline for the neural model."
)
body(
    "For LFCC, each frame is windowed with a 25 ms Hamming window and a 10 ms hop. "
    "The power spectrum is computed with a 512-point FFT. Thirty linearly spaced "
    "triangular filters cover 0 to 8 kHz. The log filter energies are decorrelated "
    "with a DCT-II, and the first 20 cepstra excluding c0 are retained. First-order "
    "deltas are appended, giving 40 dimensions per frame. c0 is removed because it "
    "is dominated by gain and channel level, which the channel-matching step is "
    "trying to neutralise. The GMM then models the resulting frame distribution."
)
body(
    "For eGeMAPS, openSMILE computes the extended Geneva Minimalistic Acoustic "
    "Parameter Set at the functionals level. The 88 values include pitch, loudness, "
    "jitter, shimmer, harmonics-to-noise ratio, formant frequencies, spectral "
    "slopes, and their lower and upper quartiles. The functionals are computed over "
    "the 4 s segment, so the SVM sees one vector per segment rather than a frame "
    "sequence. This representation is robust and interpretable, but it compresses "
    "fine spectral detail that synthesis artefacts often occupy."
)
body(
    "For WavLM, the waveform is passed to the frozen microsoft/wavlm-base-plus "
    "encoder. The last hidden layer has 768 dimensions per frame. Valid frames are "
    "selected with the attention mask, and the segment vector is the concatenation "
    "of the mean and standard deviation over those frames, giving 1,536 dimensions. "
    "The encoder is not fine-tuned. Freezing it prevents the small labelled corpus "
    "from destroying the pretrained representation and keeps the ONNX graph "
    "deterministic. The table below lists the dimensions, pooling, and "
    "normalisation for each representation."
)
add_table(
    ["Representation", "Unit", "Dimensions", "Pooling / normalisation"],
    [
        ("eGeMAPS v02", "Segment", "88", "Functionals over the 4 s window"),
        ("LFCC + delta", "Frame", "40", "Per-frame; c0 removed; no cepstral mean subtraction"),
        ("WavLM last layer", "Frame", "768", "Attention-mask mean and standard deviation"),
        ("WavLM segment vector", "Segment", "1,536", "Concatenated mean and standard deviation"),
        ("Detector scaler", "Segment", "1,536", "StandardScaler fitted on training folds only"),
    ],
    "Feature dimensions and normalisation.",
    font_size=8.5,
)
body(
    "Scaling is fitted inside each training fold, never on the full corpus. This is "
    "a small detail with a large effect: fitting the scaler on all segments would "
    "leak the test distribution into training and would make the reported EER "
    "optimistic. The same rule applies to the GMM frame sample and to the SVM. The "
    "final deployment bundle is refitted on all matched segments after evaluation, "
    "but its training score is not reported as a performance estimate."
)

heading("Classifier formulations", 2)
body(
    "The SVM solves the standard soft-margin problem with an RBF kernel. For "
    "features x_i and labels y_i in {-1, +1}, the decision function is "
    "f(x) = sum_i alpha_i y_i K(x_i, x) + b, with K(x_i, x) = exp(-gamma ||x_i - "
    "x||^2). The implementation uses C=1, gamma=scale, and balanced class weights. "
    "The score is the signed distance from the separating surface; a positive score "
    "means spoof. The SVM is a strong baseline on eGeMAPS because the functionals "
    "are low-dimensional and the RBF kernel can model smooth non-linear boundaries."
)
body(
    "The GMM models each class with a diagonal-covariance mixture. For class c with "
    "K components, the log-likelihood of a frame x is log p_c(x) = log sum_k "
    "pi_ck N(x; mu_ck, sigma_ck^2). The score is the mean over frames of log "
    "p_spoof(x) - log p_bonafide(x). Eight components, regularisation 1e-3, up to "
    "200,000 frames per class, and 200 EM iterations were used. Frames are sampled "
    "deterministically from a shuffled order so that a rerun produces the same "
    "mixture. The GMM is attractive because it models the frame distribution "
    "directly, but it assumes conditional independence across cepstra, which limits "
    "its accuracy on channel-matched data."
)
body(
    "The WavLM head is L2-regularised logistic regression. For a segment vector z, "
    "the spoof probability before calibration is p(z) = 1 / (1 + exp(-(w^T z + b))). "
    "The implementation uses C=1, the lbfgs solver, 2,000 iterations, and balanced "
    "class weights. The decision score is w^T z + b. Because the feature vector is "
    "1,536-dimensional and the training set contains about 11,000 segments per "
    "fold, regularisation is essential. The linear head also keeps the ONNX graph "
    "small relative to the encoder and makes the contribution of each dimension "
    "auditable."
)
body(
    "Platt scaling fits a one-dimensional logistic map from the decision score s to "
    "a probability p = 1 / (1 + exp(-(a s + b))). The parameters a=0.783 and b=2.194 "
    "were fitted on 28,356 out-of-fold scores pooled from the speaker-disjoint and "
    "LOGO evaluations. The map is monotonic, so it does not change the ranking or "
    "the EER; it changes the interpretation of the score. The calibrated "
    "probability is a posterior under the corpus class balance, which was about 29% "
    "spoof. It is not a universal prior and should be adjusted if the deployment "
    "base rate differs."
)

heading("Metric definitions", 2)
body(
    "All detector metrics are computed from scores and binary labels. Let H be the "
    "set of human segments and S the set of spoof segments. At threshold t, the "
    "false-accept rate is FAR(t) = |{h in H : score(h) >= t}| / |H| and the "
    "false-reject rate is FRR(t) = |{s in S : score(s) < t}| / |S|. The EER is the "
    "value at which FAR and FRR cross, obtained by linear interpolation between "
    "adjacent operating points. AUC is the Mann-Whitney statistic with ties counted "
    "as half. The table below lists the formulas and the role of each metric."
)
add_table(
    ["Metric", "Definition", "Role"],
    [
        ("FAR(t)", "Human segments at or above t / all human segments", "False-accusation cost"),
        ("FRR(t)", "Spoof segments below t / all spoof segments", "Missed-detection cost"),
        ("EER", "Threshold where FAR = FRR, interpolated", "Threshold-free summary"),
        ("AUC", "Probability a random spoof outranks a random human", "Ranking quality"),
        ("min-DCF", "min_t [c_miss p_t FRR(t) + c_fa (1-p_t) FAR(t)] / normaliser", "Cost-sensitive summary"),
        ("Cluster bootstrap", "Resample speakers, keep all their segments", "95% interval"),
        ("Recording EER", "EER of mean segment score per recording", "Aggregation check"),
    ],
    "Detector metrics.",
    font_size=8.5,
)
body(
    "The minimum detection cost uses p_target=0.05, c_miss=1, and c_fa=10. The "
    "normaliser is min(c_miss p_target, c_fa (1 - p_target)), which makes the cost "
    "dimensionless and comparable across corpora. The choice of p_target reflects "
    "a screening setting in which synthetic submissions are expected to be rare. It "
    "is not a claim about the real prevalence of synthetic student speech. The "
    "cost parameters are stored in configs/eval.yaml so a reader can recompute "
    "min-DCF under a different operating assumption."
)

heading("Bootstrap and confidence-interval procedure", 2)
body(
    "The cluster bootstrap is implemented as follows. Speakers, not segments, are "
    "sampled with replacement. Every segment belonging to a sampled speaker is "
    "included, and the EER is recomputed on the resampled pool. The process is "
    "repeated 1,000 times for the main reports and 400 times for the per-generator "
    "summaries. The 2.5th and 97.5th percentiles of the resampled EER form the 95% "
    "interval. The procedure is shown below."
)
listing(
    """INPUT: scores with speaker_id, label, score; B resamples
1. groups = unique(speaker_id)
2. for b in 1..B:
3.     sample groups with replacement
4.     pool all segments of the sampled groups
5.     if pool lacks human or spoof: skip
6.     eer_b = interpolated_eer(pool)
7. return percentile(eer_b, 2.5), percentile(eer_b, 97.5)"""
)
body(
    "The bootstrap captures speaker-level variability but not generator-level "
    "variability. A new TTS family is a different kind of uncertainty, and the "
    "LOGO protocol addresses it by holding out a family rather than resampling "
    "speakers. The two intervals answer different questions and should not be "
    "pooled. The per-generator intervals are wider partly because each held-out "
    "family contributes only five folds and partly because the Piper class has only "
    "600 segments."
)

heading("Content assessment procedure", 2)
body(
    "Content assessment is a deterministic pipeline with one learned component, the "
    "sentence encoder. The procedure splits both texts into sentence-like units, "
    "embeds each unit, computes a coverage matrix, reduces it to coverage and "
    "relevance, maps the semantic similarity to a score, matches key terms, and "
    "combines the two parts. The steps are listed below. The encoder is "
    "all-MiniLM-L6-v2 with 384-dimensional outputs and L2 normalisation."
)
listing(
    """INPUT: response text R, model answer A, key terms K
1. units_R = split_sentences(R, max_words=80)
2. units_A = split_sentences(A, max_words=80)
3. E_R = normalize(encode(units_R)); E_A = normalize(encode(units_A))
4. C[i,j] = cosine(E_A[i], E_R[j])
5. coverage = mean_i max_j C[i,j]
6. relevance = mean_j max_i C[i,j]
7. semantic = 0.7 * coverage + 0.3 * relevance
8. semantic_score = clip((semantic - 0.20) / 0.50, 0, 1) * 100
9. key_score = found(K, R) / len(K) * 100
10. content = 0.7 * semantic_score + 0.3 * key_score"""
)
body(
    "Key-term matching normalises both the term list and the transcript. Terms may "
    "contain aliases separated by a vertical bar, for example "
    "\"synthetic speech|cloned speech|AI-generated speech\". Text is case-folded, "
    "punctuation is replaced by spaces, whitespace is collapsed, and each alias is "
    "matched with word boundaries. A term is counted once even if it appears "
    "several times. The table below lists the normalisation rules and their "
    "purpose."
)
add_table(
    ["Step", "Rule", "Purpose"],
    [
        ("Case folding", "Lowercase both text and aliases", "Avoid case mismatches"),
        ("Punctuation", "Replace with spaces", "Keep word boundaries"),
        ("Whitespace", "Collapse runs and trim", "Stable matching"),
        ("Aliases", "Split on vertical bar", "Accept paraphrases"),
        ("Matching", "Word-boundary search", "Avoid substring matches"),
        ("Counting", "Unique terms, not occurrences", "Coverage is term coverage"),
        ("Missing terms", "Reported explicitly", "Actionable feedback"),
    ],
    "Key-term normalisation rules.",
    font_size=8.5,
)
body(
    "If no model answer is supplied, the content criterion is omitted and the "
    "remaining weights are renormalised. This is preferable to assigning a neutral "
    "content score, because a neutral score would silently change the meaning of "
    "the total. The dashboard marks the content section as not assessed and the "
    "report records that decision. If a model answer is supplied but the response "
    "is empty, the content score is zero and the reason is recorded."
)

heading("Worked rubric calculation", 2)
body(
    "The rubric is linear once the criterion scores are known. The table below "
    "shows a worked example with hypothetical criterion scores. The example is "
    "included to make the weighting explicit; it is not a result from the corpus. "
    "The weighted total is the sum of weight times criterion score, and the "
    "recommendations are selected from the criteria that fall below their bands."
)
add_table(
    ["Criterion", "Weight", "Example score", "Contribution"],
    [
        ("Content", "0.30", "82", "24.60"),
        ("Fluency", "0.30", "74", "22.20"),
        ("Pace", "0.15", "100", "15.00"),
        ("Vocal stability", "0.15", "68", "10.20"),
        ("Loudness", "0.10", "90", "9.00"),
        ("Total", "1.00", "", "81.00"),
    ],
    "Worked rubric calculation.",
    font_size=8.5,
)
body(
    "The example illustrates why the weights matter. A response with perfect pace "
    "and good loudness can still score in the low 80s if fluency and vocal "
    "stability are mediocre. The rubric is formative: it is designed to point to "
    "the weakest criterion, not to produce a precise grade. The recommendations "
    "therefore name the metric and suggest a concrete change, such as reducing "
    "pause ratio or increasing loudness variation, rather than restating the score."
)

heading("Report object and export schema", 2)
body(
    "The report builder produces one dictionary with a stable top-level schema. "
    "JSON is the machine-readable form, HTML is the self-contained human-readable "
    "form, and PDF is the printable form. The HTML file embeds charts as base64 "
    "images so it can be moved without the report directory. The PDF is generated "
    "from the same data with fpdf2. The table below lists the top-level keys and "
    "their contents."
)
add_table(
    ["Key", "Contents"],
    [
        ("meta", "Timestamp, recording duration, sample rate, model identifier"),
        ("evaluation", "Overall score, criterion scores, weights, recommendations"),
        ("acoustic", "Pitch, energy, MFCC, input quality, vocal stability"),
        ("speech", "Words per minute, pauses, fillers, repetitions, transcript summary"),
        ("transcript", "Segment text and word timestamps"),
        ("fluency", "Rule score, model level, probability, gate decision"),
        ("content", "Coverage, relevance, semantic score, key terms, final score"),
        ("spoof", "Decision, calibrated probability, threshold, window scores, quality"),
        ("charts", "Pitch, loudness, MFCC, pause timeline, criteria"),
    ],
    "Report object schema.",
    font_size=8.5,
)
body(
    "The schema is versioned implicitly by the code that writes it. A report from an "
    "older run may lack a newer key; the renderers use defensive defaults and mark "
    "missing sections rather than failing. This matters for the dashboard's report "
    "tab, which can render a report produced in an earlier session. The JSON file "
    "is the source of truth; HTML and PDF are derived artefacts and are never "
    "parsed back into the application."
)

heading("Model registry archive layout", 2)
body(
    "The registry stores each imported detector in its own directory under "
    "models/imported/<name>/. A model is a single ONNX graph plus a metadata JSON. "
    "The directory layout is shown below. The metadata records the feature type, "
    "threshold, score scale, sample rate, opset, SHA-256, and creation time. The "
    "registry never stores joblib or pickle files, because unpickling arbitrary "
    "code would defeat the import validation."
)
listing(
    """models/imported/<name>/
  model.onnx          single graph, input_values -> score
  metadata.json       feature, threshold, scale, sample_rate, opset, sha256
  card.json           display name, description, source, created_at
  default.json        optional pointer used at startup
  registry.json       index of installed models and active default"""
)
body(
    "Import is transactional. The archive is extracted into a temporary directory, "
    "validated, and only then moved into the registry. If any check fails, the "
    "temporary directory is removed and the current model remains active. The "
    "checks cover archive safety, graph structure, metadata completeness, opset "
    "support, a CPU smoke test, and a finite score. The SHA-256 is computed over "
    "the ONNX bytes and recorded in metadata so that a later audit can detect a "
    "swapped file."
)

heading("Determinism and random seeds", 2)
body(
    "Reproducibility depends on more than a single seed. The fold assignment is "
    "deterministic given the speaker list and seed 1337. The GMM frame sample is "
    "drawn from a shuffled order with a fixed random state. Synthetic generation "
    "is seeded per speaker and per condition. The frozen encoders are deterministic "
    "in evaluation mode. The only intentionally stochastic component is the "
    "bootstrap, which uses its own seed and is reported with the number of "
    "resamples. The table below lists the controls."
)
add_table(
    ["Component", "Control", "Effect"],
    [
        ("Speaker folds", "Seed 1337, shuffle speakers once", "Same fold membership"),
        ("GMM frame sample", "Fixed random state, shuffled frame order", "Same mixtures"),
        ("XTTS generation", "Per-speaker seed", "Same reference and chunks"),
        ("Channel matching", "Seeded bitrate, SNR, and noise choice", "Same matched audio"),
        ("Bootstrap", "Seeded resampling, 1,000 or 400 draws", "Same intervals"),
        ("ONNX export", "Fixed opset 17, eval mode", "Same graph and parity check"),
    ],
    "Determinism controls.",
    font_size=8.5,
)
body(
    "Two sources of non-determinism remain. First, different CPU instruction sets "
    "can change floating-point rounding in the last digits, which may move a score "
    "across a threshold in rare cases. Second, model downloads are pinned by name "
    "but not by a local checksum in the current repository; a future version of a "
    "public checkpoint could change the features. The ONNX parity check catches "
    "gross changes but not a silent checkpoint update. Pinning checksums is "
    "recommended for a production deployment and is [[PLACEHOLDER]] in this "
    "repository."
)

heading("Batch-level corpus composition", 2)
body(
    "The two batches differ in size and in recording style. The table below "
    "compares them after excluding the two unassigned camera files. AUDIO1 "
    "contributes 62 assigned recordings from 45 speakers and 4.72 h; AUDIO2 "
    "contributes 43 recordings from 22 speakers and 2.54 h. The 22 speakers include "
    "21 new students and the one returning student. AUDIO1 has a longer mean and "
    "median recording duration, while AUDIO2 is more compact. Both batches contain "
    "one 44.1 kHz file; the rest are 48 kHz. The human segment counts are 6,262 for "
    "AUDIO1 and 3,743 for AUDIO2."
)
add_table(
    ["Batch", "Assigned recordings", "Assigned speakers", "Hours", "Mean duration s", "Median duration s", "Human segments", "44.1 kHz files"],
    [
        ("AUDIO1", "62", "45", "4.72", "274.3", "276.2", "6,262", "1"),
        ("AUDIO2", "43", "22", "2.54", "212.8", "205.6", "3,743", "1"),
        ("Combined", "105", "66", "7.26", "249.1", "222.5", "10,005", "2"),
    ],
    "Batch-level corpus composition after exclusions.",
    font_size=7.5,
)
body(
    "The combined row counts 105 recordings rather than 107 because the two "
    "unassigned camera files are excluded. Their combined duration is 0.13 h, which "
    "is why the assigned total is 7.26 h and the raw total is 7.39 h. The mean and "
    "median in the combined row are computed over assigned recordings only. This "
    "distinction matters when a reader tries to reconcile the corpus table with the "
    "manifest: the manifest contains 107 rows, but only 105 enter the evaluation."
)
body(
    "The batch difference is a potential confound for any comparison between old "
    "and new recordings. AUDIO1 is larger, has more speakers, and contains longer "
    "recordings; AUDIO2 is smaller and more recent. The descriptive per-batch "
    "results in the Results section should therefore be read as a comparison of two "
    "non-equivalent samples, not as a controlled batch effect. A controlled design "
    "would hold the speaking task, the device, and the room constant across batches, "
    "which was not possible in this corpus."
)

heading("Configuration and environment controls", 2)
body(
    "The application is configured through YAML files and two environment "
    "variables. The environment variables are resolved before any YAML path is "
    "read, so the same checkout can run on a developer host and inside a container "
    "without editing configuration. The table below lists the controls and their "
    "roles. All paths are resolved against the project root unless they are "
    "absolute."
)
add_table(
    ["Control", "Scope", "Purpose"],
    [
        ("DIPLOMA_ROOT", "Environment", "Project root; defaults to the repository directory"),
        ("DIPLOMA_DATA_DIR", "Environment", "Raw corpus directory; defaults to DATASET"),
        ("configs/paths.yaml", "YAML", "Manifest, processed, synthetic, model, and report directories"),
        ("configs/dataset.yaml", "YAML", "Sample rate, VAD, segment length, synthetic generation"),
        ("configs/speakers.yaml", "YAML", "Aliases, consent defaults, unassigned recordings"),
        ("configs/eval.yaml", "YAML", "Fold count, seed, metrics, bootstrap, cost parameters"),
        ("configs/rubric.yaml", "YAML", "Criterion weights, bands, gate, recommendations"),
        ("configs/content.yaml", "YAML", "Encoder, similarity range, weights, task presets"),
    ],
    "Configuration and environment controls.",
    font_size=8.5,
)
body(
    "Configuration is validated at load time. A missing YAML file falls back to the "
    "defaults embedded in the code, but a malformed value raises an error rather "
    "than silently changing behaviour. Paths that do not exist are created only for "
    "writable output directories; the raw corpus directory is never created "
    "implicitly. This prevents a typo in DIPLOMA_DATA_DIR from producing an empty "
    "dataset and a misleading zero-segment run."
)
body(
    "The rubric and content configurations are intentionally separate. The rubric "
    "controls how acoustic and speech measures become a score; the content "
    "configuration controls how a transcript is compared with a model answer. "
    "Separating them lets an instructor change the content task without touching "
    "the speaking criteria, and it lets a developer recalibrate the rubric without "
    "invalidating the content presets. Both files are small, human-readable, and "
    "version-controlled."
)

heading("Test inventory", 2)
body(
    "The test suite contains 96 tests across 25 files. The table below gives the "
    "count per file. The counts were obtained with pytest --collect-only and are "
    "stable for the reported commit. The suite is intentionally weighted toward "
    "evaluation, inventory, preprocessing, and the rubric, because those are the "
    "components where a silent error would change a reported number."
)
add_table(
    ["Test file", "Tests", "Primary scope"],
    [
        ("test_acoustic.py", "5", "Pitch, energy, MFCC, jitter, shimmer"),
        ("test_asr.py", "2", "Transcript wrapper and word timestamps"),
        ("test_audit.py", "2", "Manifest audit and leakage checks"),
        ("test_batches.py", "1", "Per-batch metric mapping"),
        ("test_channel.py", "4", "AAC round-trip, noise mixing, bank construction"),
        ("test_content.py", "5", "Coverage, relevance, key terms, presets"),
        ("test_dashboard.py", "3", "Handlers, Blocks construction, model tab"),
        ("test_eval.py", "11", "EER, AUC, min-DCF, bootstrap, splits"),
        ("test_features.py", "4", "eGeMAPS and LFCC shapes and offsets"),
        ("test_fluency.py", "3", "Feature vector, class order, bins"),
        ("test_inference.py", "5", "Joblib and ONNX predictors, calibration"),
        ("test_inventory.py", "13", "Speaker parsing, takes, aliases, hashes"),
        ("test_manifest.py", "2", "Recording IDs, folds, consent"),
        ("test_model_registry.py", "4", "Import, validation, activation, deletion"),
        ("test_models.py", "3", "SVM, GMM, linear separability"),
        ("test_pipeline.py", "3", "End-to-end analysis with fake ASR"),
        ("test_preprocess.py", "4", "Normalisation, VAD, segmentation"),
        ("test_report.py", "2", "JSON, HTML, PDF content"),
        ("test_rubric.py", "7", "Criteria, weights, content, gate"),
        ("test_run_linear.py", "1", "Linear model end-to-end"),
        ("test_slice.py", "4", "Slice caps and manifest audits"),
        ("test_speakers.py", "2", "Alias and consent registry"),
        ("test_speech.py", "3", "Pauses, fillers, repetitions"),
        ("test_summary.py", "1", "Cross-report summary"),
        ("test_wavlm.py", "2", "Pooling and feature names"),
        ("Total", "96", ""),
    ],
    "Test inventory by file.",
    font_size=8,
)

heading("Failure-mode matrix", 2)
body(
    "The system is designed to fail visibly rather than silently. The table below "
    "lists the common failure modes, how they are detected, and what the user sees. "
    "The distinction between a recoverable fallback and a hard error is deliberate: "
    "a missing fluency model should not prevent acoustic feedback, but an invalid "
    "detector should not be activated just because the dashboard is open."
)
add_table(
    ["Failure", "Detection", "Response"],
    [
        ("Detector file missing", "Registry and path check at startup", "Fall back to joblib or mark authenticity unavailable"),
        ("Unsupported ONNX opset", "ONNX Runtime session creation", "Reject import; keep current model"),
        ("Corrupt or unsafe archive", "Member, path, symlink, and checksum checks", "Reject import; delete temporary directory"),
        ("Undecodable audio", "ffmpeg and soundfile probe", "User-facing error; no partial analysis"),
        ("ASR failure", "Exception or empty transcript", "Acoustic and authenticity still run; text feedback marked unavailable"),
        ("No sentence punctuation", "Unit splitter fallback", "Split at 80-word boundaries"),
        ("No model answer", "Content input check", "Skip content; renormalise rubric weights"),
        ("Low fluency confidence", "Maximum class probability below 0.55", "Use rule-based fluency score"),
        ("Detector unavailable", "Active model is None", "Show disclaimer; do not guess"),
        ("Report render failure", "Exception in JSON, HTML, or PDF", "Return the error; keep the analysis object"),
    ],
    "Failure-mode matrix.",
    font_size=8,
)
body(
    "Two failure modes deserve extra attention. First, an unsupported opset is not "
    "the same as a corrupt graph: a valid model exported with a newer opset may be "
    "rejected because the runtime cannot execute it. The error message should say "
    "so, rather than implying that the model is malicious. Second, an ASR failure "
    "does not invalidate the authenticity decision, because the detector operates on "
    "the waveform. Coupling the two would make the system less useful in exactly the "
    "noisy conditions where an authenticity check is most valuable."
)

heading("Operational checklist", 2)
body(
    "Before a session, the operator should confirm that the CPU image is running, "
    "the default detector is present and validated, the ONNX runtime can create a "
    "session, the ASR model is cached locally, and the dashboard responds on the "
    "published port. The check is intentionally short: a missing model or a "
    "network-dependent download will be obvious immediately, while a subtle "
    "calibration drift will not. The latter is a maintenance issue, not a "
    "pre-session check."
)
body(
    "During a session, the operator should upload or record one response at a time, "
    "confirm that the transcript is plausible, and treat the authenticity panel as "
    "advisory. If the detector is unavailable, the feedback tab still works. If the "
    "content task has no model answer, the content section should be left empty "
    "rather than filled with a generic answer. If the audio is clipped or mostly "
    "silent, the input-quality panel should be checked before interpreting any "
    "score."
)
body(
    "After a session, the operator should export the JSON report if the result will "
    "be discussed with the student, avoid retaining raw audio longer than the "
    "institution allows, and record any model switch in the session notes. The "
    "report is self-contained for HTML but the PDF and JSON are separate files. A "
    "model imported during a session is active only for that session unless it is "
    "explicitly set as the default."
)

heading("Dashboard state model", 2)
body(
    "The dashboard keeps a small amount of state so that the report tab can render "
    "the last analysis without re-running it. The table below lists the state and "
    "its lifetime. Session state is held in memory and disappears when the process "
    "restarts. Persistent state is limited to the model registry and the optional "
    "default pointer. No raw audio is written to the registry, and no transcript is "
    "stored outside the report object."
)
add_table(
    ["State", "Lifetime", "Purpose"],
    [
        ("Active detector", "Session", "ONNX predictor used for the next analysis"),
        ("Default detector pointer", "Persistent", "Model loaded at startup"),
        ("Last analysis object", "Session", "Source for JSON, HTML, and PDF export"),
        ("Generated report files", "Session or temporary", "Downloadable artefacts"),
        ("Content preset fields", "Session", "Model answer and key terms for the current task"),
        ("Model registry index", "Persistent", "Installed models and metadata"),
        ("Imported model directory", "Persistent", "ONNX graph, metadata, and card"),
    ],
    "Dashboard state and lifetime.",
    font_size=8.5,
)
body(
    "The state model has two consequences. First, switching the active model does "
    "not rewrite past reports; a report records the model identifier that produced "
    "it. Second, deleting an imported model does not delete reports that already "
    "refer to it, but it does remove the model from future sessions. This is the "
    "right behaviour for an audit trail: the evidence should remain readable even "
    "after the model is retired."
)

heading("Model card", 2)
body(
    "The table below is a compact model card for the deployed detector. It is "
    "written for a reader who needs to know what the model does, what it was "
    "trained on, and what it must not be used for. The card is not a substitute for "
    "the evaluation section; it is a summary that can travel with the ONNX file."
)
add_table(
    ["Field", "Value"],
    [
        ("Name", "WavLM-base-plus mean/std + logistic detector"),
        ("Version", "spoof_bundle.onnx, opset 17"),
        ("Input", "16 kHz mono waveform, float32, 4 s window"),
        ("Output", "Decision score; calibrated spoof probability"),
        ("Encoder", "microsoft/wavlm-base-plus, frozen"),
        ("Head", "StandardScaler + L2 logistic regression, C=1"),
        ("Training data", "10,005 human and 4,173 synthetic matched segments"),
        ("Generators", "XTTS-v2 and Piper"),
        ("Calibration", "Platt scaling on 28,356 out-of-fold scores"),
        ("Intended use", "Advisory screening and research"),
        ("Not intended for", "Automatic accusation, grading, or discipline"),
        ("Licence", "[[PLACEHOLDER]]"),
    ],
    "Model card for the deployed detector.",
    font_size=8.5,
)
body(
    "The model card makes the scope explicit. The detector was trained on student "
    "speech from one corpus and on two open synthesis families. It has not been "
    "validated on commercial systems, other languages, or telephone-band audio. The "
    "calibrated probability is tied to the corpus prior. Any use outside the "
    "intended scope requires a new evaluation and a new calibration."
)

heading("Report format comparison", 2)
body(
    "The three report formats serve different purposes. JSON is the complete "
    "machine-readable object; HTML is the self-contained human-readable view; PDF is "
    "the printable view. The table below compares them. The HTML file embeds charts "
    "as base64, so it can be emailed without a folder of images. The PDF is "
    "generated from the same data but is not a pixel-perfect copy of the HTML."
)
add_table(
    ["Format", "Contents", "Portability", "Typical use"],
    [
        ("JSON", "All fields, including per-window scores and transcript", "Text file; requires a parser", "Audit, downstream analysis"),
        ("HTML", "Rendered sections, tables, and embedded charts", "Single self-contained file", "Review with a student or instructor"),
        ("PDF", "Rendered sections, tables, and embedded charts", "Single printable file", "Archiving and printing"),
    ],
    "Report format comparison.",
    font_size=8.5,
)
body(
    "The JSON report is the source of truth. HTML and PDF are rendered from it and "
    "are never parsed back into the application. This avoids a class of bugs in "
    "which a rendered file becomes the only copy of a result. It also means that a "
    "change to the renderer does not change the underlying numbers."
)

heading("Threats to validity", 2)
body(
    "Construct validity. The detector is trained to separate human student speech "
    "from XTTS and Piper synthesis. That label is a proxy for the real construct, "
    "which is whether a submission was produced without the student's own voice. A "
    "detector can learn a generator artefact that is irrelevant to the construct, "
    "and it can miss a synthetic system that does not share that artefact. The "
    "LOGO protocol and the channel-matching ablation reduce this threat but do not "
    "eliminate it. The per-generator results show that the detector's accuracy "
    "depends strongly on the family, which is direct evidence that the construct "
    "is not fully captured."
)
body(
    "Internal validity. The main threats are leakage and confounding. Leakage is "
    "controlled by grouping clones with their source speaker and by fitting all "
    "scalers inside the training fold. Confounding is reduced by matching the "
    "channel, the content, and the language. Residual confounding remains: XTTS "
    "clones are generated from a single 15 s reference and may contain "
    "reference-specific artefacts; Piper voices are generic and may be easier for "
    "reasons unrelated to synthesis quality. The clean-versus-matched ablation "
    "shows that channel matching changes the handcrafted results, which confirms "
    "that channel is a real confound rather than a theoretical concern."
)
body(
    "External validity. The corpus contains 66 speakers from two batches at one "
    "institution, recorded on consumer devices in uncontrolled rooms. The results "
    "may not transfer to other accents, languages, microphones, or compression "
    "pipelines. The synthetic families are two open systems; commercial systems "
    "may be different. The per-batch descriptive split suggests that the newer "
    "batch is only slightly harder, but it is not a held-out batch protocol. A "
    "deployment should be preceded by a local evaluation on the target population "
    "and the target recording workflow."
)
body(
    "Statistical validity. The segment-level sample is large, but the effective "
    "sample size is closer to the number of speakers than to the number of "
    "segments. The cluster bootstrap addresses this, and the intervals are wide for "
    "the handcrafted models. The per-generator intervals are wider still because "
    "each generator contributes only five folds. The EER is a threshold-free "
    "summary but it is not a cost-weighted decision, and the min-DCF uses an "
    "assumed prior. Multiple comparisons were not corrected because the comparison "
    "was planned and descriptive. A confirmatory study should prespecify one "
    "primary metric and one operating threshold."
)

document.add_page_break()

heading("Results", 1)
heading("Corpus and segment statistics", 2)
body(
    "The combined corpus contained 107 recordings from 66 speakers and 7.39 h. "
    "AUDIO1 contributed 64 recordings from 45 assigned speakers; AUDIO2 contributed "
    "43 recordings from 21 new speakers and one shared speaker. Preprocessing "
    "produced 10,202 segments. After excluding 197 segments from the two "
    "unassigned recordings, 10,005 human segments entered cross-validation. "
    "Transcription produced 105 English transcripts, none empty. The matched slice "
    "contained 14,178 segments: 10,005 human, 3,573 XTTS, and 600 Piper. The clean "
    "slice contained 14,196. The table below summarises the corpus."
)
add_table(
    ["Batch", "Recordings", "Assigned speakers", "Duration (h)"],
    [
        ("AUDIO1 (old batch)", "64", "45 (+2 unassigned)", "4.85"),
        ("AUDIO2 (new batch)", "43", "22 (21 new + 1 shared)", "2.54"),
        ("Combined", "107", "66 (+2 unassigned)", "7.39"),
    ],
    "Corpus composition.",
)
body(
    "Manifest audits passed on both slices: no duplicate segment identifiers, no "
    "group spanning folds, no label or path errors, and no clone/source fold "
    "mismatches. The two unassigned camera files remained split=exclude and "
    "fold=-1. The overlapping speaker's old and new recordings stayed in fold 3. "
    "These checks are important because the clones inherit the source speaker's "
    "group and fold."
)

heading("Detector performance", 2)
body(
    "The table below reports segment-level EER on the matched corpus. WavLM+linear "
    "achieved 0.65% (95% CI 0.23-1.05) under speaker-disjoint cross-validation and "
    "2.95% (1.99-4.10) under LOGO. LFCC+GMM achieved 6.35% (3.44-11.00) and 18.72% "
    "(14.70-23.11); eGeMAPS+SVM achieved 11.73% (9.07-15.15) and 36.28% "
    "(32.04-40.41). WavLM lowered segment EER by roughly one order of magnitude "
    "relative to the best handcrafted baseline under LOGO. The confidence intervals "
    "are wide for the handcrafted models because the resampling unit is the speaker, "
    "not the segment."
)
add_table(
    ["Model", "Speaker CV EER, % (95% CI)", "LOGO EER, % (95% CI)"],
    [
        ("WavLM + linear", "0.65 (0.23-1.05)", "2.95 (1.99-4.10)"),
        ("LFCC + GMM", "6.35 (3.44-11.00)", "18.72 (14.70-23.11)"),
        ("eGeMAPS + SVM", "11.73 (9.07-15.15)", "36.28 (32.04-40.41)"),
    ],
    "Segment-level EER on the matched corpus.",
)
body(
    "Recording-level EER was 0.00% for WavLM in both protocols, 9.52% and 12.38% "
    "for GMM, and 8.57% and 25.40% for SVM. The recording-level comparison used "
    "105 human recordings and 126 spoof recordings. The zero WavLM estimate is "
    "based on a small number of recordings and should be read with its interval; "
    "the segment-level estimate is the more conservative summary. Figures 1 and 2 "
    "show the DET curves for WavLM."
)
add_figure(
    REPORTS / "eval_corpus_matched_wavlm_linear_speaker_cv/det.png",
    "DET curve for WavLM+linear under speaker-disjoint cross-validation on the matched corpus.",
)
add_figure(
    REPORTS / "eval_corpus_matched_wavlm_linear_logo/det.png",
    "DET curve for WavLM+linear under leave-one-generator-out evaluation on the matched corpus.",
)

heading("Score separation and threshold behaviour", 2)
body(
    "The pooled EER summarises one operating point. The score distributions show "
    "how far the classes are separated and how the error trade-off changes with the "
    "threshold. The table below reports quantiles of the WavLM decision score for "
    "human, XTTS, and Piper segments under both protocols. Human scores are "
    "negative in both protocols. XTTS scores are positive in speaker CV and shift "
    "downward under LOGO, which is the expected cost of holding out the generator "
    "family. Piper scores remain clearly positive in both protocols."
)
add_table(
    ["Class", "Protocol", "p1", "p5", "p25", "p50", "p75", "p95", "p99"],
    [
        ("Human", "Speaker CV", "-20.73", "-18.10", "-14.27", "-11.67", "-9.05", "-4.99", "-1.73"),
        ("XTTS", "Speaker CV", "0.91", "6.19", "13.43", "17.24", "20.48", "24.42", "27.24"),
        ("Piper", "Speaker CV", "9.74", "13.51", "16.99", "19.82", "22.49", "25.87", "27.59"),
        ("Human", "LOGO", "-14.61", "-13.20", "-11.25", "-9.88", "-8.53", "-6.42", "-4.52"),
        ("XTTS", "LOGO", "-8.78", "-4.96", "0.43", "3.50", "6.45", "10.66", "13.57"),
        ("Piper", "LOGO", "7.91", "10.85", "14.62", "17.19", "19.79", "23.41", "25.57"),
    ],
    "Quantiles of the WavLM decision score by class and protocol.",
    font_size=8,
)
body(
    "The threshold sweep makes the asymmetry visible. Under speaker CV, a threshold "
    "of 3.69 accepts about 2.0% of spoof segments and rejects about 0.06% of human "
    "segments. Lowering the threshold to 0 raises the human false-accept rate to "
    "0.43% and lowers the spoof false-reject rate to 0.70%. Raising it to 8 removes "
    "human false accepts in this sample but rejects 6.5% of spoof segments. Under "
    "LOGO the same threshold of 3.69 rejects 44.3% of spoof segments while making "
    "no human false accepts; the held-out XTTS family is the source of almost all "
    "of those rejects. The table below lists the sweep. These numbers are "
    "descriptive and depend on the corpus class balance."
)
add_table(
    ["Threshold", "CV FAR %", "CV FRR %", "LOGO FAR %", "LOGO FRR %"],
    [
        ("-5.0", "5.017", "0.120", "1.579", "4.170"),
        ("-2.0", "1.169", "0.335", "0.110", "11.526"),
        ("0.0", "0.430", "0.695", "0.010", "19.099"),
        ("2.0", "0.140", "1.174", "0.000", "31.177"),
        ("3.6907", "0.060", "1.965", "0.000", "44.309"),
        ("5.0", "0.010", "2.971", "0.000", "53.918"),
        ("8.0", "0.000", "6.470", "0.000", "72.897"),
        ("10.0", "0.000", "10.951", "0.000", "80.326"),
    ],
    "False-accept and false-reject rates at selected WavLM thresholds.",
    font_size=8.5,
)
body(
    "Two conclusions follow. First, the detector is conservative at the pooled EER "
    "threshold in LOGO: it makes no human false accepts and rejects a large "
    "fraction of held-out-family spoof segments. Second, the speaker-CV threshold "
    "is close to the middle of the human distribution's upper tail, so small "
    "changes in the threshold produce visible changes in the human false-accept "
    "rate. An application that cannot tolerate false accusations should choose a "
    "higher threshold and accept more missed synthetic submissions; an application "
    "that prioritises detection should choose a lower one. The system exposes the "
    "score and the calibrated probability so that this choice is explicit."
)

heading("Per-fold stability", 2)
body(
    "The main EER is pooled over held-out folds. Tables 15-20 report the fold-level "
    "behaviour for each model and protocol. Fold-level variation is larger than the "
    "pooled confidence interval suggests for the handcrafted models, because one "
    "fold can contain a particularly difficult speaker or voice. WavLM remains "
    "stable in every fold; the handcrafted baselines show larger swings."
)
for model in ("eGeMAPS + SVM", "LFCC + GMM", "WavLM + linear"):
    for protocol in ("Speaker CV", "LOGO"):
        frame = per_fold(REPORT_DIRS[(model, protocol)])
        rows = []
        for item in frame.itertuples(index=False):
            rows.append(
                (
                    item.fold,
                    item.n_train,
                    item.n_test,
                    f"{float(item.eer) * 100:.2f}",
                    f"{float(item.auc):.4f}",
                    f"{float(item.min_dcf):.3f}",
                    item.status,
                )
            )
        add_table(
            ["Fold", "Train", "Test", "EER %", "AUC", "min-DCF", "Status"],
            rows,
            f"Per-fold results: {model}, {protocol}.",
            font_size=8.5,
        )

body(
    "The table below condenses the fold-level results into minima, maxima, means, "
    "and standard deviations. It makes the stability difference explicit. WavLM "
    "varies by less than one percentage point across the five speaker folds under "
    "speaker CV. The handcrafted models vary by several points, and SVM under LOGO "
    "ranges from 1.34% to 43.73%, which shows that a pooled LOGO number alone can "
    "hide a difficult generator-fold combination. The LOGO means are computed over "
    "ten folds because each generator is crossed with the five speaker folds."
)
add_table(
    ["Model", "Protocol", "Min EER %", "Max EER %", "Mean EER %", "SD %"],
    [
        ("WavLM + linear", "Speaker CV", "0.114", "0.767", "0.524", "0.262"),
        ("WavLM + linear", "LOGO", "0.000", "4.304", "1.609", "1.850"),
        ("LFCC + GMM", "Speaker CV", "3.305", "12.155", "5.966", "3.595"),
        ("LFCC + GMM", "LOGO", "0.047", "24.603", "12.515", "10.902"),
        ("eGeMAPS + SVM", "Speaker CV", "8.446", "13.706", "11.037", "2.152"),
        ("eGeMAPS + SVM", "LOGO", "1.340", "43.730", "23.011", "17.653"),
    ],
    "Fold-level EER summary by model and protocol.",
    font_size=8.5,
)

heading("Per-generator and per-batch performance", 2)
body(
    "The table below breaks LOGO performance down by held-out generator. WavLM achieved "
    "3.30% (2.22-4.36) when XTTS was held out and 0.00% when Piper was held out. "
    "GMM achieved 19.90% and 10.00%; SVM achieved 38.96% and 10.17%. The largest "
    "WavLM advantage was on the content- and speaker-matched XTTS attacks, which is "
    "the harder and more relevant condition. Piper voices are generic and easier "
    "for all detectors, but the WavLM estimate still does not overlap the "
    "handcrafted intervals."
)
add_table(
    ["Model", "XTTS held out, % (95% CI)", "Piper held out, % (95% CI)"],
    [
        ("WavLM + linear", "3.30 (2.22-4.36)", "0.00 (0.00-0.00)"),
        ("LFCC + GMM", "19.90 (16.07-23.77)", "10.00 (0.08-19.01)"),
        ("eGeMAPS + SVM", "38.96 (35.63-42.58)", "10.17 (1.38-20.00)"),
    ],
    "Leave-one-generator-out EER by held-out generator.",
)
body(
    "The table below reports the descriptive per-batch WavLM breakdown. Speaker CV EER was "
    "0.52% on AUDIO1 and 0.87% on AUDIO2; LOGO EER was 3.06% and 3.75%. The new "
    "batch was slightly harder, but the difference is small relative to the pooled "
    "confidence intervals. This is a descriptive split, not a held-out batch "
    "protocol; a future study could train on one batch and test on the other."
)
add_table(
    ["Batch", "Speaker CV, %", "LOGO, %"],
    [
        ("AUDIO1 (old)", "0.52", "3.06"),
        ("AUDIO2 (new)", "0.87", "3.75"),
        ("All", "0.65", "2.95"),
    ],
    "Descriptive per-batch EER for WavLM.",
)

heading("Channel ablation", 2)
body(
    "The table below compares clean and channel-matched clones for the handcrafted "
    "baselines. For SVM, speaker CV EER increased from 9.78% to 11.73% and LOGO "
    "from 32.33% to 36.28% after channel matching. For GMM, speaker CV increased "
    "from 2.74% to 6.35%, while LOGO changed from 19.95% to 18.72%; the latter "
    "difference is within the confidence interval. The matched condition is harder "
    "for speaker cross-validation, which is consistent with the removal of a codec "
    "and room-tone shortcut. WavLM was evaluated on the matched corpus only; the "
    "clean WavLM condition is left for future work."
)
add_table(
    ["Model", "Speaker CV clean -> matched, %", "LOGO clean -> matched, %"],
    [
        ("eGeMAPS + SVM", "9.78 -> 11.73", "32.33 -> 36.28"),
        ("LFCC + GMM", "2.74 -> 6.35", "19.95 -> 18.72"),
    ],
    "Clean versus matched EER for the handcrafted baselines.",
)

heading("Calibration and error analysis", 2)
body(
    "The final WavLM bundle was calibrated on 28,356 out-of-fold scores. The "
    "calibrated probability is a posterior under the corpus class balance (about "
    "29% spoof), not a universal prior. The table below reports ten reliability bins. "
    "Expected calibration error was measured as the sample-weighted absolute "
    f"difference between mean confidence and observed spoof fraction; the value was "
    f"{ECE:.4f}. Figure 3 shows the reliability curve."
)
calib_rows = []
for label, count, confidence, observed, gap in CALIB_BINS:
    calib_rows.append((label, count, f"{confidence:.3f}", f"{observed:.3f}", f"{gap:.3f}"))
add_table(
    ["Probability bin", "Segments", "Mean confidence", "Observed spoof", "Absolute gap"],
    calib_rows,
    "Calibration reliability bins for the WavLM detector.",
    font_size=8.5,
)
add_figure(RELIABILITY_FIGURE, "Reliability curve for the calibrated WavLM detector.")
body(
    "The table below reports errors at the pooled EER threshold for the WavLM detector. "
    "The counts separate human false accepts from spoof false rejects and show how "
    "the two generators behave at the same operating point. The EER threshold is "
    "not a deployment threshold; a real deployment would set the threshold from an "
    "application-specific cost or prior."
)
add_table(
    ["Protocol", "Generator", "Human false accepts", "Spoof false rejects", "FRR %"],
    ERRORS,
    "WavLM errors at the pooled EER threshold.",
    font_size=8.5,
)
add_figure(SCORE_HIST, "Detector score distributions for human, XTTS and Piper segments under speaker CV.")
body(
    "The errors are not evenly distributed across speakers or generators. In "
    "speaker CV, the human false accepts come from a small number of segments with "
    "unusually high scores; these are typically short, quiet, or strongly "
    "compressed windows. In LOGO, the XTTS false rejects cluster in the folds "
    "where the held-out clone is most similar to the training voices. Piper is "
    "detected almost perfectly in both protocols because its acoustic signature is "
    "far from human speech and from XTTS. This pattern is consistent with the "
    "interpretation that WavLM captures generator-specific artefacts rather than a "
    "single universal cue for synthetic speech. An unfamiliar generator may "
    "therefore behave more like the XTTS LOGO condition than like Piper."
)
body(
    "The score histogram in the figure below is plotted on a logarithmic density "
    "axis so that the tails remain visible. Human scores form a narrow mode below "
    "zero; synthetic scores form broad modes above zero. The overlap region is "
    "small under speaker CV and larger under LOGO, matching the quantitative "
    "results. The histogram is not a replacement for the EER: it ignores the "
    "class prior and it pools correlated segments. It is included to show the "
    "shape of the separation and to make the threshold discussion concrete."
)
add_figure(PER_FOLD_FIGURE, "Per-fold segment EER for the three detectors under speaker CV and LOGO.")

heading("Speaking feedback and fluency", 2)
body(
    "The fluency head reached 0.704 accuracy and 0.630 macro-F1 under "
    "speaker-grouped five-fold cross-validation, compared with a 0.669 majority "
    "baseline. The training corpus contained 5,000 clips from 250 speakers; the "
    "binned classes contained 3,347 high, 1,203 medium, and 450 low examples. The "
    "0.55 gate means that low-confidence model levels do not reach the score; the "
    "rubric then supplies the fluency criterion. The table below summarises the head."
)
add_table(
    ["Metric", "Value"],
    [
        ("Training clips", "5,000"),
        ("Speakers", "250"),
        ("Class distribution", "high 3,347; medium 1,203; low 450"),
        ("Speaker-grouped 5-fold accuracy", "0.704"),
        ("Macro F1", "0.630"),
        ("Majority baseline", "0.669"),
        ("Confidence gate", "0.55"),
    ],
    "Fluency head cross-validation.",
)
body(
    "The fluency head is a proxy. Speechocean762 contains short read sentences, "
    "whereas the target responses are spontaneous 1-5 min answers. The gate and "
    "the 50/50 blend with the rule-based score limit the influence of the model. A "
    "proper evaluation would require human fluency ratings on the student corpus; "
    "that annotation is [[PLACEHOLDER]]. The suggested-score agreement with "
    "instructor ratings is also [[PLACEHOLDER]]."
)

heading("Content assessment", 2)
body(
    "Content assessment was tested on one new-batch response with an instructor "
    "answer and three key terms. The content score was 90/100: model-answer "
    "coverage 95%, response relevance 95%, semantic score 100/100, and 2 of 3 key "
    "terms found. The overall score was 89/100; the exported report recorded a "
    "content score of 90.0 and an overall of 88.9. The missing term reflected a "
    "paraphrase in the response rather than a missing concept."
)
add_table(
    ["Metric", "Value"],
    [
        ("Content score", "90 / 100"),
        ("Model-answer coverage", "95%"),
        ("Response relevance", "95%"),
        ("Semantic score", "100 / 100"),
        ("Key terms", "2 / 3 found"),
        ("Overall score", "89 / 100"),
        ("Report JSON", "content 90.0; overall 88.9"),
    ],
    "Illustrative content-assessment result.",
)
body(
    "This single case is illustrative, not a validation study. A proper evaluation "
    "would require a task set, instructor model answers, key-term lists, and "
    "multiple responses. Those materials and the number of evaluated responses are "
    "[[PLACEHOLDER]]. The content module is implemented and integrated, but its "
    "score should not be generalized beyond the supplied answer and terms."
)

heading("Dashboard and system verification", 2)
body(
    "The table below summarises functional checks. A 12 s MP3 uploaded through the "
    "dashboard was decoded, transcribed, analysed, and scored (81/100, eight "
    "metric rows), confirming the browser upload path for WAV and MP3. The content "
    "case above was produced through the same API. Both dashboard instances "
    "returned HTTP 200. The ONNX graph had a maximum parity error of 3.1e-5 against "
    "PyTorch and a size of 361 MB. All 96 tests passed in both the CPU-only and "
    "ROCm images."
)
add_table(
    ["Check", "Result"],
    [
        ("MP3 upload", "12 s file; score 81/100; transcript; 8 metric rows"),
        ("Content assessment", "90/100; coverage 95%; terms 2/3; overall 89"),
        ("Calibrated authenticity", "old human 3.8%; new human 0.05%; clones/Piper ~100%"),
        ("ONNX export", "361 MB; opset 17; parity 3.1e-5"),
        ("Dashboard availability", "7860 and 7861 returned HTTP 200"),
        ("Test suite", "96/96 in CPU and ROCm images"),
    ],
    "Functional verification.",
)
body(
    "The storage and runtime profile is summarised below. The ONNX graph dominates "
    "the deployment footprint because it embeds the frozen encoder. The feature "
    "caches and synthetic audio dominate the development footprint but are not "
    "needed at inference. The small joblib bundles make the dashboard usable "
    "immediately after a clone of the repository. Exact wall-clock timings for each "
    "stage depend on the host and are [[PLACEHOLDER]]; the observed bottleneck was "
    "WavLM extraction, followed by XTTS generation."
)
add_table(
    ["Artefact", "Size", "Role"],
    [
        ("Spoof ONNX graph", "361 MB", "Frozen encoder, pooling, scaler, linear head; CPU inference"),
        ("Spoof joblib bundle", "50 KB", "Development fallback and reference head"),
        ("Fluency joblib bundle", "7.5 KB", "87-feature logistic head"),
        ("WavLM/eGeMAPS/LFCC caches", "1.9 GB", "Training and evaluation features; not needed at inference"),
        ("Synthetic audio", "3.1 GB", "XTTS and Piper clean/matched recordings; training only"),
        ("Evaluation reports", "570 MB", "Per-segment scores, DET plots, metrics; audit trail"),
        ("Manifests", "11 MB", "Recording, segment, transcript, and slice tables"),
    ],
    "Storage profile of the reported artefacts.",
    font_size=8.5,
)
body(
    "The dashboard is a functional prototype, not a usability study. The interface "
    "has not been evaluated with students or instructors. A screenshot for the "
    "manuscript is [[PLACEHOLDER]]. A user study measuring comprehension, trust, "
    "and score agreement is [[PLACEHOLDER]]."
)

heading("Per-fold behaviour in detail", 2)
body(
    "The pooled EER hides a consistent pattern across folds. Under speaker-disjoint "
    "cross-validation the WavLM EER was 0.663% in fold 0, 0.654% in fold 1, 0.420% "
    "in fold 2, 0.114% in fold 3, and 0.767% in fold 4. Fold 3 is the easiest and "
    "fold 4 the hardest. The range is small in absolute terms, but it is larger than "
    "the pooled interval because each fold contains only 13 or 14 speakers. Fold 3 "
    "also contains the returning student who appears in both batches, which may "
    "give the training side more within-speaker variation for that group."
)
body(
    "Under LOGO the pattern is different. The five Piper folds all reached 0.00% "
    "EER, while the five XTTS folds ranged from 1.587% to 4.304%. The XTTS maximum "
    "occurred in fold 0 and the minimum in fold 3, the same fold that was easiest "
    "under speaker cross-validation. This consistency suggests that fold 3 contains "
    "voices that are either more distinctive or better represented in the training "
    "pool. Piper is detected perfectly in every fold, which is expected because its "
    "voices are generic and its acoustic signature is far from human speech."
)
body(
    "The handcrafted models show much larger fold swings. eGeMAPS+SVM ranged from "
    "8.446% to 13.706% under speaker CV and from 1.340% to 43.730% under LOGO. The "
    "LOGO minimum occurs when Piper is held out and the maximum when XTTS is held "
    "out, so the apparent instability is mostly the generator effect rather than "
    "speaker sampling. LFCC+GMM ranged from 3.305% to 12.155% under speaker CV and "
    "from 0.047% to 24.603% under LOGO. The GMM is stronger than the SVM on "
    "speaker CV but its advantage shrinks under LOGO, which is the more realistic "
    "test for an unseen generator."
)
body(
    "The fold-level class balance explains part of the variation. Fold 0 has 2,370 "
    "human segments, 785 XTTS segments, and 120 Piper segments; fold 1 has 1,529 "
    "human, 697 XTTS, and 120 Piper; fold 2 has 2,145 human, 673 XTTS, and 120 "
    "Piper; fold 3 has 2,020 human, 756 XTTS, and 120 Piper; fold 4 has 1,941 "
    "human, 662 XTTS, and 120 Piper. Fold 1 has the smallest human class, so its "
    "EER is estimated from fewer human segments even though its speaker count is "
    "the same as folds 2-4."
)
add_table(
    ["Fold", "Human", "XTTS", "Piper", "Total"],
    [
        ("0", "2,370", "785", "120", "3,275"),
        ("1", "1,529", "697", "120", "2,346"),
        ("2", "2,145", "673", "120", "2,938"),
        ("3", "2,020", "756", "120", "2,896"),
        ("4", "1,941", "662", "120", "2,723"),
        ("Total", "10,005", "3,573", "600", "14,178"),
    ],
    "Per-fold class balance in the matched corpus.",
    font_size=8.5,
)
body(
    "The table below reports errors at the pooled EER threshold for each WavLM "
    "fold. The EER threshold differs between speaker CV and LOGO, so the counts are "
    "not directly comparable across protocols. Within a protocol, the table shows "
    "whether a fold's EER comes from human false accepts, spoof false rejects, or "
    "both. In speaker CV the false accepts are concentrated in folds 0 and 4, while "
    "fold 3 has almost none."
)
add_table(
    ["Protocol", "Fold", "Human", "Spoof", "FA", "FR", "FAR %", "FRR %"],
    [
        ("Speaker CV", "0", "2,370", "905", "15", "6", "0.633", "0.663"),
        ("Speaker CV", "1", "1,529", "817", "10", "6", "0.654", "0.734"),
        ("Speaker CV", "2", "2,145", "793", "9", "4", "0.420", "0.504"),
        ("Speaker CV", "3", "2,020", "876", "2", "1", "0.099", "0.114"),
        ("Speaker CV", "4", "1,941", "782", "14", "6", "0.721", "0.767"),
        ("LOGO XTTS", "0", "2,370", "785", "102", "34", "4.304", "4.331"),
        ("LOGO XTTS", "1", "1,529", "697", "52", "24", "3.401", "3.443"),
        ("LOGO XTTS", "2", "2,145", "673", "57", "18", "2.657", "2.675"),
        ("LOGO XTTS", "3", "2,020", "756", "32", "12", "1.584", "1.587"),
        ("LOGO XTTS", "4", "1,941", "662", "79", "27", "4.070", "4.079"),
        ("LOGO Piper", "all", "10,005", "600", "0", "0", "0.000", "0.000"),
    ],
    "Per-fold error composition at each fold's EER threshold.",
    font_size=7.5,
)
body(
    "The LOGO rows show where the held-out-family errors come from. The XTTS false "
    "accepts are more numerous than the false rejects in every fold, which is "
    "consistent with a detector that is conservative on an unfamiliar generator: it "
    "keeps human scores low but lets some XTTS segments through. The Piper rows are "
    "all zero. The speaker-CV false accepts are largest in folds 0 and 4, and fold 3 "
    "has almost none. The counts are small, so a single segment can move the "
    "fold-level rate by several tenths of a percentage point."
)

heading("Per-generator ranking quality", 2)
body(
    "EER is a threshold summary; AUC measures ranking quality independently of the "
    "threshold. The table below reports both along with min-DCF for the LOGO "
    "protocol. WavLM has an AUC of 0.9911 on XTTS and 1.0000 on Piper. GMM has "
    "0.8778 and 0.9723; SVM has 0.6637 and 0.9632. The gap between WavLM and the "
    "handcrafted models is large on XTTS and smaller on Piper, which matches the "
    "EER pattern. The min-DCF column shows the same ordering under the assumed cost "
    "parameters."
)
add_table(
    ["Model", "Held-out generator", "EER %", "AUC", "min-DCF"],
    GENERATOR_AUC,
    "Per-generator LOGO performance.",
    font_size=8.5,
)
add_figure(GENERATOR_BAR, "Pooled EER by generator and model on the matched corpus.")

heading("Per-batch performance and ranking quality", 2)
body(
    "The descriptive per-batch split shows a small and consistent difference. Under "
    "speaker CV, WavLM EER was 0.52% on AUDIO1 and 0.87% on AUDIO2; AUC was 0.9998 "
    "and 0.9994. Under LOGO, EER was 3.06% and 3.75%; AUC was 0.9921 and 0.9889. "
    "The newer batch is slightly harder in both protocols, but the difference is "
    "small relative to the pooled intervals. The table below gives the values. This "
    "is a descriptive split, not a held-out batch protocol, because both batches "
    "contribute to training and testing within every fold."
)
add_table(
    ["Protocol", "Batch", "EER %", "AUC"],
    BATCH_GENERATOR,
    "Descriptive per-batch WavLM performance.",
    font_size=8.5,
)
add_figure(BATCH_BAR, "WavLM EER by batch and protocol.")
body(
    "The batch difference has at least three possible explanations. The newer batch "
    "may have different recording devices or room conditions; it may contain "
    "speakers with different speaking styles; or it may have a different balance of "
    "take lengths. The current design cannot separate these explanations because "
    "batch is confounded with speaker and session. A clean test would train on "
    "AUDIO1 and test on AUDIO2, but that protocol would lose the speaker-disjoint "
    "property for the returning student and would reduce the training set. It is "
    "left for a future study."
)

heading("Confusion matrices at the EER threshold", 2)
body(
    "The confusion table below makes the operating behaviour explicit. Under "
    "speaker CV the threshold is -0.692 and the detector makes 64 human false "
    "accepts, 27 spoof false rejects, and 14,087 correct decisions out of 14,178. "
    "Under LOGO the threshold is -5.790 and the detector makes 294 human false "
    "accepts and 123 spoof false rejects. The LOGO operating point is more "
    "conservative on spoof but less conservative on humans, which is the expected "
    "trade-off when an unseen generator shifts the spoof distribution downward."
)
add_table(
    ["Protocol", "Threshold", "FA", "TN", "FR", "TP", "Accuracy", "Precision", "Recall"],
    CONFUSION_ROWS,
    "Confusion matrices at the WavLM EER threshold.",
    font_size=8,
)
body(
    "The accuracy values, 0.9936 and 0.9706, are high partly because the corpus is "
    "imbalanced: about 71% of segments are human. Accuracy alone would be a "
    "misleading summary, which is why EER, AUC, and min-DCF are the primary "
    "metrics. Precision and recall are more informative at a fixed threshold but "
    "still depend on the class balance. The table is included for operational "
    "interpretation, not as a replacement for the threshold-free metrics."
)

heading("Calibration summary", 2)
body(
    "The calibration table below summarises the probability map over the pooled "
    "out-of-fold scores. The mean calibrated probability equals the base spoof "
    "rate by construction, and the Brier score and log loss are both low. The "
    "expected calibration error is the sample-weighted absolute gap between mean "
    "confidence and observed spoof fraction across ten bins. These values describe "
    "the corpus prior; they do not guarantee calibration under a different prior."
)
add_table(
    ["Quantity", "Value"],
    CALIB_SUMMARY,
    "Calibration summary for the WavLM detector.",
    font_size=8.5,
)
add_figure(CALIB_HIST, "Calibrated probability distributions for human and spoof segments.")
body(
    "The probability histogram shows why the calibrated output is useful. Human "
    "segments concentrate near zero and spoof segments near one, with a small "
    "overlap in the middle. The overlap is larger under LOGO than under speaker CV, "
    "but the histogram pools both protocols to show the full range. A probability "
    "near 0.5 should be read as genuine uncertainty, not as a weak version of a "
    "positive decision."
)

heading("Additional DET curves", 2)
body(
    "The figures below add the DET curves for the handcrafted detectors. They make "
    "the ranking comparison visible across the full operating range rather than at "
    "a single EER point. The SVM curve is the highest and the GMM curve is "
    "intermediate; the WavLM curves in the previous section are closest to the "
    "origin. The vertical separation between the curves is larger under LOGO than "
    "under speaker CV."
)
add_figure(
    REPORTS / "eval_corpus_matched_egemaps_svm_speaker_cv/det.png",
    "DET curve for eGeMAPS+SVM under speaker-disjoint cross-validation.",
)
add_figure(
    REPORTS / "eval_corpus_matched_egemaps_svm_logo/det.png",
    "DET curve for eGeMAPS+SVM under leave-one-generator-out evaluation.",
)
add_figure(
    REPORTS / "eval_corpus_matched_lfcc_gmm_speaker_cv/det.png",
    "DET curve for LFCC+GMM under speaker-disjoint cross-validation.",
)
add_figure(
    REPORTS / "eval_corpus_matched_lfcc_gmm_logo/det.png",
    "DET curve for LFCC+GMM under leave-one-generator-out evaluation.",
)
add_figure(LOGO_HIST, "Detector score distributions for human, XTTS and Piper segments under LOGO.")

heading("Clean-versus-matched ablation in detail", 2)
body(
    "The clean-versus-matched ablation isolates the effect of channel simulation for "
    "the handcrafted detectors. The same folds, labels, and classifiers are used; "
    "only the synthetic audio changes. The table below reports EER, AUC, and "
    "min-DCF for both conditions. Channel matching makes speaker-CV EER worse for "
    "both models, which is consistent with the removal of a codec and room-tone "
    "shortcut. Under LOGO the SVM also worsens, while the GMM improves slightly; "
    "the GMM change is within its interval and should not be over-interpreted."
)
add_table(
    ["Model", "Protocol", "Clean EER %", "Matched EER %", "Clean AUC", "Matched AUC", "Clean min-DCF", "Matched min-DCF"],
    [
        ("eGeMAPS + SVM", "Speaker CV", "9.78", "11.73", "0.9677", "0.9546", "0.9365", "0.9384"),
        ("eGeMAPS + SVM", "LOGO", "32.33", "36.28", "0.7554", "0.7067", "0.9165", "0.9643"),
        ("LFCC + GMM", "Speaker CV", "2.74", "6.35", "0.9963", "0.9757", "0.3625", "0.3793"),
        ("LFCC + GMM", "LOGO", "19.95", "18.72", "0.8796", "0.8914", "0.9035", "0.9164"),
    ],
    "Clean versus matched performance with ranking and cost metrics.",
    font_size=7.5,
)
body(
    "The per-fold tables below repeat the ablation at fold level. They are included "
    "because the pooled contrast can hide a fold where the direction reverses. The "
    "SVM shows a consistent worsening under channel matching in both protocols. The "
    "GMM shows a mixed pattern: speaker CV worsens sharply, while LOGO changes only "
    "slightly. The mixed pattern is a reminder that the channel effect interacts "
    "with the generator family and with the GMM's frame-level assumptions."
)
for model_name, feature, model, protocol in (
    ("eGeMAPS + SVM", "egemaps", "svm", "speaker_cv"),
    ("eGeMAPS + SVM", "egemaps", "svm", "logo"),
    ("LFCC + GMM", "lfcc", "gmm", "speaker_cv"),
    ("LFCC + GMM", "lfcc", "gmm", "logo"),
):
    frame = pd.read_csv(REPORTS / f"eval_corpus_clean_{feature}_{model}_{protocol}" / "per_fold.csv")
    rows = []
    for item in frame.itertuples(index=False):
        rows.append(
            (
                item.fold,
                item.n_train,
                item.n_test,
                f"{float(item.eer) * 100:.2f}",
                f"{float(item.auc):.4f}",
                f"{float(item.min_dcf):.3f}",
            )
        )
    add_table(
        ["Fold", "Train", "Test", "EER %", "AUC", "min-DCF"],
        rows,
        f"Clean per-fold results: {model_name}, {'Speaker CV' if protocol == 'speaker_cv' else 'LOGO'}.",
        font_size=8,
    )

heading("Speaker-level corpus composition", 2)
body(
    "The table below gives one row per assigned speaker after anonymisation. The "
    "study codes are assigned in sorted order and are not reversible from the "
    "manuscript; the mapping is kept with the restricted corpus. The columns show "
    "the number of recordings, recording hours, segment count, and fold. The table "
    "is included because aggregate counts can hide a speaker with an unusually "
    "large or small contribution. The smallest speaker contributes 20 segments and "
    "the largest 437, a twentyfold range."
)
add_table(
    ["Speaker", "Recordings", "Hours", "Segments", "Fold"],
    [
        (SPEAKER_CODES.get(speaker, speaker), recordings, hours, segments, fold)
        for speaker, recordings, hours, segments, fold in SPEAKER_ROWS
    ],
    "Speaker-level corpus composition (anonymised study codes).",
    font_size=7.5,
)

heading("Recording inventory", 2)
body(
    "The recording inventory lists every source file, its batch, take number, "
    "duration, fold, and quality flag. The two unassigned camera files have fold -1 "
    "and are marked as unassigned in the flag column. The inventory is the "
    "authoritative link between the raw corpus and the manifests. It is included to "
    "make the exclusion decisions auditable and to show that no file silently "
    "disappeared between inventory and modelling. Speaker identifiers are replaced "
    "with study codes, as in the previous table."
)
add_table(
    ["Speaker", "Batch", "Take", "Duration s", "Fold", "QA flag"],
    [
        (
            SPEAKER_CODES.get(speaker, speaker),
            batch,
            take,
            duration,
            fold,
            flag.replace(";", "; "),
        )
        for speaker, batch, take, duration, fold, flag in INVENTORY_ROWS
    ],
    "Recording inventory (anonymised study codes).",
    font_size=7,
)

heading("Synthesis of detector results", 2)
body(
    "The detector results support three conclusions. First, a frozen WavLM "
    "representation with a linear head separates human student speech from "
    "XTTS-v2 and Piper synthesis far more accurately than either handcrafted "
    "baseline. The speaker-CV EER is 0.65% versus 6.35% for LFCC+GMM and 11.73% for "
    "eGeMAPS+SVM. The LOGO EER is 2.95% versus 18.72% and 36.28%. The ordering is "
    "stable across folds and across both protocols. Second, the advantage is "
    "largest on the harder, speaker-matched XTTS condition. On Piper, all three "
    "models are strong, and WavLM reaches zero EER. Third, the handcrafted models "
    "are not redundant: they show how much of the result depends on the "
    "representation, and they provide a sanity check on the neural model."
)
body(
    "The channel ablation supports the interpretation that part of the "
    "handcrafted performance on clean clones comes from codec and room-tone cues. "
    "Channel matching worsens SVM speaker-CV EER from 9.78% to 11.73% and GMM "
    "speaker-CV EER from 2.74% to 6.35%. The GMM's clean speaker-CV result is "
    "therefore optimistic for a realistic attack. WavLM was evaluated on the "
    "matched corpus only, so its reported EER is already the harder condition. This "
    "does not mean WavLM is immune to channel effects; it means the reported number "
    "does not rely on clean synthetic audio."
)
body(
    "The calibration results show that the detector's score can be mapped to a "
    "meaningful probability under the corpus prior. The Brier score is 0.0161 and "
    "the log loss is 0.0613 over 28,356 out-of-fold scores. The reliability curve "
    "tracks the diagonal, and the expected calibration error is small. The "
    "probability is still prior-dependent. A deployment with a much lower base rate "
    "of synthetic submissions would see more false positives at the same "
    "probability threshold, and the threshold should be adjusted accordingly."
)
body(
    "The per-batch split suggests that the newer recordings are slightly harder, "
    "but the difference is not large enough to justify a separate model. The "
    "per-generator split is more important: performance on XTTS is good but not "
    "perfect, and performance on Piper is near ceiling. A new commercial generator "
    "should be assumed to behave more like XTTS than like Piper until it is tested. "
    "The correct operational response is to treat the detector as a screening aid, "
    "not as an automatic accusation system."
)

heading("Practical interpretation of the feedback results", 2)
body(
    "The speaking-feedback results are more modest than the detector results. The "
    "fluency head reaches 0.704 accuracy and 0.630 macro-F1 against a 0.669 "
    "majority baseline. The improvement over the baseline is real but small, and "
    "the head is trained on read sentences rather than spontaneous answers. The "
    "0.55 confidence gate and the 50/50 blend with the rule score are therefore "
    "essential: they prevent an uncertain model from dominating the feedback. The "
    "rubric remains usable even when the head abstains, because pauses, fillers, "
    "repetitions, pace, vocal stability, and loudness are computed directly from "
    "the recording."
)
body(
    "The content case is illustrative rather than validated. The example response "
    "scored 90/100 on content, with 95% coverage, 95% relevance, a semantic score "
    "of 100/100, and two of three key terms. The missing term was a paraphrase "
    "rather than a missing concept, which is exactly the kind of error a key-term "
    "checker makes. The semantic component is more tolerant of paraphrase than the "
    "key-term component, and the 70/30 weighting reflects that. A proper validation "
    "would require multiple responses per task, instructor ratings, and an "
    "agreement analysis; those materials are [[PLACEHOLDER]]."
)
body(
    "The dashboard checks show that the system is operational, not that it is "
    "useful in a classroom. A 12 s MP3 was decoded, transcribed, analysed, and "
    "scored; the content case ran through the same API; the ONNX graph matched "
    "PyTorch to 3.1e-5; both dashboard instances returned HTTP 200; and all 96 "
    "tests passed in both images. These are engineering checks. A usability study "
    "with students and instructors, including comprehension, trust, and score "
    "agreement, remains [[PLACEHOLDER]]."
)

heading("What the results do not show", 2)
body(
    "The results do not show that the detector generalises to arbitrary commercial "
    "synthetic speech. Only two generator families were tested, and one of them "
    "(Piper) is near ceiling for every model. The XTTS results are the more "
    "informative ones, and they still come from a single cloning system with a "
    "fixed reference length and a fixed text source. A different cloning system, a "
    "different language, or a different recording channel could change the result."
)
body(
    "The results do not show that the content score agrees with instructor "
    "judgements. The semantic model measures similarity to a supplied answer, not "
    "correctness, depth, or originality. A response can be fluent, on topic, and "
    "still wrong. The key-term check can be gamed by mentioning terms without "
    "explaining them. The system is designed to support formative feedback, not to "
    "replace human assessment."
)
body(
    "The results do not show that the authenticity probability is a misconduct "
    "probability. The calibration is fitted to the corpus class balance and to the "
    "specific generators in the corpus. A probability of 0.9 means that a segment "
    "resembles the synthetic training examples under the corpus prior; it does not "
    "mean that there is a 90% chance the student cheated. The dashboard presents "
    "the number with a disclaimer and keeps the instructor in the decision loop."
)

heading("Calibration by protocol", 2)
body(
    "Pooling the two protocols hides a difference in calibration. The table below "
    "reports the probability metrics separately. Speaker CV has a lower Brier score "
    "and log loss than LOGO, which is expected because the generator is represented "
    "in training. The expected calibration error is almost identical, about 0.021 in "
    "both protocols. The mean calibrated probability is 0.315 under speaker CV and "
    "0.274 under LOGO, while the base spoof rate is 0.294. The LOGO mean is "
    "therefore slightly below the base rate, which reflects the downward shift of "
    "unseen-generator scores."
)
add_table(
    ["Protocol", "Brier score", "Log loss", "ECE", "Mean confidence", "Base rate"],
    [
        ("Speaker CV", "0.01041", "0.03845", "0.02063", "0.3150", "0.2943"),
        ("LOGO", "0.02185", "0.08406", "0.02064", "0.2737", "0.2943"),
    ],
    "Calibration metrics by protocol.",
    font_size=8.5,
)
body(
    "The similar ECE but different Brier score is not contradictory. ECE measures "
    "the average gap between confidence and observed frequency within bins, while "
    "the Brier score is a squared error that penalises confident mistakes. LOGO has "
    "more confident mistakes in the middle of the score range, so its Brier score is "
    "higher even though the binned calibration gap is similar. Both metrics are "
    "reported because neither alone describes the probability map."
)

heading("Operating cost at alternative priors", 2)
body(
    "The primary min-DCF uses p_target=0.05. A deployment may have a different "
    "expected prevalence of synthetic submissions, so the table below recomputes "
    "min-DCF at four priors with the same cost ratio. Speaker CV is almost flat "
    "across priors up to 0.10 because the operating point is dominated by the cost "
    "ratio; at 0.25 the threshold moves and min-DCF improves slightly. LOGO improves "
    "monotonically as the prior increases, because the cost of a false reject "
    "becomes more important relative to a false accept."
)
add_table(
    ["Protocol", "p_target", "min-DCF", "Threshold", "FAR %", "FRR %"],
    [
        ("Speaker CV", "0.01", "0.0321", "5.363", "0.65", "0.65"),
        ("Speaker CV", "0.05", "0.0321", "5.363", "0.65", "0.65"),
        ("Speaker CV", "0.10", "0.0321", "5.363", "0.65", "0.65"),
        ("Speaker CV", "0.25", "0.0274", "4.578", "0.65", "0.65"),
        ("LOGO", "0.01", "0.2236", "0.625", "2.95", "2.95"),
        ("LOGO", "0.05", "0.1970", "-0.292", "2.95", "2.95"),
        ("LOGO", "0.10", "0.1749", "-1.507", "2.95", "2.95"),
        ("LOGO", "0.25", "0.1442", "-1.726", "2.95", "2.95"),
    ],
    "Minimum detection cost at alternative target priors.",
    font_size=8,
)
body(
    "The FAR and FRR columns are equal because the table reports the EER operating "
    "point, not the cost-minimising point. The min-DCF threshold can differ from the "
    "EER threshold, which is why the threshold column changes while the error rates "
    "do not. A deployment should choose one threshold from its own cost and prior, "
    "not average the thresholds in this table. The table is a sensitivity check, not "
    "a prescription."
)

heading("Per-batch and per-generator interaction", 2)
body(
    "The per-batch split can be crossed with the generator for the XTTS family. The "
    "table below shows that the newer batch is slightly harder in both protocols, "
    "and that the LOGO gap is larger than the speaker-CV gap. AUDIO1 contains 6,262 "
    "human and 2,483 XTTS segments; AUDIO2 contains 3,743 human and 1,040 XTTS "
    "segments. Piper is omitted because its per-batch EER is zero in every fold. The "
    "interaction is descriptive, but it is consistent with the idea that the newer "
    "recordings contain a larger channel or speaker shift."
)
add_table(
    ["Protocol", "Batch", "Human", "XTTS", "EER %", "AUC"],
    [
        ("Speaker CV", "AUDIO1", "6,262", "2,483", "0.52", "0.9998"),
        ("Speaker CV", "AUDIO2", "3,743", "1,040", "0.87", "0.9994"),
        ("LOGO", "AUDIO1", "6,262", "2,483", "3.06", "0.9921"),
        ("LOGO", "AUDIO2", "3,743", "1,040", "3.75", "0.9889"),
    ],
    "Per-batch XTTS performance for WavLM.",
    font_size=8.5,
)
body(
    "The direction is consistent across protocols, but the magnitude is small. A "
    "difference of 0.35 percentage points under speaker CV and 0.69 points under "
    "LOGO is within the range that could be produced by a few difficult speakers. "
    "The corpus does not contain enough batches to estimate a batch variance, so the "
    "table should not be used to claim that the newer recordings are intrinsically "
    "harder. It is a descriptive check that motivates a future held-out-batch study."
)

heading("Performance envelope and scaling", 2)
body(
    "The deployed detector is a 361 MB ONNX graph that runs on CPU. The graph "
    "contains the frozen WavLM encoder, mean and standard deviation pooling, the "
    "standard scaler, and the linear head. Memory use is dominated by the encoder "
    "weights and the activation buffers for a 4 s window; the linear head is "
    "negligible. A session can score segments sequentially without retaining the "
    "encoder output for the whole recording, which keeps peak memory bounded. The "
    "exact latency depends on the CPU and on the number of threads and is "
    "[[PLACEHOLDER]]."
)
body(
    "The dashboard also loads faster-whisper, MiniLM, and the report libraries. "
    "Those models are independent: a failure to load the fluency bundle does not "
    "prevent ASR, and a failure to load MiniLM does not prevent acoustic analysis. "
    "The start-up sequence loads the detector first because authenticity is the "
    "component with the strictest validation requirements, then ASR, then the "
    "optional content encoder. Lazy loading the content encoder would reduce "
    "start-up time but would make the first content request slower; the current "
    "choice favours predictable interaction."
)
body(
    "The feature caches and synthetic audio are development artefacts and are not "
    "needed at inference. The deployment footprint is therefore the CPU image, the "
    "ONNX graph, the fluency bundle, the ASR model cache, the MiniLM cache, and the "
    "application code. The evaluation reports and feature caches can be excluded "
    "from a deployment image. This separation is important because the full "
    "development tree is several gigabytes, while the inference path is much "
    "smaller."
)
body(
    "Scaling to a larger cohort would change the storage and throughput profile but "
    "not the algorithmic design. Segment features are cached per manifest, so a new "
    "recording requires only its own normalisation, segmentation, and feature "
    "extraction. A batch of recordings can be processed independently. The "
    "speaker-disjoint split, however, must be recomputed when new speakers are "
    "added; adding a speaker to an existing fold without re-running the assignment "
    "would break the leakage guarantee. The correct procedure is to rebuild the "
    "manifest and re-run the audits before training."
)

heading("Human false accepts by speaker", 2)
body(
    "The aggregate false-accept count of 64 is not spread evenly across speakers. "
    "The table below reports the number of human segments and the number of false "
    "accepts at the speaker-CV EER threshold for each speaker. Sixteen of the 66 "
    "speakers contribute at least one false accept, and most speakers contribute "
    "none. A small number of speakers account for a disproportionate share, which "
    "is expected when the per-speaker segment count varies from 20 to 437. The "
    "study codes match the composition and inventory tables."
)
add_table(
    ["Speaker", "Fold", "Human segments", "False accepts", "Rate %"],
    HUMAN_FA_ROWS,
    "Human false accepts by speaker at the speaker-CV EER threshold.",
    font_size=7.5,
)
body(
    "The concentration matters for deployment. A speaker-level review that uses the "
    "recording mean is less sensitive to a few high-scoring segments than a "
    "segment-level alarm, which is why the recording-level EER was zero for WavLM "
    "in both protocols. The table is therefore not a list of suspicious students; "
    "it is a diagnostic of where the segment-level threshold is fragile. A "
    "production system should aggregate over the whole response and should not "
    "display per-segment accusations."
)

heading("Speaking rate by batch", 2)
body(
    "The transcript corpus also differs by batch. The table below reports the words "
    "per minute computed over the full recording duration. AUDIO2 has a higher mean "
    "and a higher median than AUDIO1, although the standard deviations are similar. "
    "The low-confidence fraction is slightly lower in AUDIO2. These differences are "
    "descriptive and are confounded with the speaker sample; they are not evidence "
    "that the newer cohort speaks faster in general."
)
add_table(
    ["Batch", "Transcripts", "Words", "WPM mean", "WPM median", "WPM SD", "Low-confidence fraction"],
    [
        ("AUDIO1", "62", "18,908", "67.26", "69.38", "20.55", "0.11"),
        ("AUDIO2", "43", "11,651", "77.31", "71.36", "21.30", "0.10"),
        ("Combined", "105", "30,559", "71.40", "70.00", "21.30", "0.10"),
    ],
    "Speaking-rate statistics by batch.",
    font_size=8,
)
body(
    "The combined median is reported as 70.0 because the pooled distribution is "
    "not the average of the two medians. The mean is 71.4, matching the transcript "
    "summary. The difference between batches is small relative to the spread, so "
    "the rubric's 60-120 WPM target band remains appropriate for both. A batch-specific "
    "band would overfit a sample of 43 recordings in AUDIO2."
)

heading("Interpretation of error examples", 2)
body(
    "The false accepts in speaker CV fall into three broad categories. The first is "
    "short, quiet windows near the 60% speech-ratio boundary, where the encoder has "
    "little stable phonetic content. The second is strongly compressed or "
    "band-limited audio, where the channel removes the high-frequency detail that "
    "the detector uses. The third is expressive speech with unusual pitch or "
    "phonation, which can resemble a synthetic voice in the embedding space. These "
    "categories are qualitative and are not labelled in the corpus; they are "
    "offered as hypotheses for future error annotation."
)
body(
    "The false rejects in LOGO are concentrated in XTTS and are more numerous than "
    "the false accepts. A held-out generator can produce segments that the detector "
    "scores below the threshold because the training voices do not cover its "
    "particular artefact. Piper contributes no false rejects in any fold, which "
    "supports the interpretation that its acoustic signature is far from human "
    "speech. The asymmetry is a reason to prefer a conservative threshold in "
    "deployment: missing some synthetic segments is less harmful than accusing a "
    "human speaker."
)
body(
    "The error analysis does not identify individual students or generators in the "
    "manuscript. The speaker table uses study codes, and the generator labels are "
    "family names. The underlying per-segment scores remain in the restricted "
    "evaluation reports. This separation is intentional: the manuscript should be "
    "auditable without exposing identifiable recordings."
)

heading("Robustness checks and variants not run", 2)
body(
    "Several robustness checks were possible with the existing scores and several "
    "were not. The checks reported here are the per-fold stability, the per-generator "
    "split, the per-batch split, the channel ablation, the threshold sweep, and the "
    "calibration analysis. Together they show that the main ordering is stable and "
    "that the absolute error rate depends on the generator and the channel. They do "
    "not cover every threat, and the gaps are stated explicitly rather than hidden."
)
body(
    "A held-out-batch protocol was not run. It would train on AUDIO1 and test on "
    "AUDIO2, or the reverse. The design is attractive because it mimics deployment "
    "on a new cohort, but it conflicts with the speaker-disjoint requirement for the "
    "returning student and it reduces the training set. A future study with more "
    "batches could use a grouped batch split and report both batch and speaker "
    "effects."
)
body(
    "A commercial-generator evaluation was not run. It would require access to a "
    "licensed system, a consent-compatible reference voice, and a new round of "
    "channel matching. The current results should not be extrapolated to commercial "
    "systems. The same applies to languages other than English and to telephone-band "
    "audio. The pipeline is language-agnostic in its acoustic stages, but the ASR and "
    "content stages are configured for English."
)
body(
    "A human validation of the feedback scores was not run. The content case is a "
    "single illustrative response, and the fluency head is trained on read speech. "
    "A proper study would collect instructor ratings for fluency, content, and "
    "overall quality, then measure agreement with the rubric. That study is the most "
    "important next step for the feedback component and is [[PLACEHOLDER]]."
)

heading("Interpreting the overall score", 2)
body(
    "The 0-100 overall score is a weighted sum, not a percentile. A score of 80 does "
    "not mean better than 80% of students; it means that the weighted criteria "
    "summed to 80 under the current rubric. The table below gives a descriptive "
    "reading of score bands for formative feedback. The bands are a communication "
    "aid, not a validated grading scale, and they should be recalibrated if the task "
    "or the student population changes."
)
add_table(
    ["Band", "Descriptive reading", "Suggested action"],
    [
        ("90-100", "Strong content and fluent delivery", "Maintain; focus on advanced polish"),
        ("80-89", "Good overall with one weaker criterion", "Target the lowest criterion"),
        ("70-79", "Adequate but uneven", "Practice the weakest two criteria"),
        ("60-69", "Several criteria below target", "Structured practice and a second recording"),
        ("Below 60", "Substantial difficulty across criteria", "Instructor review and a revised response"),
    ],
    "Descriptive score bands for formative feedback.",
    font_size=8.5,
)
body(
    "The bands should be read with the criterion table, not instead of it. A score "
    "of 78 caused by weak content is a different problem from a score of 78 caused "
    "by fast, disfluent delivery. The dashboard shows both the total and the "
    "criteria for this reason. The recommendations point to the criterion with the "
    "largest gap, so the student sees a concrete next step rather than a number."
)

heading("Practical deployment considerations", 2)
body(
    "A deployment should decide three things before using the system: who sees the "
    "authenticity result, how long audio and reports are retained, and what happens "
    "when the detector is uncertain. The current dashboard is designed for an "
    "instructor-mediated workflow: the result is visible to the operator, the "
    "student sees the feedback report, and the authenticity panel carries a "
    "disclaimer. A student-facing deployment would need a different consent and "
    "explanation process."
)
body(
    "Retention should follow the institution's data policy. The application does not "
    "upload audio or transcripts to a cloud service, and the repository excludes "
    "them from version control. Reports can be exported and stored separately. The "
    "retention period, access controls, and incident-response procedure are "
    "institutional decisions and are [[PLACEHOLDER]] in this work."
)
body(
    "Accessibility deserves attention because the dashboard is a browser "
    "application. The current interface uses standard Gradio components, keyboard "
    "focus, and labelled inputs, but it has not been audited against WCAG. Colour is "
    "not the only carrier of meaning in the charts, and the numeric tables provide a "
    "text alternative. A formal accessibility audit and a usability study remain "
    "[[PLACEHOLDER]]."
)

heading("Scope and limitations", 2)
body(
    "The detector was trained and evaluated on human student speech and synthetic "
    "XTTS-v2 and Piper negatives. Unseen commercial generators were not tested. "
    "The per-batch breakdown is descriptive, not a held-out batch protocol. "
    "Recording-level EER is based on 126 spoof and 105 human recordings and should "
    "be read with its confidence interval. ASR errors affect the speech and content "
    "measures, and filler and repetition counts are approximate. The fluency head "
    "is a proxy trained on read speech. Content assessment depends on the supplied "
    "model answer, key terms, and ASR quality; the reported content result is one "
    "illustrative case. Authenticity probabilities are calibrated to the corpus "
    "prior and remain a research estimate, not proof of misconduct."
)

document.save(str(OUT))
print(OUT)
print("tables", TABLE, "figures", FIGURE, "paragraphs", len(document.paragraphs))
