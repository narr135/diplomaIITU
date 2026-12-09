"""Standalone HTML report (no external assets)."""

from __future__ import annotations

import base64
from html import escape

TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Speaking Feedback Report</title>
<style>
  body { font-family: -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
         color: #1f2937; margin: 0; background: #f8fafc; }
  main { max-width: 880px; margin: 24px auto; padding: 0 20px 40px; }
  h1 { font-size: 26px; margin: 0 0 4px; }
  h2 { font-size: 17px; margin: 28px 0 10px; color: #0f172a; }
  .meta { color: #64748b; font-size: 13px; }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px;
          padding: 18px 20px; margin: 14px 0; }
  .score { display: flex; align-items: baseline; gap: 14px; }
  .score .value { font-size: 44px; font-weight: 700; color: #2563eb; }
  .score .grade { font-size: 15px; color: #475569; text-transform: capitalize; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #eef2f7; }
  th { color: #475569; font-weight: 600; }
  .bar { height: 8px; background: #e2e8f0; border-radius: 4px; overflow: hidden; }
  .bar > span { display: block; height: 100%; background: #2563eb; }
  ul { margin: 6px 0; padding-left: 20px; }
  li { margin: 6px 0; font-size: 14px; }
  .warn { color: #b45309; }
  .good { color: #15803d; }
  .info { color: #1d4ed8; }
  .transcript { font-size: 14px; line-height: 1.7; color: #334155; }
  img { width: 100%; height: auto; display: block; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .small { font-size: 12px; color: #64748b; }
  @media (max-width: 700px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main>
  <h1>Speaking Feedback Report</h1>
  <div class="meta">Generated {{ generated_at }}{% if duration %} &middot; {{ "%.1f"|format(duration) }} s recording{% endif %}</div>

  <div class="card">
    <div class="score">
      <span class="value">{{ "%.0f"|format(overall) }}</span>
      <span class="grade">{{ grade|replace("_", " ") }}</span>
    </div>
    <div class="small">Weighted score out of 100. This is formative feedback, not an official grade.</div>
    {% if fluency %}
    <div class="small">Fluency model: <strong>{{ fluency.level }}</strong> (model probability {{ "%.2f"|format(fluency.probability) }})</div>
    {% endif %}
  </div>

  <h2>Criteria</h2>
  <div class="card">
    <table>
      <thead><tr><th>Criterion</th><th>Score</th><th style="width:45%">Level</th></tr></thead>
      <tbody>
      {% for name, value in scores.items() if value is not none %}
        <tr>
          <td>{{ name|replace("_", " ")|title }}</td>
          <td>{{ "%.0f"|format(value) }}</td>
          <td><div class="bar"><span style="width: {{ value }}%"></span></div></td>
        </tr>
      {% endfor %}
      </tbody>
    </table>
  </div>

  <h2>Recommendations</h2>
  <div class="card">
    <ul>
      {% for item in recommendations %}
      <li class="{{ item.severity }}">{{ item.message }}</li>
      {% endfor %}
    </ul>
  </div>

  {% if content and content.available %}
  <h2>Content</h2>
  <div class="card">
    <table>
      <tr><th>Content score</th><td>{{ "%.0f"|format(content.score) }} / 100</td></tr>
      <tr><th>Semantic score</th><td>{{ "%.0f"|format(content.semantic_score) }} / 100</td></tr>
      <tr><th>Model-answer coverage</th><td>{{ "%.0f"|format(content.coverage * 100) }}%</td></tr>
      <tr><th>Response relevance</th><td>{{ "%.0f"|format(content.relevance * 100) }}%</td></tr>
      <tr><th>Whole-answer cosine</th><td>{{ "%.2f"|format(content.semantic_similarity) }}</td></tr>
      <tr><th>Key-term coverage</th><td>{{ content.key_terms.found|length }} / {{ content.key_terms.count }}</td></tr>
    </table>
    {% if content.key_terms.missing %}
    <p class="small"><strong>Missing key terms:</strong> {{ content.key_terms.missing|join(", ") }}</p>
    {% endif %}
  </div>
  {% endif %}

  <h2>Speech</h2>
  <div class="card">
    <table>
      <tr><th>Words</th><td>{{ n_words }}</td><th>Speaking rate</th><td>{{ wpm }} WPM</td></tr>
      <tr><th>Articulation rate</th><td>{{ articulation }} WPM</td><th>Pause ratio</th><td>{{ pause_ratio }}%</td></tr>
      <tr><th>Pauses</th><td>{{ pause_count }}</td><th>Longest pause</th><td>{{ pause_max }} s</td></tr>
      <tr><th>Fillers</th><td>{{ filler_count }}</td><th>Fillers / min</th><td>{{ filler_rate }}</td></tr>
      <tr><th>Repetitions</th><td>{{ repetition_count }}</td><th>Repetitions / min</th><td>{{ repetition_rate }}</td></tr>
    </table>
  </div>

  {% if transcript %}
  <h2>Transcript</h2>
  <div class="card transcript">{{ transcript }}</div>
  {% endif %}

  <h2>Acoustic analysis</h2>
  {% if charts.pitch %}<div class="card"><img src="data:image/png;base64,{{ charts.pitch }}" alt="Pitch"></div>{% endif %}
  <div class="grid">
    {% if charts.energy %}<div class="card"><img src="data:image/png;base64,{{ charts.energy }}" alt="Loudness"></div>{% endif %}
    {% if charts.scores %}<div class="card"><img src="data:image/png;base64,{{ charts.scores }}" alt="Criteria"></div>{% endif %}
  </div>
  {% if charts.mfcc %}<div class="card"><img src="data:image/png;base64,{{ charts.mfcc }}" alt="MFCCs"></div>{% endif %}
  {% if charts.pauses %}<div class="card"><img src="data:image/png;base64,{{ charts.pauses }}" alt="Pause timeline"></div>{% endif %}

  {% if spoof %}
  <h2>Authenticity check</h2>
  <div class="card">
    <p><strong>{{ spoof.decision|upper }}</strong> &middot; spoof probability {{ "%.1f"|format(spoof.probability * 100) }}%</p>
    <p class="small">This estimate is produced by a research model trained on student recordings and synthetic speech.
    It can be wrong, especially on poor-quality audio. It is not proof of misconduct.</p>
  </div>
  {% endif %}

  <p class="small">Speaking Feedback Report &middot; offline analysis</p>
</main>
</body>
</html>
"""


def _b64(png: bytes) -> str:
    return base64.b64encode(png).decode("ascii")


def render_html(report: dict[str, object], charts_png: dict[str, bytes] | None = None) -> str:
    from jinja2 import Template

    evaluation = report.get("evaluation", {})
    speech = report.get("speech", {})
    pauses = speech.get("pauses", {})
    fillers = speech.get("fillers", {})
    repetitions = speech.get("repetitions", {})
    spoof = report.get("spoof")
    charts = {name: _b64(png) for name, png in (charts_png or {}).items()}

    context = {
        "generated_at": report.get("generated_at", ""),
        "duration": report.get("duration_s"),
        "overall": evaluation.get("overall", 0),
        "grade": evaluation.get("grade", "needs_practice"),
        "scores": evaluation.get("scores", {}),
        "recommendations": evaluation.get("recommendations", []),
        "n_words": speech.get("n_words", 0),
        "wpm": speech.get("wpm") or 0,
        "articulation": speech.get("articulation_rate") or 0,
        "pause_ratio": round(float(pauses.get("ratio") or 0) * 100, 1),
        "pause_count": pauses.get("count", 0),
        "pause_max": pauses.get("max_s", 0),
        "filler_count": fillers.get("count", 0),
        "filler_rate": fillers.get("per_minute", 0),
        "repetition_count": repetitions.get("count", 0),
        "repetition_rate": repetitions.get("per_minute", 0),
        "transcript": escape(str(speech.get("highlighted") or speech.get("transcript") or "")),
        "charts": charts,
        "fluency": report.get("fluency"),
        "content": report.get("content"),
        "spoof": spoof,
    }
    return Template(TEMPLATE).render(**context)


__all__ = ["render_html"]
