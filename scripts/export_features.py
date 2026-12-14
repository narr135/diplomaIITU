#!/usr/bin/env python3
"""Export segment features and time series from a report JSON.

    python3 -m scripts.export_features --report report.json --output features/
    python3 -m scripts.export_features --report report.json --output features/ \
        --audio response.wav --egemaps
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.analysis.feature_export import export_feature_bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/feature_export"))
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument(
        "--egemaps",
        action="store_true",
        help="add the optional 88 eGeMAPS features (development image)",
    )
    args = parser.parse_args(argv)

    report = json.loads(args.report.read_text(encoding="utf-8"))
    paths = export_feature_bundle(
        report,
        args.output,
        include_egemaps=args.egemaps,
        audio_path=args.audio,
    )
    print(
        json.dumps(
            {
                "features_csv": str(paths["features_csv"]),
                "features_json": str(paths["features_json"]),
                "time_series_csv": str(paths["time_series_csv"]),
                "time_series_json": str(paths["time_series_json"]),
                "archive": str(paths["archive"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
