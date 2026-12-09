"""Shared paths and provenance helpers; no study assumptions or model fitting."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSEN = ROOT / 'analyse'
ZEITVERGLEICH = ANALYSEN / 'zeitvergleich_2019_2025'
HISTORISCH = ANALYSEN / 'replikation_maciejowska2020'
LASTGRENZEN = ZEITVERGLEICH / 'robustheit_lastgrenzen/ergebnisse'
HENRY_HUB = ZEITVERGLEICH / 'robustheit_henry_hub/ergebnisse'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")
