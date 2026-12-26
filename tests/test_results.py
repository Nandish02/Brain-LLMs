"""The tables behind the figures must agree with the original results sheet."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from extract_parcel_scores import SHEET_NAMES  # noqa: E402

SCORES = pd.read_csv(ROOT / "results_summary" / "parcel_scores.csv")


def original_sheet():
    sheet = pd.read_excel(ROOT / "data" / "Analysis.xlsx", sheet_name="Sheet1", usecols="A:E")
    sheet.columns = ["model", "layer", "mean", "max", "min"]
    sheet["model"] = sheet.model.ffill().map(SHEET_NAMES)
    return sheet.dropna(subset=["layer", "mean"]).set_index(["model", "layer"])


def test_every_map_covers_the_atlas():
    assert (SCORES.groupby(["model", "layer"]).parcel.nunique() == 189).all()
    assert SCORES.groupby(["model", "layer"]).ngroups == 32


def test_saved_maps_match_the_sheet():
    sheet = original_sheet()
    differ = []
    for key, group in SCORES.groupby(["model", "layer"]):
        row = sheet.loc[key]
        found = (group.r.mean(), group.r.max(), group.r.min())
        if any(abs(a - b) > 1e-4 for a, b in zip(found, row)):
            differ.append(key)
    # The sheet repeats the layer 10 row at layer 8 for this model.
    assert differ == [("OPT-125M", 8)]


def test_viewer_uses_the_same_scores():
    models = json.loads((ROOT / "docs" / "brain.json").read_text())["models"]
    for (model, layer), group in SCORES.groupby(["model", "layer"]):
        shown = models[model][str(layer)]
        assert max(abs(a - b) for a, b in zip(shown, group.sort_values("parcel").r)) < 1e-4
