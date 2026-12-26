"""Turn the saved encoding maps into tidy tables.

Reads only the NIfTI maps already in Results/ and the original spreadsheet
summary. No language model is run and no regression is refitted.

    python scripts/extract_parcel_scores.py
"""
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_summary"

MODEL_NAMES = {
    "BERT": "BERT-base",
    "GPT2_3BACK": "GPT-2 (3-back)",
    "GPT2_4BACK": "GPT-2 (4-back)",
    "MAMBA370": "Mamba-370M",
    "OPT125": "OPT-125M",
    "OPT350": "OPT-350M",
    "XLMROBERTA": "XLM-RoBERTa",
}


def tissue(index):
    """Coarse tissue class from the JHU label index."""
    if 171 <= index <= 181:
        return "ventricle"
    if 95 <= index <= 170 and index not in (95, 96, 99, 100, 113, 114, 115, 116, 167, 168):
        return "white matter"
    if 77 <= index <= 94 or index in (99, 100, 113, 114, 115, 116, 167, 168):
        return "subcortical / brainstem"
    if index in (95, 96):
        return "cerebellum"
    return "cortex / limbic"


def load_labels():
    rows = []
    for line in (ROOT / "data" / "jhu.txt").read_text().splitlines():
        if line.strip():
            index, short, name = line.split("|")[:3]
            rows.append((int(index), short, " ".join(name.split()).lower().replace("orbitralis", "orbitalis")))
    labels = pd.DataFrame(rows, columns=["parcel", "label", "name"])
    labels["tissue"] = labels.parcel.map(tissue)
    return labels


def atlas_on_grid(atlas_path, reference):
    """Nearest-neighbour lookup of atlas labels at every voxel of `reference`."""
    atlas = nib.load(atlas_path)
    data = np.asarray(atlas.dataobj).squeeze().astype(int)
    shape = reference.shape[:3]
    ijk = np.indices(shape).reshape(3, -1)
    to_atlas = np.linalg.inv(atlas.affine) @ reference.affine
    src = np.rint(to_atlas[:3, :3] @ ijk + to_atlas[:3, 3:]).astype(int)
    inside = np.all((src >= 0) & (src < np.array(data.shape)[:, None]), axis=0)
    out = np.zeros(ijk.shape[1], dtype=int)
    out[inside] = data[tuple(src[:, inside])]
    return out


SHEET_NAMES = {
    "OPT_125": "OPT-125M", "OPT_350": "OPT-350M", "OPT_1.3B": "OPT-1.3B",
    "BERT": "BERT-base", "MAMBA130": "Mamba-130M", "MAMBA370": "Mamba-370M",
    "XLMROBERTA": "XLM-RoBERTa", "GPT2": "GPT-2", "GPT2 2BACK": "GPT-2 (2-back)",
    "GPT2 3BACK": "GPT-2 (3-back)", "GPT2 4BACK": "GPT-2 (4-back)",
}


def layer_summary(scores):
    """Mean / max / min r per layer. Saved maps win over the spreadsheet."""
    sheet = pd.read_excel(ROOT / "data" / "Analysis.xlsx", sheet_name="Sheet1",
                          usecols="A:E", header=0)
    sheet.columns = ["model", "layer", "mean_r", "max_r", "min_r"]
    sheet["model"] = sheet.model.ffill().map(SHEET_NAMES)
    sheet = sheet.dropna(subset=["layer", "mean_r"]).assign(source="spreadsheet")
    sheet["layer"] = sheet.layer.astype(int)
    maps = (scores.groupby(["model", "layer"]).r.agg(mean_r="mean", max_r="max", min_r="min")
            .reset_index().assign(source="saved map"))
    both = pd.concat([maps, sheet]).drop_duplicates(["model", "layer"])
    return both.sort_values(["model", "layer"])


def main():
    OUT.mkdir(exist_ok=True)
    labels = load_labels()
    maps = sorted((ROOT / "Results").glob("sub-127_AS_*.nii.gz"))
    grid = atlas_on_grid(ROOT / "data" / "jhu.nii", nib.load(maps[0]))
    voxels = {p: np.flatnonzero(grid == p) for p in labels.parcel}

    frames = []
    for path in maps:
        key, layer = re.match(r"sub-127_AS_(?:JHU_)?(\w+)_B4_L(\d+)", path.name).groups()
        values = np.asarray(nib.load(path).dataobj).ravel()
        # Every voxel of a parcel carries that parcel's score; the median
        # ignores the odd boundary voxel that lands in a neighbour.
        scores = labels.assign(
            model=MODEL_NAMES[key], layer=int(layer),
            r=[float(np.median(values[voxels[p]])) for p in labels.parcel])
        frames.append(scores)
    scores = pd.concat(frames, ignore_index=True)
    scores[["model", "layer", "parcel", "label", "name", "tissue", "r"]].to_csv(
        OUT / "parcel_scores.csv", index=False, float_format="%.6f")
    layer_summary(scores).to_csv(OUT / "layer_summary.csv", index=False, float_format="%.6f")
    print(f"{len(maps)} maps, {labels.shape[0]} parcels -> {OUT / 'parcel_scores.csv'}")


if __name__ == "__main__":
    main()
