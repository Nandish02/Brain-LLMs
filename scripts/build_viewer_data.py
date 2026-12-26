"""Pack the cortical surface, deep-structure meshes and scores for docs/.

    python scripts/build_viewer_data.py
"""
import base64
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.datasets import fetch_surf_fsaverage
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from extract_parcel_scores import ROOT, load_labels

MAX_DISTANCE_MM = 6  # surface vertices further than this from any cortical parcel stay unlabelled


def pack(array, dtype):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode()


def cortex(atlas, affine, labels):
    ids = labels[labels.tissue == "cortex / limbic"].parcel.to_numpy()
    ijk = np.argwhere(np.isin(atlas, ids))
    tree = cKDTree(nib.affines.apply_affine(affine, ijk))
    owner = atlas[tuple(ijk.T)]
    fs = fetch_surf_fsaverage("fsaverage5")
    out = {}
    for hemi in ("left", "right"):
        xyz, faces = (a.data for a in nib.load(fs[f"pial_{hemi}"]).darrays)
        sulc = nib.load(fs[f"sulc_{hemi}"]).darrays[0].data
        dist, near = tree.query(xyz)
        parcel = np.where(dist <= MAX_DISTANCE_MM, owner[near], 0)
        out[hemi] = {
            "xyz": pack(np.rint(xyz * 100), "<i2"),
            "faces": pack(faces, "<u2"),
            "parcel": pack(parcel, "u1"),
            "sulc": pack(np.clip(np.rint(sulc * 60), -127, 127), "i1"),
        }
        print(f"{hemi}: {len(xyz)} vertices, {(parcel == 0).mean():.1%} unlabelled")
    return out


def deep(atlas, affine, labels):
    """One smoothed mesh per parcel, cut from the atlas at 2 mm."""
    small, step = atlas[::2, ::2, ::2], affine @ np.diag([2, 2, 2, 1])
    meshes = []
    for parcel in labels[labels.tissue != "ventricle"].parcel:
        mask = np.pad((small == parcel).astype(float), 3)
        field = gaussian_filter(mask, 0.7)
        if field.max() <= 0.35:
            continue
        v, f, _, _ = marching_cubes(field, 0.35)
        v = nib.affines.apply_affine(step, v - 3)
        meshes.append({"parcel": int(parcel), "xyz": pack(np.rint(v * 100), "<i2"),
                       "faces": pack(f, "<u2")})
    return meshes


def main():
    labels = load_labels()
    img = nib.load(ROOT / "data" / "jhu.nii")
    atlas = np.asarray(img.dataobj).squeeze().astype(int)
    scores = pd.read_csv(ROOT / "results_summary" / "parcel_scores.csv")
    models = {}
    for (model, layer), group in scores.groupby(["model", "layer"]):
        models.setdefault(model, {})[str(layer)] = group.sort_values("parcel").r.round(4).tolist()
    data = {
        "parcels": labels[["parcel", "label", "name", "tissue"]].to_dict("records"),
        "models": models,
        "cortex": cortex(atlas, img.affine, labels),
        "deep": deep(atlas, img.affine, labels),
    }
    path = ROOT / "docs" / "brain.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")))
    print(f"{len(data['deep'])} parcel meshes, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
