"""Bring a DTI tensor fit into MRE space: FA, MD, V1, V2, V3 on one MRE run's grid.

Chain (pull direction, each MRE voxel looked up in DTI space):

    MRE voxel --MRE affine--> MRE world --(MRE->T1w)--> T1w world
              --(T1w->ACPC)--> ACPC world --DWI affine^-1--> DWI voxel

  * MRE -> T1w: per-run rigid registration of the MRE magnitude to the fMRIPrep
    T1w (derivatives/bids-study/.../xfm/<stem>_run-<n>_from-MRE_to-T1w_mode-image_xfm.txt)
  * ACPC -> T1w: qsiprep's sub-<sub>_from-ACPC_to-anat_mode-image_xfm.mat
    (qsiprep's "anat" is the T1w in scanner space, the same world as fMRIPrep's T1w)

The 6-component tensor (dipy order Dxx, Dxy, Dyy, Dxz, Dyz, Dzz, components along
the DWI image axes) is interpolated trilinearly, rotated into the target frame
(D' = R D R^T, exact for a rigid chain), and eigen-decomposed per voxel. FA and
MD are recomputed from the resampled tensor, so FA, MD and V1-V3 agree.

Each vector is one vector, written in three bases (each a matrix on the whole
vector, so lengths and angles are preserved):
  frame "nifti":   components along the MRE NIfTI voxel axes i, j, k
  frame "motion":  components in the basis of the encoded motions X, Y, Z, so
                   V . [Xmotion, Ymotion, Zmotion] is a true dot product:
                   v_XYZ = M^T v_ijk, with M = MotionToVoxelMatrix from the
                   elphy wavefield sidecar (elphy.motion_axes default if absent)
  frame "mbmre":   components along the mbmre_for_inversion.mat array dims
                   1, 2, 3 (a spatial frame; the encoded X, Y, Z motions are
                   NOT along dims 1, 2, 3 -- use frame "motion" with them)

Inputs expected under <bids_root>/derivatives: elphy (final mask), bids-study
(MRE->T1w xfm), qsiprep (ACPC->anat xfm) and dti (tensor in space-ACPC).

Requires bids-study (pip install -e ../bids-study) in addition to elphy.

Usage:
    python scripts/dti_to_mre.py <bids_root> <sub> <ses> <run> -o OUTDIR

Writes <stem>_space-MRE_model-tensor_param-{fa,md,v1,v2,v3,evals}[_frame-*]_dwimap.nii.gz
on the MRE grid (affine of the elphy final mask), plus a JSON sidecar each.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
from bids_study.transforms import load_transform
from scipy.ndimage import map_coordinates

from elphy.motion_axes import DEFAULT_MOTION_TO_VOXEL_SOURCE, motion_to_voxel_matrix


def unit_axes(affine):
    """3x3 matrix whose columns are the world (RAS) unit vectors of the voxel axes."""
    a = np.asarray(affine, float)[:3, :3]
    return a / np.linalg.norm(a, axis=0)


def tensor_full(t6):
    """dipy lower-triangular (Dxx, Dxy, Dyy, Dxz, Dyz, Dzz) -> [..., 3, 3]."""
    xx, xy, yy, xz, yz, zz = np.moveaxis(t6, -1, 0)
    return np.stack(
        [np.stack([xx, xy, xz], -1), np.stack([xy, yy, yz], -1), np.stack([xz, yz, zz], -1)], -2
    )


def dti_to_mre(bids, sub, ses, run, dwi_stem=None):
    bids = Path(bids)
    stem = f"sub-{sub}_ses-{ses}_run-{run}"
    mre_dir = bids / f"derivatives/elphy/sub-{sub}/ses-{ses}/mre"
    mre_ref = nib.load(mre_dir / f"{stem}_space-MRE_desc-final_mask.nii.gz")
    xfm_dir = bids / f"derivatives/bids-study/sub-{sub}/ses-{ses}/xfm"
    mre2t1w = load_transform(xfm_dir / f"{stem}_from-MRE_to-T1w_mode-image_xfm.txt")
    wave_side = json.loads(
        (mre_dir / f"{stem}_part-real_space-MRE_desc-wavefield_MRE.json").read_text()
    )
    if "MotionToVoxelMatrix" in wave_side:
        labels = wave_side["EncodingDirectionLabels"]
        m_lab = np.asarray(wave_side["MotionToVoxelMatrix"], float)
        motion2vox = m_lab[:, [labels.index(c) for c in "XYZ"]]  # columns X, Y, Z
        m_source = f"MotionToVoxelMatrix in {stem}_part-real_space-MRE_desc-wavefield_MRE.json"
    else:
        warnings.warn(
            f"{stem}: wavefield sidecar has no MotionToVoxelMatrix (processed before "
            "elphy recorded it); using the elphy.motion_axes default.",
            stacklevel=2,
        )
        motion2vox = motion_to_voxel_matrix("XYZ")
        m_source = DEFAULT_MOTION_TO_VOXEL_SOURCE
    acpc2anat = load_transform(
        bids / f"derivatives/qsiprep/sub-{sub}/anat/sub-{sub}_from-ACPC_to-anat_mode-image_xfm.mat"
    )
    ddir = bids / f"derivatives/dti/sub-{sub}/ses-{ses}/dwi"
    tens = sorted(ddir.glob("*_space-ACPC_model-tensor_param-tensor_dwimap.nii.gz"))
    if dwi_stem:
        tens = [p for p in tens if p.name.startswith(dwi_stem)]
    if len(tens) != 1:
        raise LookupError(f"expected one tensor file in {ddir}, found {[p.name for p in tens]}")
    t_img = nib.load(tens[0])
    t6 = np.asarray(t_img.dataobj, dtype=float)

    # ACPC -> MRE carries data from ACPC to MRE: (T1w -> MRE) @ (ACPC -> T1w).
    # bids-study composes in the pull direction, so its matrix maps MRE-world
    # points to ACPC-world points.
    acpc2mre = (~mre2t1w) @ acpc2anat
    pull = acpc2mre.matrix  # maps MRE-world points to ACPC-world points

    # Coordinates of every MRE voxel in DWI voxel space.
    shape = mre_ref.shape
    ijk = np.indices(shape).reshape(3, -1)
    world = mre_ref.affine @ np.vstack([ijk, np.ones(ijk.shape[1])])
    dvox = np.linalg.inv(t_img.affine) @ pull @ world
    comps = [
        map_coordinates(t6[..., c], dvox[:3], order=1, mode="constant", cval=0.0).reshape(shape)
        for c in range(6)
    ]
    D = tensor_full(np.stack(comps, -1))  # along DWI image axes

    # Rotation taking DWI image-axis components to MRE NIfTI voxel-axis components.
    r_dwi = unit_axes(t_img.affine)  # DWI image axes -> world
    r_fwd = np.linalg.inv(pull[:3, :3])  # ACPC world -> MRE world (rigid)
    r_mre = unit_axes(mre_ref.affine)  # MRE voxel axes -> world
    R = r_mre.T @ r_fwd @ r_dwi
    Dm = R @ D @ R.T

    evals, evecs = np.linalg.eigh(Dm)  # ascending
    evals, evecs = evals[..., ::-1], evecs[..., :, ::-1]
    md = evals.mean(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        fa = np.sqrt(1.5 * ((evals - md[..., None]) ** 2).sum(-1) / (evals**2).sum(-1))
    valid = (evals.sum(-1) > 0) & np.isfinite(fa)
    fa = np.where(valid, np.clip(fa, 0, 1), 0.0)
    md = np.where(valid, md, 0.0)
    evecs = np.where(valid[..., None, None], evecs, 0.0)

    # NIfTI voxel axes (i, j, k) -> mbmre_for_inversion.mat array axes (dims 1, 2, 3):
    # mbmre = flip(flip(nii,1),2) then permute [2 1 3], so dim1 = -j, dim2 = -i, dim3 = k.
    to_mbmre = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, 1]], float)
    out = {"fa": fa, "md": md, "evals": evals}
    for n in range(3):
        v = evecs[..., :, n]
        out[f"v{n + 1}_frame-nifti"] = v
        out[f"v{n + 1}_frame-motion"] = v @ motion2vox  # rows: v_XYZ = M^T v_ijk
        out[f"v{n + 1}_frame-mbmre"] = v @ to_mbmre.T
    info = {"tensor": tens[0], "pull": pull, "R": R, "stem": stem}
    info.update(motion_to_voxel=motion2vox, motion_to_voxel_source=m_source)
    return out, mre_ref, info


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("bids")
    ap.add_argument("sub")
    ap.add_argument("ses")
    ap.add_argument("run", type=int)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    sub, ses = a.sub.removeprefix("sub-"), a.ses.removeprefix("ses-")
    maps, ref, info = dti_to_mre(a.bids, sub, ses, a.run)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = str(Path(info["tensor"]).relative_to(a.bids))
    for name, arr in maps.items():
        param, _, frame = name.partition("_frame-")
        ent = f"param-{param}" + (f"_frame-{frame}" if frame else "")
        f = out / f"{info['stem']}_space-MRE_model-tensor_{ent}_dwimap.nii.gz"
        nib.save(nib.Nifti1Image(np.asarray(arr, np.float32), ref.affine), f)
        meta = {
            "Description": f"DTI {param} on the MRE grid of {info['stem']} "
            "(tensor resampled trilinearly, rotated, re-decomposed)",
            "Sources": [src],
            "SpatialReference": f"derivatives/elphy/sub-{sub}/ses-{ses}/mre/"
            f"{info['stem']}_space-MRE_desc-final_mask.nii.gz",
        }
        if param == "md" or param == "evals":
            meta["Units"] = "mm^2/s"
        if frame == "nifti":
            meta["VectorFrame"] = (
                "components along the MRE NIfTI voxel axes i, j, k; sign arbitrary"
            )
        if frame == "motion":
            meta["VectorFrame"] = (
                "components in the basis of the encoded motions X, Y, Z (wavefield "
                "EncodingDirectionLabels): v_XYZ = MotionToVoxelMatrix^T v_ijk; "
                "sign arbitrary"
            )
            meta["MotionToVoxelMatrix"] = np.asarray(info["motion_to_voxel"]).tolist()
            meta["MotionToVoxelSource"] = info["motion_to_voxel_source"]
        if frame == "mbmre":
            meta["VectorFrame"] = (
                "components along mbmre_for_inversion.mat array dims 1, 2, 3 (spatial "
                "axes; spatial grid left in NIfTI order). Not the Xmotion/Ymotion/Zmotion "
                "basis: use frame-motion with those. Sign arbitrary"
            )
        f.with_name(f.name.replace(".nii.gz", ".json")).write_text(json.dumps(meta, indent=2))
        print("wrote", f.name)


if __name__ == "__main__":
    main()
