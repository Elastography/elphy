"""BIDS layout and draft MRE metadata for elphy datasets.

There is no BIDS extension for MR elastography yet.  This module fixes the
layout elphy reads and writes, and the metadata it needs, as a working
draft toward one (following the qMRI-BIDS, BEP001, precedent)::

    <bids>/
      sub-<label>/[ses-<label>/]mre/
        <prefix>.json                       run metadata (MRE_RUN_FIELDS)
        <prefix>_magnitude.nii.gz
        <prefix>_mask.nii.gz
        <prefix>_u{x,y,z}_{real,imag}.nii.gz complex first-harmonic wavefield
      sourcedata/sub-<label>/[ses-<label>/]mre/
        <prefix>_phase.nii.gz               [x, y, z, offset, direction] phase
        <prefix>_phase.json                 phase metadata (MRE_PHASE_FIELDS)
      derivatives/<pipeline>/...

``<prefix>`` is e.g. ``sub-01_ses-A_run-1``.

The run-level ``mre`` files hold the *processed* wavefield: the complex
amplitude of motion at the drive frequency, one per direction.  The
per-offset phase it came from is not recoverable from it in full (only its
first harmonic is, via :func:`elphy.wavefield.harmonic_to_offsets`), so the
phase is kept as ``sourcedata``.  Phase is stored *after* image
reconstruction and polarity combination, and ``PhaseUnwrapped`` records
whether it has also been spatially unwrapped.

Metadata fields
---------------
Field names follow BIDS conventions (CamelCase, SI-style units stated in the
definition).  :data:`MRE_RUN_FIELDS` and :data:`MRE_PHASE_FIELDS` map each
field to its description; :func:`validate_mre_metadata` checks a sidecar.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

from .export import _jsonable

__all__ = [
    "BidsMRE",
    "find_bids_mre",
    "MRE_RUN_FIELDS",
    "MRE_PHASE_FIELDS",
    "PHASE_DIMENSIONS",
    "validate_mre_metadata",
    "write_mre_sidecar",
    "read_mre_sidecar",
    "load_bids_wavefield",
    "bids_wavefield_offsets",
    "export_phase_sourcedata",
    "load_phase_sourcedata",
]

#: Run-level fields (``mre/<prefix>.json``), with descriptions.
MRE_RUN_FIELDS = {
    "VibrationFrequency": "Mechanical drive frequency in Hz (a list for multifrequency runs).",
    "NumberOfPhaseOffsets": "Number of phase offsets (snapshots) acquired per vibration cycle.",
    "WavefieldUnits": 'Units of the u{x,y,z} wavefield: "rad" (unwrapped phase) or "um".',
    "WavefieldTemporalHarmonic": (
        "Temporal harmonic stored in the wavefield (1 = drive frequency)."
    ),
    "TemporalOffsetsReversed": (
        "Whether the offset axis was reversed before the temporal FFT "
        "(conjugating the wavefield; elphy.wavefield.temporal_harmonic flip=)."
    ),
    "MotionEncodingSensitivity": (
        "Phase per displacement of the motion encoding in rad/um, to convert "
        "between phase and displacement."
    ),
}

#: Phase sourcedata fields (``sourcedata/.../mre/<prefix>_phase.json``).
MRE_PHASE_FIELDS = {
    "VibrationFrequency": MRE_RUN_FIELDS["VibrationFrequency"],
    "NumberOfPhaseOffsets": MRE_RUN_FIELDS["NumberOfPhaseOffsets"],
    "PhaseUnwrapped": (
        "Whether the phase has been spatially unwrapped (false = wrapped to (-pi, pi])."
    ),
    "PhaseUnwrappingMethod": 'How it was unwrapped, e.g. "elphy.unwrap_field (skimage)".',
    "PolarityCombined": (
        "Whether positive/negative motion-encoding polarities were combined "
        "(elphy.combine_encodings), cancelling static background phase."
    ),
    "Units": 'Units of the phase values; "rad".',
    "DimensionOrder": "Axis labels of the phase array.",
}

#: Axis order of the phase sourcedata array.
PHASE_DIMENSIONS = ("x", "y", "z", "offset", "direction")


@dataclass(frozen=True)
class BidsMRE:
    """One MRE run in a BIDS dataset (see :func:`find_bids_mre`).

    Attributes
    ----------
    prefix : str
        Filename prefix shared by the run's files, e.g. ``"sub-01_ses-A_run-1"``.
    directory : str
        The run's ``mre`` directory.
    subdir : str
        ``directory`` relative to the dataset root, e.g. ``"sub-01/ses-A/mre"``.
    """

    prefix: str
    directory: str
    subdir: str

    def path(self, suffix):
        """Path of the run's ``<prefix>_<suffix>.nii.gz`` file."""
        return os.path.join(self.directory, f"{self.prefix}_{suffix}.nii.gz")


def _labels(values, entity):
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    return {v if v.startswith(f"{entity}-") else f"{entity}-{v}" for v in values}


def find_bids_mre(bids_dir, participant_label=None, session_label=None):
    """List the MRE runs with a ``_magnitude`` image in a BIDS dataset.

    Searches ``sub-*/mre`` and ``sub-*/ses-*/mre`` (not ``derivatives``).

    Parameters
    ----------
    bids_dir : str or path-like
        BIDS dataset root.
    participant_label, session_label : str or sequence of str, optional
        Restrict to these subjects / sessions (with or without the ``sub-`` /
        ``ses-`` prefix).

    Returns
    -------
    list of BidsMRE
        Sorted by prefix.
    """
    import glob

    root = os.path.abspath(os.fspath(bids_dir))
    subs = _labels(participant_label, "sub")
    sess = _labels(session_label, "ses")
    runs = []
    for pattern in ("sub-*/mre/*_magnitude.nii.gz", "sub-*/ses-*/mre/*_magnitude.nii.gz"):
        for p in glob.glob(os.path.join(root, pattern)):
            subdir = os.path.relpath(os.path.dirname(p), root)
            parts = subdir.split(os.sep)
            if subs is not None and parts[0] not in subs:
                continue
            if sess is not None and (len(parts) < 3 or parts[1] not in sess):
                continue
            prefix = os.path.basename(p)[: -len("_magnitude.nii.gz")]
            runs.append(BidsMRE(prefix, os.path.dirname(p), subdir))
    return sorted(runs, key=lambda r: r.prefix)


_REQUIRED = {
    "run": ("VibrationFrequency", "NumberOfPhaseOffsets"),
    "phase": ("VibrationFrequency", "NumberOfPhaseOffsets", "PhaseUnwrapped"),
}


def validate_mre_metadata(meta, kind="run"):
    """Check an MRE sidecar dict; return a list of problems (empty if valid).

    Parameters
    ----------
    meta : dict
        Sidecar contents.
    kind : {"run", "phase"}
        Which sidecar: run-level ``mre/<prefix>.json`` or phase
        ``sourcedata`` ``<prefix>_phase.json``.
    """
    if kind not in _REQUIRED:
        raise ValueError(f"kind must be one of {sorted(_REQUIRED)}")
    problems = [f"missing required field {k}" for k in _REQUIRED[kind] if k not in meta]
    freq = meta.get("VibrationFrequency")
    if freq is not None and not all(
        isinstance(f, (int, float)) and f > 0 for f in np.atleast_1d(freq).tolist()
    ):
        problems.append("VibrationFrequency must be a positive number (Hz) or list of them")
    n = meta.get("NumberOfPhaseOffsets")
    if n is not None and not (isinstance(n, int) and n >= 1):
        problems.append("NumberOfPhaseOffsets must be a positive integer")
    if "PhaseUnwrapped" in meta and not isinstance(meta["PhaseUnwrapped"], bool):
        problems.append("PhaseUnwrapped must be true or false")
    if meta.get("PhaseUnwrapped") and not meta.get("PhaseUnwrappingMethod"):
        problems.append("PhaseUnwrappingMethod should be given when PhaseUnwrapped is true")
    units = meta.get("WavefieldUnits")
    if units is not None and units not in ("rad", "um"):
        problems.append('WavefieldUnits must be "rad" or "um"')
    return problems


def write_mre_sidecar(path, update=True, **fields):
    """Write (or update) an MRE JSON sidecar.

    Parameters
    ----------
    path : str or path-like
        Sidecar path, e.g. ``.../mre/sub-01_ses-A_run-1.json``.
    update : bool
        Merge into an existing sidecar instead of replacing it.
    **fields
        Metadata fields (see :data:`MRE_RUN_FIELDS`); ``None`` values are
        skipped.

    Returns
    -------
    dict
        The sidecar contents written.
    """
    path = os.fspath(path)
    meta = {}
    if update and os.path.exists(path):
        with open(path) as f:
            meta = json.load(f)
    meta.update({k: _jsonable(v) for k, v in fields.items() if v is not None})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return meta


def read_mre_sidecar(path):
    """Read an MRE JSON sidecar (``{}`` if it does not exist)."""
    path = os.fspath(path)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def load_bids_wavefield(run):
    """Load the complex wavefield and run metadata of one BIDS MRE run.

    Parameters
    ----------
    run : BidsMRE
        A run from :func:`find_bids_mre`.

    Returns
    -------
    field : numpy.ndarray
        Complex wavefield ``[x, y, z, direction]`` (``u_x, u_y, u_z``).
    voxel_size : tuple of float
        Voxel spacing in mm.
    meta : dict
        Contents of ``<prefix>.json`` (``{}`` if absent).
    """
    import nibabel as nib

    comps = []
    for c in ("x", "y", "z"):
        re_img = nib.load(run.path(f"u{c}_real"))
        im = np.asarray(nib.load(run.path(f"u{c}_imag")).dataobj, dtype=float)
        comps.append(np.asarray(re_img.dataobj, dtype=float) + 1j * im)
    meta = read_mre_sidecar(os.path.join(run.directory, f"{run.prefix}.json"))
    return np.stack(comps, axis=-1), tuple(re_img.header.get_zooms()[:3]), meta


def bids_wavefield_offsets(run, n_offsets=None):
    """Resynthesize per-offset snapshots from a BIDS run's wavefield.

    Uses ``NumberOfPhaseOffsets`` and ``TemporalOffsetsReversed`` from the
    run's sidecar (see :func:`elphy.wavefield.harmonic_to_offsets` for what
    is and is not recovered).

    Parameters
    ----------
    run : BidsMRE
        A run from :func:`find_bids_mre`.
    n_offsets : int, optional
        Override the sidecar's ``NumberOfPhaseOffsets``.

    Returns
    -------
    snapshots : numpy.ndarray
        Real ``[x, y, z, offset, direction]`` array, in ``WavefieldUnits``.
    meta : dict
        The run's sidecar.
    """
    from .wavefield import harmonic_to_offsets

    field, _, meta = load_bids_wavefield(run)
    n = n_offsets or meta.get("NumberOfPhaseOffsets")
    if not n:
        raise ValueError(
            f"{run.prefix}: NumberOfPhaseOffsets is not in {run.prefix}.json; "
            "add it (elphy mre-sidecar) or pass n_offsets"
        )
    flip = bool(meta.get("TemporalOffsetsReversed", False))
    return harmonic_to_offsets(field, int(n), offset_axis=3, flip=flip), meta


def export_phase_sourcedata(
    directory,
    prefix,
    phase,
    voxel_size,
    vibration_frequency,
    unwrapped,
    unwrapping_method=None,
    polarity_combined=True,
    affine=None,
    **extra,
):
    """Write post-reconstruction phase as BIDS ``sourcedata`` with its sidecar.

    Parameters
    ----------
    directory : str or path-like
        ``<bids>/sourcedata/sub-<label>/[ses-<label>/]mre``.
    prefix : str
        Run prefix, e.g. ``"sub-01_ses-A_run-1"``.
    phase : array_like
        Phase in radians, ``[x, y, z, offset, direction]`` (see
        :data:`PHASE_DIMENSIONS`), e.g. the output of
        :func:`elphy.wavefield.combine_encodings` and, if ``unwrapped``,
        :func:`elphy.wavefield.unwrap_field`.
    voxel_size : float or sequence of float
        Spacing in mm (used when ``affine`` is not given).
    vibration_frequency : float or sequence of float
        Drive frequency in Hz.
    unwrapped : bool
        Whether ``phase`` has been spatially unwrapped.
    unwrapping_method : str, optional
        Required when ``unwrapped`` is true.
    polarity_combined : bool
        Whether motion-encoding polarities were combined.
    affine : array_like, optional
        4x4 affine; default a diagonal one from ``voxel_size``, matching
        elphy's other NIfTI exporters.
    **extra
        Additional sidecar fields.

    Returns
    -------
    list of str
        The NIfTI and JSON paths written.
    """
    import nibabel as nib

    from .export import _affine, _as_spacing

    phase = np.asarray(phase, dtype=np.float32)
    if phase.ndim != len(PHASE_DIMENSIONS):
        raise ValueError(f"phase must be 5-D {list(PHASE_DIMENSIONS)}, got shape {phase.shape}")
    meta = {
        "VibrationFrequency": _jsonable(vibration_frequency),
        "NumberOfPhaseOffsets": int(phase.shape[3]),
        "PhaseUnwrapped": bool(unwrapped),
        "PhaseUnwrappingMethod": unwrapping_method,
        "PolarityCombined": bool(polarity_combined),
        "Units": "rad",
        "DimensionOrder": list(PHASE_DIMENSIONS),
        **extra,
    }
    meta = {k: v for k, v in meta.items() if v is not None}
    problems = validate_mre_metadata(meta, "phase")
    if problems:
        raise ValueError("; ".join(problems))

    directory = os.fspath(directory)
    os.makedirs(directory, exist_ok=True)
    aff = np.asarray(affine) if affine is not None else _affine(_as_spacing(voxel_size))
    nii = os.path.join(directory, f"{prefix}_phase.nii.gz")
    nib.save(nib.Nifti1Image(phase, aff), nii)
    side = os.path.join(directory, f"{prefix}_phase.json")
    write_mre_sidecar(side, update=False, **meta)
    return [nii, side]


def load_phase_sourcedata(path, unwrap=False, mask=None):
    """Load phase ``sourcedata`` and its sidecar.

    Parameters
    ----------
    path : str or path-like
        ``<prefix>_phase.nii.gz``.
    unwrap : bool
        Spatially unwrap the phase with :func:`elphy.wavefield.unwrap_field`
        if the sidecar says it is still wrapped.  The returned metadata is
        updated to match.
    mask : array_like of bool, optional
        Spatial mask for unwrapping.

    Returns
    -------
    phase : numpy.ndarray
        ``[x, y, z, offset, direction]`` phase in radians.
    voxel_size : tuple of float
        Spacing in mm.
    meta : dict
        Sidecar contents.
    """
    import nibabel as nib

    from .wavefield import unwrap_field

    path = os.fspath(path)
    img = nib.load(path)
    phase = np.asarray(img.dataobj, dtype=float)
    meta = read_mre_sidecar(path[: -len(".nii.gz")] + ".json")
    if unwrap and not meta.get("PhaseUnwrapped", False):
        phase = unwrap_field(phase, mask=mask)
        meta = {
            **meta,
            "PhaseUnwrapped": True,
            "PhaseUnwrappingMethod": "elphy.unwrap_field (skimage)",
        }
    return phase, tuple(img.header.get_zooms()[:3]), meta
