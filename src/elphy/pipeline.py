"""BIDS MRE processing: the Python port of ``proc_mbmre_lr_1.m`` + ``proc_mbmre_2.m``.

:func:`process_bids_mre` reads a run written by BPSMatlab's
``recon_lr/proc_mbmre_lr_bids.m`` (see :func:`elphy.io.load_bids_mre`) and
writes a BIDS derivative dataset at ``<bids_root>/derivatives/<pipeline_name>/``,
without FSL. Every NIfTI keeps the source image's affine and header, so it
overlays the raw ``_MREref``/``_part-phase_MRE`` images voxel for voxel,
and every NIfTI has a JSON sidecar.

MATLAB outputs and their derivative equivalents (``<stem>`` is
``sub-<sub>_ses-<ses>_run-<run>``):

==========================================  =================================================
MATLAB                                      Derivative
==========================================  =================================================
``mre_raw.nii``, ``imgraw_mbmre.mat``       raw ``<stem>_part-phase_MRE`` / ``_part-mag_MRE``
``t2stack.nii``, ``t2stack*.mat``           raw ``<stem>_MREref``
``t2bet_mask`` / ``t2mask.nii`` (bet2)      ``<stem>_space-MRE_desc-brain_mask``
``t2bet.nii`` (bet2 brain image)            ``<stem>_space-MRE_desc-brain_MREref``
``t2mask_erode.nii``, ``t2mask_bet.mat``    ``<stem>_space-MRE_desc-eroded_mask``
``maskx.nii`` (ITK-SNAP-editable),          ``<stem>_space-MRE_desc-final_mask``
``t2mask_final.mat``, ``mre_mask.nii``
``maskx_prev.nii``                          ``<stem>_space-MRE_desc-finalprev_mask``
``t2mask.nii`` (``t2stack .* maskx``)       ``<stem>_space-MRE_desc-masked_MREref``
``mre_phs.nii`` (masked wrapped phase)      ``<stem>_part-phase_space-MRE_desc-masked_MRE``
``mre_output.nii``,                         ``<stem>_part-phase_space-MRE_desc-unwrapped_MRE``
``mreimages_unwrap.mat``
``disp.mat``                                ``<stem>_space-MRE_desc-displacement_MRE``
``Xmotion``/``Ymotion``/``Zmotion``         ``<stem>_part-real_space-MRE_desc-wavefield_MRE``,
(``mbmre_for_inversion.mat``)               ``<stem>_part-imag_space-MRE_desc-wavefield_MRE``
``mreParams`` (FOV, freq, ``oss_snr``)      the ``_desc-wavefield_MRE`` JSON sidecars
``oss_snr_filter.m`` SNR map                ``<stem>_space-MRE_desc-osssnr_MRE``
==========================================  =================================================

``mre_mag.nii`` (``t2stack`` repeated once per volume, an input to
``prelude`` only) has no counterpart; ``_MREref`` holds the same image.

Masking workflow (``maskx.nii`` in MATLAB): the first run seeds
``desc-final_mask`` from ``desc-eroded_mask``. Edit that file in ITK-SNAP
and rerun with ``overwrite=True``; the edited mask is kept and used for
unwrapping and the wavefield. ``replace_mask=True`` (MATLAB ``replacex``)
reseeds it from the new eroded mask, keeping the old one as
``desc-finalprev_mask``.
"""

from __future__ import annotations

import json
import os
import shutil
import warnings

import numpy as np

from .motion_axes import (
    DEFAULT_MOTION_TO_VOXEL,
    DEFAULT_MOTION_TO_VOXEL_SOURCE,
    check_motion_axes,
    motion_to_voxel_matrix,
    to_voxel_components,
)

__all__ = [
    "process_bids_mre",
    "phase_scale_from_metadata",
]

#: ``MotionEncodingGradient`` sidecar fields read by
#: :func:`phase_scale_from_metadata`, with descriptions.
MEG_FIELDS = {
    "AmplitudeMilliTeslaPerMeter": "Peak MEG amplitude in mT/m.",
    "RampMicroseconds": "Ramp time of each MEG lobe in microseconds.",
    "Shape": 'Lobe layout: "flow_compensated" or "bipolar" (elphy.wavefield.MEG_SHAPES).',
    "RasterMicroseconds": "Gradient raster time in microseconds.",
    "NumberOfBlocks": (
        "MEG blocks whose phase adds, e.g. 2 for a spin echo with one block on "
        "each side of the refocusing pulse."
    ),
    "FrequencyHz": "MEG frequency in Hz (optional; default the vibration frequency).",
    "NumberOfPeriods": "MEG periods per block (optional; default 1).",
}

_BIDS_VERSION = "1.10.0"
_CODE_URL = "https://github.com/Elastography/elphy"


def _write_json(path, obj):
    from .export import _jsonable

    with open(path, "w") as f:
        json.dump(_jsonable(obj), f, indent=2)
        f.write("\n")


def _ensure_derivative_dataset(deriv_root, pipeline_name):
    """Create ``dataset_description.json`` and ``.bidsignore`` if missing."""
    from . import __version__

    os.makedirs(deriv_root, exist_ok=True)
    desc = os.path.join(deriv_root, "dataset_description.json")
    if not os.path.exists(desc):
        _write_json(
            desc,
            {
                "Name": f"{pipeline_name} MRE derivatives",
                "BIDSVersion": _BIDS_VERSION,
                "DatasetType": "derivative",
                "GeneratedBy": [{"Name": "elphy", "Version": __version__, "CodeURL": _CODE_URL}],
                "DatasetLinks": {"raw": "../../"},
            },
        )
    # BIDS has no MRE datatype yet; keep the validator from rejecting mre/.
    ignore = os.path.join(deriv_root, ".bidsignore")
    line = "**/mre/"
    existing = []
    if os.path.exists(ignore):
        with open(ignore) as f:
            existing = [ln.strip() for ln in f]
    if line not in existing:
        with open(ignore, "a") as f:
            f.write(line + "\n")


#: ``space-`` label of the derivative names: the MRE acquisition's own grid.
SPACE = "MRE"


def derivative_name(stem, entities_suffix, space=SPACE):
    """BIDS name of a derivative of ``stem`` (without extension).

    ``entities_suffix`` lists the derivative's own entities and its suffix,
    e.g. ``"part-phase_desc-unwrapped_MRE"``. A ``space-`` entity is added and
    the entities are put in BIDS order, ``part`` before ``space`` before
    ``desc``, as in elphy's ``mbmre2nifti``/``nli2nifti --bids`` names::

        sub-01_ses-A_run-1_part-phase_space-MRE_desc-unwrapped_MRE
    """
    *entities, suffix = entities_suffix.split("_")
    order = {"part": 0, "space": 1, "desc": 2}
    ents = [e for e in entities if not e.startswith("space-")] + [f"space-{space}"]
    ents.sort(key=lambda e: order.get(e.split("-", 1)[0], -1))
    return "_".join([stem, *ents, suffix])


class _Writer:
    """Writes NIfTI + JSON pairs that share the source run's affine/header."""

    def __init__(self, data, out_dir, deriv_root):
        self.data = data
        self.out_dir = out_dir
        self.deriv_root = deriv_root
        self.written = []

    def path(self, entities_suffix):
        name = derivative_name(self.data.stem, entities_suffix)
        return os.path.join(self.out_dir, name + ".nii.gz")

    def uri(self, path):
        rel = os.path.relpath(path, self.deriv_root).replace(os.sep, "/")
        return f"bids::{rel}"

    def save(self, entities_suffix, arr, dtype, sidecar, description):
        import nibabel as nib

        path = self.path(entities_suffix)
        arr = np.asarray(arr)
        src = self.data.reference_header if arr.ndim == 3 else self.data.phase_header
        hdr = src.copy()
        img = nib.Nifti1Image(arr.astype(dtype), self.data.affine, header=hdr)
        img.set_data_dtype(dtype)
        img.header.set_slope_inter(1.0, 0.0)
        img.header["descrip"] = description[:79].encode()
        nib.save(img, path)
        _write_json(path[: -len(".nii.gz")] + ".json", sidecar)
        self.written += [path, path[: -len(".nii.gz")] + ".json"]
        return path


def _load_mask(path, shape, affine):
    import nibabel as nib

    img = nib.load(path)
    mask = np.asarray(img.dataobj) > 0
    if mask.shape != tuple(shape):
        raise ValueError(f"mask {path} has shape {mask.shape}, expected {tuple(shape)}")
    if not np.allclose(img.affine, affine, atol=1e-3):
        warnings.warn(
            f"affine of {path} differs from the source run; using its voxels as-is",
            stacklevel=3,
        )
    return mask


def _oss_snr_physical(unwrapped, mask, motion_to_voxel, voxel_size_mm):
    """OSS-SNR and per-voxel map of the unwrapped phase, in the physical frame.

    The encoded motions are one vector: ``motion_to_voxel`` (3 x 3, columns
    in the direction-axis label order; see :mod:`elphy.motion_axes`) maps
    it to components along the NIfTI voxel axes, so each strain term pairs
    a displacement component with the derivative along the same physical
    axis. The octahedral shear strain is rotation-invariant, so any
    consistent frame gives the same value; a component paired with the
    wrong axis does not.

    As in ``oss_snr_filter.m``, each offset volume's spatial mean within
    the mask is removed first, so uniform per-volume phase offsets (from
    unwrapping or bulk motion) do not count as noise. The ratio is
    unchanged by the phase-to-displacement scale and the offset flip.
    Returns the scalar OSS-SNR and the per-voxel map.
    """
    from .strain import motion_noise_amplitude, oss_snr
    from .wavefield import remove_volume_mean, temporal_harmonic

    M = np.asarray(motion_to_voxel, dtype=float)
    centred = remove_volume_mean(unwrapped, mask)
    amp = temporal_harmonic(centred, offset_axis=3)
    noise = motion_noise_amplitude(centred, amp, offset_axis=3)
    # Noise amplitudes are unsigned: a signed permutation only reorders them.
    amp = to_voxel_components(amp, M, direction_axis=3)
    noise = to_voxel_components(noise, np.abs(M), direction_axis=3)
    snr, snr_map = oss_snr(
        amp, noise, tuple(voxel_size_mm), mask=mask, direction_axis=3, return_distribution=True
    )
    return float(snr), snr_map


def phase_scale_from_metadata(meta):
    """Displacement per radian of phase (um/rad) from an MRE sidecar.

    Builds the motion-encoding gradient described by the sidecar's
    ``MotionEncodingGradient`` (see :data:`MEG_FIELDS`) with
    :func:`elphy.wavefield.meg_waveform`, and returns ``1e6 / k`` for its
    efficiency ``k`` (:func:`elphy.wavefield.meg_encoding_efficiency`) at
    ``VibrationFrequencyHz``.  When ``PolarityCombined`` is true the phase is
    the difference of the two encoding polarities, which doubles ``k``.

    Parameters
    ----------
    meta : dict
        Raw ``_MRE.json`` sidecar contents.

    Returns
    -------
    float
        Scale in micrometres per radian.

    Raises
    ------
    ValueError
        If a required field is missing.
    """
    from .wavefield import meg_encoding_efficiency, meg_waveform

    meg = meta.get("MotionEncodingGradient")
    if not isinstance(meg, dict):
        raise ValueError("sidecar has no MotionEncodingGradient")
    required = (
        "AmplitudeMilliTeslaPerMeter",
        "RampMicroseconds",
        "Shape",
        "RasterMicroseconds",
        "NumberOfBlocks",
    )
    missing = [k for k in required if k not in meg]
    if missing:
        raise ValueError(f"MotionEncodingGradient is missing {', '.join(missing)}")
    if "PolarityCombined" not in meta:
        raise ValueError("sidecar has no PolarityCombined")
    freq = float(meta["VibrationFrequencyHz"])
    raster_s = float(meg["RasterMicroseconds"]) * 1e-6
    _, gradient = meg_waveform(
        float(meg.get("FrequencyHz", freq)),
        float(meg["AmplitudeMilliTeslaPerMeter"]) * 1e-3,
        float(meg["RampMicroseconds"]) * 1e-6,
        raster_s=raster_s,
        shape=meg["Shape"],
        n_periods=int(meg.get("NumberOfPeriods", 1)),
    )
    repeats = float(meg["NumberOfBlocks"]) * (2.0 if meta["PolarityCombined"] else 1.0)
    return 1e6 / meg_encoding_efficiency(gradient, raster_s, freq, repeats=repeats)


def process_bids_mre(
    bids_root,
    sub,
    ses,
    run=1,
    *,
    pipeline_name="elphy",
    mask_method="median_otsu",
    mask_kwargs=None,
    erode=1,
    erode_radius=2,
    replace_mask=False,
    mask_only=False,
    overwrite=False,
    displacement_units=None,
    phase_scale=None,
    remove_mean=False,
    motion_to_voxel=None,
    check_axes=True,
):
    """Mask, unwrap, and build the displacement wavefield for one BIDS MRE run.

    Python/FSL-free port of ``proc_mbmre_lr_1.m`` followed by
    ``proc_mbmre_2.m``; see the module docstring for the output files.

    Steps:

    1. :func:`elphy.mask.brain_mask` on ``_MREref`` (``bet2``) and
       :func:`elphy.mask.erode_inplane` (``imerode``).
    2. ``desc-final_mask``: seeded from the eroded mask, or the existing
       (possibly hand-edited) file.
    3. :func:`elphy.wavefield.unwrap_field` on the masked phase
       (``prelude``), NaNs set to ``0`` first, then
       :func:`elphy.wavefield.correct_offset_wraps` to put all offsets of
       a direction on one ``2*pi`` branch (optionally
       :func:`elphy.wavefield.remove_volume_mean`; see ``remove_mean``).
    4. Offsets reversed when the sidecar's ``OffsetsReversed`` is true,
       scaled to micrometres (``disp``): ``phase_scale`` if given, else
       the sidecar's ``PhaseToDisplacementScale``, else
       :func:`phase_scale_from_metadata`.
    5. :func:`elphy.wavefield.temporal_harmonic` (``fft(...)/(nj/2)``,
       2nd bin), reordered to X, Y, Z components.
    6. :func:`elphy.strain.oss_snr` (``oss_snr_filter.m``; see Notes).

    Parameters
    ----------
    bids_root : str or path-like
        Root of the raw BIDS dataset.
    sub, ses : str
        Subject and session labels, with or without prefixes.
    run : int, optional
        Run index (default ``1``).
    pipeline_name : str, optional
        Derivative dataset directory name under ``derivatives/``
        (default ``"elphy"``).
    mask_method : str, optional
        Passed to :func:`elphy.mask.brain_mask` (default
        ``"median_otsu"``). ``"nnunet"`` uses the pre-trained nnU-Net
        model of :mod:`elphy.masking` on ``_MREref``; the voxel size is
        taken from the image header. That model predicts the final brain
        mask directly, so consider ``erode=0`` with it.
    mask_kwargs : dict, optional
        Extra keyword arguments for the masking method.
    erode : int, optional
        Number of in-plane erosions (MATLAB ``erodes``; default ``1``).
    erode_radius : int, optional
        Diamond radius of each erosion (default ``2``).
    replace_mask : bool, optional
        Reseed ``desc-final_mask`` even if it exists, keeping the old one
        as ``desc-finalprev_mask`` (MATLAB ``replacex``). Default ``False``.
    mask_only : bool, optional
        Stop after the masks (the ``proc_mbmre_lr_1.m`` stage), e.g. to
        edit ``desc-final_mask`` before unwrapping. Default ``False``.
    overwrite : bool, optional
        Replace existing outputs. ``desc-final_mask`` is never overwritten
        by this flag; use ``replace_mask``. Default ``False``.
    displacement_units : str, optional
        ``Units`` written to the displacement and wavefield sidecars (e.g.
        ``"um"``), i.e. the units of phase (rad) times
        ``PhaseToDisplacementScale``. Omitted when ``None`` (default).
    remove_mean : bool, optional
        Also subtract each offset volume's spatial mean within the mask
        from the unwrapped phase before the displacement and wavefield
        (as ``oss_snr_filter.m`` does for the OSS-SNR). This removes
        non-``2*pi`` uniform offsets too, but also any real bulk motion.
        Default ``False``: only whole ``2*pi`` cycles are corrected.
    phase_scale : float, optional
        Displacement per radian of phase. Default: the sidecar's
        ``PhaseToDisplacementScale`` (older runs), else computed from its
        ``MotionEncodingGradient`` by :func:`phase_scale_from_metadata`.
    motion_to_voxel : dict, optional
        Voxel-axis vector (components along NIfTI i, j, k) of each encoded
        motion label, e.g. ``{"X": (0, 0, -1), "Y": (-1, 0, 0), "Z": (0, 1, 0)}``.
        Default: the raw sidecar's ``MotionToVoxelAxes``, else
        :data:`elphy.motion_axes.DEFAULT_MOTION_TO_VOXEL`. Written to every
        direction-indexed sidecar as ``MotionToVoxelMatrix`` (columns in
        that file's ``EncodingDirectionLabels`` order), so
        ``u_ijk = MotionToVoxelMatrix @ u``.
    check_axes : bool, optional
        Score the map with :func:`elphy.motion_axes.check_motion_axes`
        (wavefield ``MotionAxisCheck``) and warn when another map makes the
        wavefield more divergence-free. Default ``True``.

    Returns
    -------
    list of str
        Paths written (NIfTI and JSON), plus the derivative dataset files
        when newly created.

    Notes
    -----
    The OSS-SNR follows McGarry et al. (2011) via
    :func:`elphy.strain.oss_snr`, with the encoded motion rotated into the
    voxel frame by ``MotionToVoxelMatrix`` so strains are physical (the
    MATLAB ``oss_snr_filter.m``/``Strain_SNR.m`` frame flips X's sign, and
    earlier elphy paired X with array axis 0), after that script's
    per-volume spatial-mean removal. It omits the script's pre-filtering (``Strain_SNR``) and
    empirical ``1.35`` (and ``1/sqrt(2.5)`` for 4 offsets) factors, and
    fixes ``OSS_noise.m``'s z-derivative indexing, so values are not on
    the historical ``mreParams.oss_snr`` scale (they run about 2.5-4 times
    higher). The per-voxel map is written as ``desc-osssnr_MRE``.

    The wavefield components are the encoded X/Y/Z motions as stored, with
    no sign change for the axis flips of the NIfTI convention, matching
    ``Xmotion``/``Ymotion``/``Zmotion`` in ``mbmre_for_inversion.mat``.
    """
    from .io import load_bids_mre
    from .mask import brain_mask, erode_inplane
    from .wavefield import (
        correct_offset_wraps,
        remove_volume_mean,
        temporal_harmonic,
        unwrap_field,
    )

    data = load_bids_mre(bids_root, sub, ses, run)
    deriv_root = os.path.join(data.bids_root, "derivatives", pipeline_name)
    out_dir = os.path.join(deriv_root, f"sub-{data.sub}", f"ses-{data.ses}", "mre")
    w = _Writer(data, out_dir, deriv_root)

    planned = [
        "desc-brain_mask",
        "desc-brain_MREref",
        "desc-eroded_mask",
    ]
    if not mask_only:
        planned += [
            "desc-masked_MREref",
            "part-phase_desc-masked_MRE",
            "part-phase_desc-unwrapped_MRE",
            "desc-displacement_MRE",
            "part-real_desc-wavefield_MRE",
            "part-imag_desc-wavefield_MRE",
            "desc-osssnr_MRE",
        ]
    existing = [w.path(e) for e in planned if os.path.exists(w.path(e))]
    if existing and not overwrite:
        raise FileExistsError(
            f"{len(existing)} output(s) already exist, e.g. {existing[0]} "
            "(pass overwrite=True to replace them)"
        )

    created_dataset = not os.path.exists(os.path.join(deriv_root, "dataset_description.json"))
    _ensure_derivative_dataset(deriv_root, pipeline_name)
    os.makedirs(out_dir, exist_ok=True)
    if created_dataset:
        w.written += [
            os.path.join(deriv_root, "dataset_description.json"),
            os.path.join(deriv_root, ".bidsignore"),
        ]

    ref_uri = data.bids_uri("reference")
    phase_uri = data.bids_uri("phase")
    ref = np.nan_to_num(data.reference)

    # ---- proc_mbmre_lr_1.m: bet2 + imerode ----
    mask_kwargs = dict(mask_kwargs or {})
    if mask_method == "nnunet":
        mask_kwargs.setdefault("model", "brain-magnitude")
        auto = brain_mask(ref, method=mask_method, voxel_size=data.voxel_size_mm, **mask_kwargs)
    else:
        auto = brain_mask(ref, method=mask_method, **mask_kwargs)
    brain_path = w.save(
        "desc-brain_mask",
        auto,
        np.uint8,
        {
            "Type": "Brain",
            "Description": "Automatic brain mask of the MRE magnitude reference "
            "(replaces bet2 t2stack -m in proc_mbmre_lr_1.m).",
            "Sources": [ref_uri],
            "MaskMethod": mask_method,
            "MaskParameters": mask_kwargs,
        },
        "brain mask",
    )
    w.save(
        "desc-brain_MREref",
        ref * auto,
        np.float32,
        {
            "Description": "MRE magnitude reference within desc-brain_mask "
            "(bet2 brain image t2bet).",
            "Sources": [ref_uri, w.uri(brain_path)],
        },
        "brain-extracted MRE magnitude reference",
    )
    eroded = erode_inplane(auto, radius=erode_radius, iterations=erode)
    eroded_path = w.save(
        "desc-eroded_mask",
        eroded,
        np.uint8,
        {
            "Type": "Brain",
            "Description": "desc-brain_mask eroded in-plane with a diamond element "
            "(imerode(mask, strel('diamond', r)) in proc_mbmre_lr_1.m).",
            "Sources": [w.uri(brain_path)],
            "ErosionRadius": erode_radius,
            "ErosionIterations": erode,
        },
        "eroded brain mask",
    )

    final_path = w.path("desc-final_mask")
    if os.path.exists(final_path) and not replace_mask:
        final = _load_mask(final_path, ref.shape, data.affine)
    else:
        if os.path.exists(final_path):
            prev = w.path("desc-finalprev_mask")
            for src, dst in (
                (final_path, prev),
                (final_path[: -len(".nii.gz")] + ".json", prev[: -len(".nii.gz")] + ".json"),
            ):
                if os.path.exists(src):
                    shutil.copy2(src, dst)
                    w.written.append(dst)
        final = eroded
        w.save(
            "desc-final_mask",
            final,
            np.uint8,
            {
                "Type": "Brain",
                "Description": "Mask used for unwrapping and the wavefield (maskx.nii). "
                "Seeded from desc-eroded_mask; may have been edited by hand afterwards "
                "(e.g. in ITK-SNAP).",
                "Sources": [w.uri(eroded_path)],
            },
            "final MRE mask",
        )
    final_uri = w.uri(final_path)
    if mask_only:
        return w.written

    # ---- proc_mbmre_2.m ----
    meta = data.metadata
    labels = data.direction_labels
    if sorted(labels) != ["X", "Y", "Z"]:
        raise ValueError(f"EncodingDirectionLabels must be X, Y, Z in some order; got {labels}")
    reversed_offsets = bool(meta.get("OffsetsReversed", True))
    if phase_scale is not None:
        scale_source = "phase_scale argument"
    elif "PhaseToDisplacementScale" in meta:
        phase_scale = meta["PhaseToDisplacementScale"]
        scale_source = "PhaseToDisplacementScale in the MRE sidecar"
    else:
        try:
            phase_scale = phase_scale_from_metadata(meta)
        except ValueError as exc:
            raise ValueError(
                f"No phase-to-displacement scale: {exc}. Pass phase_scale, or write "
                "MotionEncodingGradient and PolarityCombined to the MRE sidecar."
            ) from exc
        scale_source = "computed from MotionEncodingGradient (elphy.phase_scale_from_metadata)"
        if displacement_units is None:
            displacement_units = "um"
    scale = float(phase_scale)
    freq = data.frequency_hz
    vox = data.voxel_size_mm
    nx, ny, nz, n_off, n_dir = data.phase.shape
    mask5 = final[:, :, :, None, None]

    common = {
        "VibrationFrequencyHz": freq,
        "VoxelSizeMM": vox,
        "MatrixSize": [nx, ny, nz],
    }

    if motion_to_voxel is not None:
        axes_source = "motion_to_voxel argument"
    elif "MotionToVoxelAxes" in meta:
        motion_to_voxel = meta["MotionToVoxelAxes"]
        axes_source = "MotionToVoxelAxes in the MRE sidecar"
    else:
        motion_to_voxel = DEFAULT_MOTION_TO_VOXEL
        axes_source = DEFAULT_MOTION_TO_VOXEL_SOURCE
    motion_to_voxel = {str(k).upper(): v for k, v in motion_to_voxel.items()}

    def axes_meta(order):
        return {
            "MotionToVoxelMatrix": motion_to_voxel_matrix(order, motion_to_voxel).tolist(),
            "MotionToVoxelSource": axes_source,
        }

    w.save(
        "desc-masked_MREref",
        ref * final,
        np.float32,
        {
            "Description": "MRE magnitude reference within desc-final_mask "
            "(t2mask.nii in proc_mbmre_2.m).",
            "Sources": [ref_uri, final_uri],
        },
        "masked MRE magnitude reference",
    )

    phase = np.nan_to_num(data.phase)
    w.save(
        "part-phase_desc-masked_MRE",
        phase * mask5,
        np.float32,
        {
            "Description": "Wrapped MRE phase within desc-final_mask (mre_phs.nii).",
            "Sources": [phase_uri, final_uri],
            "Units": "rad",
            "DimensionLabels": ["x", "y", "z", "offset", "direction"],
            "EncodingDirectionLabels": labels,
            **axes_meta(labels),
            "OffsetsReversed": reversed_offsets,
            **common,
        },
        "masked wrapped MRE phase (rad)",
    )

    unwrapped, cycles = correct_offset_wraps(unwrap_field(phase, mask=final), final)
    if remove_mean:
        unwrapped = remove_volume_mean(unwrapped, final)
    offset_correction = {
        "OffsetWrapCorrection": "Whole 2*pi cycles removed per offset volume so each "
        "direction's offsets share one branch (elphy.wavefield.correct_offset_wraps).",
        "OffsetWrapCycles": cycles.tolist(),
        "VolumeMeanRemoved": bool(remove_mean),
    }
    unwrapped_path = w.save(
        "part-phase_desc-unwrapped_MRE",
        unwrapped,
        np.float32,
        {
            "Description": "Spatially unwrapped MRE phase within desc-final_mask "
            "(mre_output.nii from prelude in proc_mbmre_2.m).",
            "Sources": [phase_uri, final_uri],
            "Units": "rad",
            "DimensionLabels": ["x", "y", "z", "offset", "direction"],
            "EncodingDirectionLabels": labels,
            **axes_meta(labels),
            "OffsetsReversed": reversed_offsets,
            "UnwrappingMethod": "skimage.restoration.unwrap_phase (3-D, masked) "
            "via elphy.wavefield.unwrap_field",
            **offset_correction,
            **common,
        },
        "unwrapped MRE phase (rad)",
    )

    disp = (np.flip(unwrapped, axis=3) if reversed_offsets else unwrapped) * scale
    unit = {"Units": displacement_units} if displacement_units else {}
    w.save(
        "desc-displacement_MRE",
        disp,
        np.float32,
        {
            "Description": "Displacement per offset: unwrapped phase in "
            "chronological offset order times PhaseToDisplacementScale (disp.mat).",
            "Sources": [w.uri(unwrapped_path)],
            **unit,
            "DimensionLabels": ["x", "y", "z", "offset", "direction"],
            "EncodingDirectionLabels": labels,
            **axes_meta(labels),
            "OffsetsReversed": False,
            "PhaseToDisplacementScale": scale,
            "PhaseToDisplacementScaleSource": scale_source,
            **common,
        },
        "MRE displacement per offset",
    )

    harmonic = temporal_harmonic(disp, offset_axis=3)
    xyz = [labels.index(c) for c in ("X", "Y", "Z")]
    wave = np.take(harmonic, xyz, axis=3) * final[:, :, :, None]
    snr, snr_map = _oss_snr_physical(
        unwrapped, final, motion_to_voxel_matrix(labels, motion_to_voxel), vox
    )
    oss_method = (
        "elphy.strain.oss_snr (McGarry et al. 2011) on the unwrapped phase as a "
        "vector in the physical voxel frame (MotionToVoxelMatrix @ [X, Y, Z]), with "
        "oss_snr_filter.m's per-volume spatial-mean removal but without its "
        "pre-filtering and empirical 1.35 "
        "(1/sqrt(2.5) for 4 offsets) factors, so not on the scale of historical "
        "mreParams.oss_snr."
    )
    w.save(
        "desc-osssnr_MRE",
        snr_map,
        np.float32,
        {
            "Description": "Per-voxel octahedral shear strain SNR (signal OSS / "
            "propagated noise OSS); zero outside the mask interior.",
            "Sources": [w.uri(unwrapped_path), final_uri],
            "OSSSNR": snr,
            "OSSSNRMethod": oss_method,
            **common,
        },
        "MRE OSS-SNR map",
    )
    axis_check = {}
    if check_axes:
        M = motion_to_voxel_matrix("XYZ", motion_to_voxel)
        scores = check_motion_axes(wave, vox, final)
        chosen = next(r for r, Mi in scores if np.allclose(Mi, M) or np.allclose(Mi, -M))
        best, best_M = scores[0]
        is_best = bool(np.allclose(best_M, M) or np.allclose(best_M, -M))
        axis_check = {
            "MotionAxisCheck": {
                "Method": "elphy.motion_axes.check_motion_axes: RMS|div u|/RMS|curl u| in "
                "the eroded mask for every signed permutation map (lower is more physical)",
                "DivergenceCurlRatio": chosen,
                "BestDivergenceCurlRatio": best,
                "BestMotionToVoxelMatrix": best_M.tolist(),
                "MatrixIsBest": is_best,
            }
        }
        if not is_best:
            warnings.warn(
                f"{data.stem}: MotionToVoxelMatrix gives |div|/|curl| = {chosen:.3f}, but "
                f"{best_M.tolist()} gives {best:.3f}; check the motion-to-voxel map "
                "(motion_to_voxel argument or MotionToVoxelAxes in the sidecar).",
                stacklevel=2,
            )
    wave_meta = {
        "Sources": [w.uri(unwrapped_path), final_uri],
        **unit,
        "DimensionLabels": ["x", "y", "z", "direction"],
        "EncodingDirectionLabels": ["X", "Y", "Z"],
        "Harmonic": 1,
        "PhaseToDisplacementScale": scale,
        "PhaseToDisplacementScaleSource": scale_source,
        "FieldOfViewMM": [nx * vox[0], ny * vox[1], nz * vox[2]],
        "NumberOfOffsets": n_off,
        "OSSSNR": snr,
        "OSSSNRMethod": oss_method,
        **offset_correction,
        "AxisConvention": "Components are the encoded X/Y/Z motions as stored "
        "(Xmotion/Ymotion/Zmotion of mbmre_for_inversion.mat). The labels do not "
        "name image axes: the displacement vector along the NIfTI voxel axes i, j, k "
        "is MotionToVoxelMatrix @ [X, Y, Z].",
        **axes_meta(["X", "Y", "Z"]),
        **axis_check,
        **common,
    }
    for part, arr in (("real", wave.real), ("imag", wave.imag)):
        w.save(
            f"part-{part}_desc-wavefield_MRE",
            arr,
            np.float32,
            {
                "Description": f"{part.capitalize()} part of the complex first-harmonic "
                "displacement at the vibration frequency (fft over offsets / (n/2), "
                "2nd bin; Xmotion/Ymotion/Zmotion in proc_mbmre_2.m).",
                **wave_meta,
            },
            f"MRE wavefield ({part})",
        )

    return w.written
