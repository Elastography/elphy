"""One-page HTML overview of a processed BIDS MRE run, for quality control.

:func:`write_overview` reads a run written by ``proc_mbmre_lr_bids.m`` and
the derivatives :func:`elphy.pipeline.process_bids_mre` made from it, and
writes a single self-contained HTML file (figures embedded as PNG) with:

* the acquisition and processing parameters from the JSON sidecars;
* summary numbers: mask volume, OSS-SNR, wavefield amplitude per
  component, the share of mask voxels that unwrapping changed, and the
  motion-axis check;
* figures: the MRE reference with the brain and final masks, the wrapped
  and unwrapped phase of every offset and direction, the real part and
  amplitude of the wavefield, and the OSS-SNR map.

Images are shown in RAS orientation, neurological convention (the
subject's left on the left of the image), with in-plane views cropped to
the final mask. A missing derivative leaves its section out with a note,
so the overview also works after ``--mask-only``.

Needs matplotlib (``pip install elphy[report]``).
"""

from __future__ import annotations

import base64
import datetime as _dt
import html
import io as _io
import json
import os

import numpy as np

from .io import _bids_label
from .pipeline import SPACE, derivative_name

__all__ = ["write_overview", "overview_path"]

#: Views of :func:`_view`: name and the RAS axis held fixed.
_VIEWS = (("axial", 2), ("coronal", 1), ("sagittal", 0))
_MASK_COLOURS = {"final": "#ffd400", "brain": "#00c8ff"}


# ---------------------------------------------------------------------------
# Files


def overview_path(bids_root, sub, ses, run=1, pipeline_name="elphy"):
    """Default output path of :func:`write_overview`.

    ``<bids_root>/derivatives/<pipeline_name>/sub-<sub>/ses-<ses>/figures/
    sub-<sub>_ses-<ses>_run-<run>_overview.html``.
    """
    sub = _bids_label(sub, "sub")
    ses = _bids_label(ses, "ses")
    stem = f"sub-{sub}_ses-{ses}_run-{int(run)}"
    return os.path.join(
        os.path.abspath(os.fspath(bids_root)),
        "derivatives",
        pipeline_name,
        f"sub-{sub}",
        f"ses-{ses}",
        "figures",
        f"{stem}_overview.html",
    )


class _Run:
    """Paths, sidecars and RAS-oriented arrays of one run and its derivatives."""

    def __init__(self, bids_root, sub, ses, run, pipeline_name):
        self.sub = _bids_label(sub, "sub")
        self.ses = _bids_label(ses, "ses")
        self.run = int(run)
        self.bids_root = os.path.abspath(os.fspath(bids_root))
        self.stem = f"sub-{self.sub}_ses-{self.ses}_run-{self.run}"
        rel = os.path.join(f"sub-{self.sub}", f"ses-{self.ses}", "mre")
        self.raw_dir = os.path.join(self.bids_root, rel)
        self.deriv_root = os.path.join(self.bids_root, "derivatives", pipeline_name)
        self.deriv_dir = os.path.join(self.deriv_root, rel)
        self.missing = []

        ref = self.raw("MREref")
        if not os.path.exists(ref):
            raise FileNotFoundError(f"BIDS MRE reference not found: {ref}")
        import nibabel as nib

        img = nib.load(ref)
        self.ornt = nib.orientations.io_orientation(img.affine)
        zooms = img.header.get_zooms()[:3]
        self.vox = np.empty(3)
        for i, (axis, _) in enumerate(self.ornt):
            self.vox[int(axis)] = zooms[i]
        self.shape = img.shape[:3]
        self.reference = self._ras(img.get_fdata(dtype=np.float32))

    # paths ---------------------------------------------------------------
    def raw(self, suffix, ext=".nii.gz"):
        return os.path.join(self.raw_dir, f"{self.stem}_{suffix}{ext}")

    def deriv(self, entities_suffix, ext=".nii.gz"):
        name = derivative_name(self.stem, entities_suffix, space=SPACE)
        return os.path.join(self.deriv_dir, name + ext)

    # loading -------------------------------------------------------------
    def _ras(self, arr):
        import nibabel as nib

        return nib.orientations.apply_orientation(arr, self.ornt)

    def image(self, path, what):
        """RAS float32 array of ``path``, or ``None`` (noted as missing)."""
        import nibabel as nib

        if not os.path.exists(path):
            self.missing.append(what)
            return None
        img = nib.load(path)
        if img.shape[:3] != self.shape:
            raise ValueError(f"{path} has grid {img.shape[:3]}, expected {self.shape}")
        return self._ras(np.asarray(img.dataobj, dtype=np.float32))

    def sidecar(self, nifti_path):
        path = nifti_path[: -len(".nii.gz")] + ".json"
        if not os.path.exists(path):
            return {}
        with open(path) as f:
            return json.load(f)


# ---------------------------------------------------------------------------
# Geometry


def _crop_box(mask, shape, margin=6):
    """In-plane (x, y) and through-plane (z) slices around ``mask``."""
    if mask is None or not mask.any():
        return tuple(slice(0, n) for n in shape)
    idx = np.nonzero(mask)
    return tuple(
        slice(max(int(i.min()) - margin, 0), min(int(i.max()) + margin + 1, n))
        for i, n in zip(idx, shape, strict=True)
    )


def _centre(mask, shape):
    if mask is None or not mask.any():
        return [n // 2 for n in shape]
    return [int(round(c)) for c in np.mean(np.nonzero(mask), axis=1)]


def _view(vol, axis, index):
    """2D (+ trailing dims) slice of a RAS volume for ``imshow(origin='lower')``.

    Axial: x across (R to the right), y up (anterior up). Coronal: x across,
    z up. Sagittal: y across (anterior to the right), z up.
    """
    sl = [slice(None)] * 3
    sl[axis] = index
    return np.swapaxes(vol[tuple(sl)], 0, 1)


def _aspect(vox, axis):
    across, up = [a for a in range(3) if a != axis]
    return float(vox[up] / vox[across])


def _mosaic_slices(mask, nz, n):
    if mask is not None and mask.any():
        zs = np.nonzero(mask.any(axis=(0, 1)))[0]
        lo, hi = int(zs.min()), int(zs.max())
    else:
        lo, hi = 0, nz - 1
    n = max(1, min(n, hi - lo + 1))
    # Inner points, so the first and last panels are not edge slices.
    return [int(round(v)) for v in np.linspace(lo, hi, n + 2)[1:-1]] or [lo]


def _unwrapped_share(cycles, valid):
    """Percent of voxels (any offset) on another 2π branch than most of their volume.

    ``cycles`` and ``valid`` are ``[x y z offset]``: the whole cycles that
    unwrapping added, and where both phases are defined. A whole-volume shift
    by 2π (the unwrapper's choice of branch) does not count.
    """
    changed = np.zeros(cycles.shape[:3], bool)
    m_all = valid.all(axis=-1)
    for k in range(cycles.shape[-1]):
        c = cycles[..., k][valid[..., k]]
        if c.size == 0:
            continue
        vals, counts = np.unique(c, return_counts=True)
        changed |= (cycles[..., k] != vals[np.argmax(counts)]) & valid[..., k]
    return 100.0 * float((changed & m_all).sum()) / max(float(m_all.sum()), 1.0)


def _te_tr(meta):
    """``"TE / TR"`` in ms from the BIDS sidecar's seconds, or ``None``."""
    te, tr = meta.get("EchoTime"), meta.get("RepetitionTime")
    if te is None:
        return None
    return f"{1000 * te:.4g} / {1000 * tr:.4g}" if tr is not None else f"{1000 * te:.4g} / ?"


def _robust_max(values, q=99.0):
    values = np.abs(values[np.isfinite(values)])
    if values.size == 0:
        return 1.0
    v = float(np.percentile(values, q))
    return v if v > 0 else float(values.max() or 1.0)


# ---------------------------------------------------------------------------
# Figures


def _figure(ncols, nrows, panel=2.0, extra_w=0.0):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(ncols * panel + extra_w, nrows * panel), dpi=110)
    fig.patch.set_facecolor("black")
    return fig


def _png(fig):
    buf = _io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _panel(ax, title=None):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_facecolor("black")
    if title:
        ax.set_title(title, color="white", fontsize=8, pad=2)


def _gray(ax, ref2d, aspect, vmax):
    ax.imshow(
        ref2d,
        cmap="gray",
        origin="lower",
        vmin=0,
        vmax=vmax,
        aspect=aspect,
        interpolation="nearest",
    )


def _contours(ax, masks2d):
    for name, m in masks2d.items():
        if m is not None and m.any() and not m.all():
            ax.contour(
                m.astype(float),
                levels=[0.5],
                colors=_MASK_COLOURS[name],
                linewidths=0.6,
                origin="lower",
            )


def _ortho_figure(r, ref, masks, centre, offset):
    fig = _figure(3, 1, panel=2.6)
    vmax = _robust_max(ref[masks["final"]] if masks["final"] is not None else ref, 99.5)
    for k, (name, axis) in enumerate(_VIEWS):
        ax = fig.add_subplot(1, 3, k + 1)
        _panel(ax, f"{name} {centre[axis] + offset[axis]}")
        _gray(ax, _view(ref, axis, centre[axis]), _aspect(r.vox, axis), vmax)
        _contours(
            ax, {n: None if m is None else _view(m, axis, centre[axis]) for n, m in masks.items()}
        )
    return _png(fig)


def _mosaic_figure(
    r, ref, slices, overlay=None, masks=None, cmap="viridis", vmin=0.0, vmax=1.0, label="", ncols=6
):
    nrows = int(np.ceil(len(slices) / ncols))
    fig = _figure(ncols, nrows, extra_w=0.6 if overlay is not None else 0.0)
    gvmax = _robust_max(ref, 99.5)
    im = None
    for k, z in enumerate(slices):
        ax = fig.add_subplot(nrows, ncols, k + 1)
        _panel(ax, f"z {z}")
        aspect = _aspect(r.vox, 2)
        _gray(ax, _view(ref, 2, z), aspect, gvmax)
        if overlay is not None:
            im = ax.imshow(
                _view(overlay, 2, z),
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                origin="lower",
                aspect=aspect,
                interpolation="nearest",
            )
        if masks:
            _contours(ax, {n: None if m is None else _view(m, 2, z) for n, m in masks.items()})
    if im is not None:
        _colorbar(fig, im, label)
    return _png(fig)


def _colorbar(fig, im, label):
    cax = fig.add_axes([0.92, 0.15, 0.012, 0.7])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(label, color="white", fontsize=8)
    cb.ax.tick_params(colors="white", labelsize=7)
    cb.outline.set_visible(False)


def _grid_figure(
    r, ref, vols, row_labels, centre, cmap, vmin, vmax, label, views=_VIEWS, col_labels=None
):
    """Rows: ``vols[..., i]``; columns: ``views`` (or a 4th-axis index per column)."""
    nrows = len(row_labels)
    ncols = len(views) if col_labels is None else len(col_labels)
    fig = _figure(ncols, nrows, panel=2.2, extra_w=0.7)
    gvmax = _robust_max(ref, 99.5)
    im = None
    for i, rl in enumerate(row_labels):
        for j in range(ncols):
            ax = fig.add_subplot(nrows, ncols, i * ncols + j + 1)
            if col_labels is None:
                name, axis = views[j]
                vol, title = vols[..., i], f"{rl}: {name}"
            else:
                axis = 2
                vol, title = vols[..., j, i], f"{rl}: {col_labels[j]}"
            _panel(ax, title)
            aspect = _aspect(r.vox, axis)
            _gray(ax, _view(ref, axis, centre[axis]), aspect, gvmax)
            im = ax.imshow(
                _view(vol, axis, centre[axis]),
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                origin="lower",
                aspect=aspect,
                interpolation="nearest",
            )
    _colorbar(fig, im, label)
    return _png(fig)


# ---------------------------------------------------------------------------
# HTML


_CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;color:#1d1d1f;
background:#f5f5f7}
header{background:#1d1d1f;color:#fff;padding:18px 28px}
header h1{margin:0;font-size:20px;font-weight:600}
header p{margin:4px 0 0;color:#c7c7cc;font-size:13px}
main{max-width:1180px;margin:0 auto;padding:12px 28px 40px}
section{background:#fff;border-radius:10px;padding:16px 20px;margin:16px 0;
box-shadow:0 1px 2px rgba(0,0,0,.06)}
h2{font-size:16px;margin:0 0 10px}
p.note{color:#6e6e73;font-size:13px;margin:6px 0 10px}
table{border-collapse:collapse;font-size:13px;width:100%}
td,th{padding:4px 10px 4px 0;text-align:left;vertical-align:top;border-bottom:1px solid #eee}
th{color:#6e6e73;font-weight:500;width:34%}
.cards{display:flex;flex-wrap:wrap;gap:12px}
.card{flex:1 1 150px;background:#f5f5f7;border-radius:8px;padding:10px 12px}
.card .v{font-size:20px;font-weight:600}
.card .k{font-size:12px;color:#6e6e73}
.warn{color:#b25000}
img{max-width:100%;display:block;margin:6px 0;border-radius:6px;background:#000}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}
code{font-size:12px}
footer{color:#6e6e73;font-size:12px;text-align:center;padding:10px}
"""


def _e(x):
    return html.escape(str(x))


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return (
            " × ".join(_fmt(x) for x in v)
            if all(isinstance(x, (int, float)) for x in v)
            else ", ".join(str(x) for x in v)
        )
    if isinstance(v, dict):
        return ", ".join(f"{k} {_fmt(x)}" for k, x in v.items())
    return str(v)


def _table(rows):
    body = "".join(
        f"<tr><th>{_e(k)}</th><td>{_e(_fmt(v))}</td></tr>" for k, v in rows if v not in (None, "")
    )
    return f"<table>{body}</table>"


def _cards(cards):
    return (
        '<div class="cards">'
        + "".join(
            f'<div class="card"><div class="v{" warn" if warn else ""}">{_e(v)}</div>'
            f'<div class="k">{_e(k)}</div></div>'
            for k, v, warn in cards
        )
        + "</div>"
    )


def _img(b64, alt):
    return f'<img alt="{_e(alt)}" src="data:image/png;base64,{b64}">'


def _section(title, body, note=None):
    note = f'<p class="note">{note}</p>' if note else ""
    return f"<section><h2>{_e(title)}</h2>{note}{body}</section>"


# ---------------------------------------------------------------------------


def write_overview(
    bids_root, sub, ses, run=1, *, pipeline_name="elphy", out_path=None, n_slices=12
):
    """Write a one-page HTML overview of a processed BIDS MRE run.

    Parameters
    ----------
    bids_root : str or path-like
        Root of the raw BIDS dataset (as given to ``elphy mre-process``).
    sub, ses : str
        Subject and session labels, with or without prefixes.
    run : int, optional
        Run index (default ``1``).
    pipeline_name : str, optional
        Derivative dataset under ``derivatives/`` (default ``"elphy"``).
    out_path : str or path-like, optional
        HTML file to write. Default: :func:`overview_path`; a
        ``**/figures/`` line is then added to the derivative dataset's
        ``.bidsignore``.
    n_slices : int, optional
        Axial slices in the mosaics (default ``12``).

    Returns
    -------
    str
        Path of the HTML file.
    """
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ImportError("elphy overview needs matplotlib (pip install elphy[report])") from exc
    from . import __version__

    r = _Run(bids_root, sub, ses, run, pipeline_name)
    raw_meta = r.sidecar(r.raw("MRE"))

    final = r.image(r.deriv("desc-final_mask"), "final mask (desc-final_mask)")
    brain = r.image(r.deriv("desc-brain_mask"), "automatic brain mask (desc-brain_mask)")
    final = None if final is None else final > 0
    brain = None if brain is None else brain > 0
    crop_mask = final if final is not None else brain

    box = _crop_box(crop_mask, r.shape)
    # Crop in-plane only; slice indices stay those of the full RAS grid.
    inplane = (box[0], box[1], slice(None))

    def crop(a):
        return None if a is None else a[inplane]

    ref = crop(r.reference)
    final_c, brain_c = crop(final), crop(brain)
    centre = _centre(final_c if final_c is not None else brain_c, ref.shape)
    # Index offsets of the cropped arrays in the full RAS grid, for labels.
    offset = (box[0].start, box[1].start, 0)
    full_centre = [c + o for c, o in zip(centre, offset, strict=True)]
    mask_for_stats = final_c if final_c is not None else np.ones(ref.shape, bool)
    slices = _mosaic_slices(final_c if final_c is not None else brain_c, ref.shape[2], n_slices)

    sections = []
    cards = []

    # --- acquisition ---------------------------------------------------
    meg = raw_meta.get("MotionEncodingGradient") or {}
    gen = raw_meta.get("GeneratedBy") or {}
    acq_rows = [
        ("Protocol", raw_meta.get("ProtocolName")),
        ("Sequence", raw_meta.get("PulseSequenceType")),
        ("Vibration frequency (Hz)", raw_meta.get("VibrationFrequencyHz")),
        ("Offsets", raw_meta.get("NumberOfOffsets")),
        ("Encoding directions (stored order)", raw_meta.get("EncodingDirectionLabels")),
        ("TE / TR (ms)", _te_tr(raw_meta)),
        ("Voxel size (mm)", list(map(float, r.vox))),
        ("Matrix (RAS)", list(map(int, r.reference.shape))),
        ("MEG", meg or None),
        ("Polarity combined", raw_meta.get("PolarityCombined")),
        ("Offsets reversed", raw_meta.get("OffsetsReversed")),
        ("Reconstruction", raw_meta.get("ReconstructionMethod")),
        ("Converted by", f"{gen.get('Name', '')} {gen.get('Date', '')}".strip() or None),
    ]

    # --- masks ---------------------------------------------------------
    voxel_ml = float(np.prod(r.vox)) / 1000.0
    brain_meta = r.sidecar(r.deriv("desc-brain_mask"))
    mask_rows = [
        ("Brain mask method", brain_meta.get("MaskMethod")),
        ("Brain mask parameters", brain_meta.get("MaskParameters")),
    ]
    if brain is not None:
        mask_rows.append(("Brain mask volume (mL)", round(float(brain.sum()) * voxel_ml, 1)))
    if final is not None:
        vol = float(final.sum()) * voxel_ml
        mask_rows.append(("Final mask volume (mL)", round(vol, 1)))
        cards.append(("final mask volume (mL)", f"{vol:.0f}", vol < 500 or vol > 2500))
        if brain is not None:
            inter = float((final & brain).sum())
            union = float((final | brain).sum()) or 1.0
            mask_rows.append(("Final vs brain mask (Jaccard)", round(inter / union, 3)))
    masks = {"brain": brain_c, "final": final_c}
    body = _table(mask_rows)
    body += _img(_ortho_figure(r, ref, masks, centre, offset), "orthogonal views with masks")
    body += _img(_mosaic_figure(r, ref, slices, masks=masks), "axial mosaic with masks")
    sections.append(
        _section(
            "Masks",
            body,
            f"MRE reference (<code>_MREref</code>) with the final mask "
            f'(<span style="color:{_MASK_COLOURS["final"]};background:#333;padding:0 3px">yellow'
            f'</span>) and the automatic brain mask (<span style="color:{_MASK_COLOURS["brain"]};'
            f'background:#333;padding:0 3px">cyan</span>). Neurological convention: the '
            f"subject's left is on the left.",
        )
    )

    # --- phase ---------------------------------------------------------
    masked_path = r.deriv("part-phase_desc-masked_MRE")
    unwrapped_path = r.deriv("part-phase_desc-unwrapped_MRE")
    wrapped = crop(r.image(masked_path, "masked phase (desc-masked)"))
    if wrapped is None:
        wrapped = crop(r.image(r.raw("part-phase_MRE"), "raw phase"))
    unwrapped = crop(r.image(unwrapped_path, "unwrapped phase (desc-unwrapped)"))
    dir_labels = list(
        r.sidecar(unwrapped_path).get("EncodingDirectionLabels")
        or raw_meta.get("EncodingDirectionLabels")
        or [f"d{i + 1}" for i in range(wrapped.shape[-1] if wrapped is not None else 3)]
    )
    phase_body = ""
    phase_rows = []
    if wrapped is not None and wrapped.ndim == 5:
        n_off = wrapped.shape[3]
        offs = [f"offset {k + 1}" for k in range(n_off)]
        w = np.where(np.isfinite(wrapped), wrapped, np.nan)
        if final_c is not None:
            w = np.where(final_c[..., None, None], w, np.nan)
        phase_body += "<h3 style='font-size:14px'>Wrapped (masked)</h3>" + _img(
            _grid_figure(
                r, ref, w, dir_labels, centre, "twilight", -np.pi, np.pi, "rad", col_labels=offs
            ),
            "wrapped phase",
        )
        if unwrapped is not None:
            u = (
                np.where(final_c[..., None, None], unwrapped, np.nan)
                if final_c is not None
                else unwrapped
            )
            lim = _robust_max(u)
            phase_body += "<h3 style='font-size:14px'>Unwrapped</h3>" + _img(
                _grid_figure(
                    r, ref, u, dir_labels, centre, "RdBu_r", -lim, lim, "rad", col_labels=offs
                ),
                "unwrapped phase",
            )
            both = mask_for_stats[..., None, None] & np.isfinite(wrapped) & np.isfinite(u)
            cycles = np.rint((u - np.nan_to_num(wrapped)) / (2 * np.pi))
            for i, lab in enumerate(dir_labels):
                frac = _unwrapped_share(cycles[..., i], both[..., i])
                phase_rows.append(
                    (f"Voxels unwrapped off the main 2π branch, {lab} (%)", round(frac, 1))
                )
    if phase_body:
        sections.append(
            _section(
                "Phase",
                _table(phase_rows) + phase_body,
                f"Axial slice {full_centre[2]}: every offset (columns, in stored order) of every "
                "encoded direction (rows). Unwrapping should remove the sharp ±π jumps of the "
                "wrapped phase without adding new edges.",
            )
        )

    # --- wavefield -----------------------------------------------------
    real_path = r.deriv("part-real_desc-wavefield_MRE")
    re_ = crop(r.image(real_path, "wavefield (desc-wavefield)"))
    im_ = crop(r.image(r.deriv("part-imag_desc-wavefield_MRE"), "wavefield imaginary part"))
    wf_meta = r.sidecar(real_path)
    disp_meta = r.sidecar(r.deriv("desc-displacement_MRE"))
    units = wf_meta.get("Units") or disp_meta.get("Units") or "a.u."
    wf_rows = [
        (
            "Phase-to-displacement scale (µm/rad)",
            wf_meta.get("PhaseToDisplacementScale") or disp_meta.get("PhaseToDisplacementScale"),
        ),
        (
            "Scale source",
            wf_meta.get("PhaseToDisplacementScaleSource")
            or disp_meta.get("PhaseToDisplacementScaleSource"),
        ),
        ("Volume mean removed", wf_meta.get("VolumeMeanRemoved")),
        ("Motion-to-voxel matrix", wf_meta.get("MotionToVoxelMatrix")),
    ]
    check = wf_meta.get("MotionAxisCheck") or {}
    if check:
        ok = bool(check.get("MatrixIsBest", True))
        wf_rows.append(
            ("Divergence/curl ratio (lower is more physical)", check.get("DivergenceCurlRatio"))
        )
        wf_rows.append(("Motion-to-voxel matrix is the best map", ok))
        cards.append(("motion axes", "best map" if ok else "check map", not ok))
    cycles = wf_meta.get("OffsetWrapCycles")
    if cycles is not None:
        n_fixed = int(np.count_nonzero(np.asarray(cycles)))
        wf_rows.append(("Offset volumes shifted by whole 2π cycles", n_fixed))
    if re_ is not None and re_.ndim == 4:
        wlabels = list(wf_meta.get("EncodingDirectionLabels") or ["X", "Y", "Z"])
        if final_c is not None:
            re_m = np.where(final_c[..., None], re_, np.nan)
        else:
            re_m = re_
        body_w = ""
        lim = _robust_max(re_m)
        body_w += "<h3 style='font-size:14px'>Real part</h3>" + _img(
            _grid_figure(r, ref, re_m, wlabels, centre, "RdBu_r", -lim, lim, units),
            "wavefield real part",
        )
        if im_ is not None:
            amp = np.hypot(re_, im_)
            amp_m = np.where(final_c[..., None], amp, np.nan) if final_c is not None else amp
            body_w += "<h3 style='font-size:14px'>Amplitude |U|</h3>" + _img(
                _grid_figure(
                    r, ref, amp_m, wlabels, centre, "magma", 0, _robust_max(amp_m), units
                ),
                "wavefield amplitude",
            )
            for i, lab in enumerate(wlabels):
                vals = amp[..., i][mask_for_stats]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    wf_rows.append(
                        (
                            f"|U{lab}| median / 95th percentile ({units})",
                            f"{np.median(vals):.3g} / {np.percentile(vals, 95):.3g}",
                        )
                    )
            tot = np.sqrt(np.nansum(amp**2, axis=-1))[mask_for_stats]
            if tot.size:
                cards.append((f"median |U| ({units})", f"{np.nanmedian(tot):.2f}", False))
        sections.append(
            _section(
                "Wavefield",
                _table(wf_rows) + body_w,
                "First harmonic of the displacement at the vibration frequency, per encoded "
                f"component, through the mask centre (axial {full_centre[2]}, coronal "
                f"{full_centre[1]}, sagittal {full_centre[0]}). A good wavefield shows smooth "
                "waves across the brain, with no edges at slice-group or mask boundaries.",
            )
        )

    # --- OSS-SNR -------------------------------------------------------
    snr_path = r.deriv("desc-osssnr_MRE")
    snr = crop(r.image(snr_path, "OSS-SNR map (desc-osssnr)"))
    snr_meta = r.sidecar(snr_path)
    if snr is not None:
        overall = snr_meta.get("OSSSNR", wf_meta.get("OSSSNR"))
        vals = snr[mask_for_stats & (snr > 0) & np.isfinite(snr)]
        rows = [
            ("OSS-SNR (whole mask)", overall),
            ("Median of the voxel map", float(np.median(vals)) if vals.size else None),
            ("Method", snr_meta.get("OSSSNRMethod")),
        ]
        if overall is not None:
            cards.append(("OSS-SNR", f"{overall:.1f}", overall < 3))
        disp = np.where(snr > 0, snr, np.nan)
        sections.append(
            _section(
                "OSS-SNR",
                _table(rows)
                + _img(
                    _mosaic_figure(
                        r,
                        ref,
                        slices,
                        overlay=disp,
                        cmap="viridis",
                        vmin=0,
                        vmax=_robust_max(disp),
                        label="OSS-SNR",
                    ),
                    "OSS-SNR mosaic",
                ),
                "Octahedral shear strain SNR per voxel. elphy's values are not on the scale of "
                "the historical mreParams.oss_snr (see Method).",
            )
        )

    # --- assemble ------------------------------------------------------
    if r.missing:
        sections.insert(
            0,
            _section(
                "Missing derivatives",
                "<ul>" + "".join(f"<li>{_e(m)}</li>" for m in r.missing) + "</ul>",
                "Their sections are left out; run <code>elphy mre-process</code> to make them.",
            ),
        )
    sections.insert(0, _section("Acquisition", _table(acq_rows)))
    now = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    title = f"MRE overview: {r.stem}"
    doc = (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{_e(title)}</title><style>{_CSS}</style></head><body>"
        f"<header><h1>{_e(title)}</h1><p>{_e(r.bids_root)}</p></header><main>"
        f"<section><h2>Summary</h2>{_cards(cards) if cards else ''}</section>"
        + "".join(sections)
        + f"</main><footer>elphy {_e(__version__)} · elphy overview · {_e(now)}</footer>"
        "</body></html>\n"
    )

    if out_path is None:
        out_path = overview_path(r.bids_root, r.sub, r.ses, r.run, pipeline_name)
        _add_bidsignore(r.deriv_root, "**/figures/")
    out_path = os.fspath(out_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_path


def _add_bidsignore(deriv_root, line):
    if not os.path.isdir(deriv_root):
        return
    path = os.path.join(deriv_root, ".bidsignore")
    existing = []
    if os.path.exists(path):
        with open(path) as f:
            existing = [ln.strip() for ln in f]
    if line not in existing:
        with open(path, "a") as f:
            f.write(line + "\n")
