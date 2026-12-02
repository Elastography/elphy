"""Brain masking for MRE magnitude images.

Python replacement for the FSL steps of ``mre_toolbox``'s
``proc_mbmre_lr_1.m``::

    bet2 t2stack t2bet -m -f 0.6 -w 1          ->  brain_mask
    imerode(mask, strel('diamond', 2))  x erodes ->  erode_inplane

:func:`brain_mask` dispatches on ``method`` so that further methods can be
added without changing callers. ``"nnunet"`` delegates to the pre-trained
nnU-Net models of :mod:`elphy.masking`.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "MASK_METHODS",
    "brain_mask",
    "erode_inplane",
]

#: Methods accepted by :func:`brain_mask`.
MASK_METHODS = ("median_otsu", "otsu", "nnunet")


def _largest_component(mask):
    from scipy import ndimage

    labels, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, index=np.arange(1, n + 1))
    return labels == (int(np.argmax(sizes)) + 1)


def _fill_holes(mask):
    """Fill enclosed holes in 3-D and then slice by slice.

    Slice-wise as well as in 3-D: ventricles and sulci open to the
    top/bottom slice, and dark deep grey matter (iron-rich pallidum and
    putamen) whose hole runs through several slices, are not enclosed in 3-D.
    """
    from scipy import ndimage

    mask = ndimage.binary_fill_holes(mask)
    for k in range(mask.shape[2]):
        mask[:, :, k] = ndimage.binary_fill_holes(mask[:, :, k])
    return mask


def _mask_median_otsu(
    magnitude, median_radius=2, numpass=2, dilate=None, finalize_mask=True, fill_holes=True
):
    from dipy.segment.mask import median_otsu

    _, mask = median_otsu(
        magnitude,
        median_radius=median_radius,
        numpass=numpass,
        dilate=dilate,
        finalize_mask=finalize_mask,
    )
    mask = np.asarray(mask, dtype=bool)
    if fill_holes:
        mask = _fill_holes(mask)
    return mask


def _mask_otsu(magnitude, fill_holes=True):
    from skimage.filters import threshold_otsu

    mask = magnitude > threshold_otsu(magnitude)
    mask = _largest_component(mask)
    if fill_holes:
        mask = _fill_holes(mask)
    return mask


def _mask_nnunet(magnitude, voxel_size=None, model="brain-magnitude", fill_holes=True, **kwargs):
    from .masking import predict_mask

    if voxel_size is None:
        raise ValueError('method "nnunet" needs voxel_size=(dx, dy, dz) in mm')
    mask = np.asarray(predict_mask(magnitude, voxel_size, model=model, **kwargs), dtype=bool)
    if fill_holes:
        mask = _fill_holes(mask)
    return mask


def brain_mask(magnitude, method="median_otsu", **kwargs):
    """Automatic brain mask from an MRE magnitude reference image.

    Replaces ``bet2`` in ``proc_mbmre_lr_1.m``.

    Parameters
    ----------
    magnitude : array_like
        3-D magnitude image ``[x, y, z]`` (the ``_MREref`` /
        ``t2stack``).
    method : {"median_otsu", "otsu", "nnunet"}, optional
        ``"median_otsu"`` (default) uses
        :func:`dipy.segment.mask.median_otsu`, designed for T2-weighted b0
        images that resemble MRE magnitude images; requires ``dipy``
        (``pip install elphy[mask]``). Keyword defaults are
        ``median_radius=2`` (suited to ~2-3 mm voxels; dipy's own default
        is 4), ``numpass=2``, ``dilate=None``, ``finalize_mask=True``,
        ``fill_holes=True``. Holes are filled in 3-D and slice by slice, as
        ``bet2`` masks have none: without it, dark iron-rich deep grey
        matter (pallidum, putamen) drops out of the mask.
        ``"otsu"`` is a dependency-free fallback: an Otsu threshold, the
        largest connected component, and hole filling (``fill_holes``).
        ``"nnunet"`` predicts the mask with a pre-trained nnU-Net model
        (:func:`elphy.masking.predict_mask`); requires ``torch`` and
        ``nnunetv2`` (``pip install elphy[nnunet]``) and the keyword
        ``voxel_size=(dx, dy, dz)`` in mm. ``model`` (default
        ``"brain-magnitude"``), ``fill_holes`` (default True, as above: at
        7 T the dark thalamus can be left out of the predicted mask) and the
        :class:`elphy.masking.BrainMasker` keywords (``model_dir``,
        ``device``, ``folds``, ...) are accepted.
    **kwargs
        Passed to the selected method.

    Returns
    -------
    numpy.ndarray of bool
        Brain mask, shape ``magnitude.shape``.
    """
    magnitude = np.nan_to_num(np.asarray(magnitude, dtype=float))
    if magnitude.ndim != 3:
        raise ValueError(f"magnitude must be 3-D, got shape {magnitude.shape}")
    if method == "median_otsu":
        return _mask_median_otsu(magnitude, **kwargs)
    if method == "otsu":
        return _mask_otsu(magnitude, **kwargs)
    if method == "nnunet":
        return _mask_nnunet(magnitude, **kwargs)
    raise ValueError(f"method must be one of {MASK_METHODS}, got {method!r}")


def erode_inplane(mask, radius=2, iterations=1):
    """Erode a 3-D mask within each slice with a diamond element.

    Ports ``imerode(mask, strel('diamond', radius))`` applied
    ``iterations`` times in ``proc_mbmre_lr_1.m``. ``strel('diamond', r)``
    is 2-D, so MATLAB erodes in-plane only (axes 0 and 1); the slice axis
    is untouched. As in ``imerode``, the volume border is not treated as
    background.

    Parameters
    ----------
    mask : array_like
        3-D mask ``[x, y, z]``.
    radius : int, optional
        Diamond radius in voxels (default ``2``).
    iterations : int, optional
        Number of erosions (``erodes`` in the MATLAB script; default
        ``1``). ``0`` returns the mask unchanged.

    Returns
    -------
    numpy.ndarray of bool
    """
    from scipy import ndimage
    from skimage.morphology import diamond

    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError(f"mask must be 3-D, got shape {mask.shape}")
    if iterations < 0:
        raise ValueError(f"iterations must be >= 0, got {iterations}")
    out = mask.copy()
    footprint = diamond(radius).astype(bool)[:, :, None]
    for _ in range(iterations):
        out = ndimage.binary_erosion(out, structure=footprint, border_value=1)
    return out
