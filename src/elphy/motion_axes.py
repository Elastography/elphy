"""Map encoded MRE motion components to the image's voxel axes.

The phase images store one volume per motion-encoding direction, labelled by
the sidecar's ``EncodingDirectionLabels`` (``X``, ``Y``, ``Z``). The labels
name the encodings; they do not say which way each one points in the image.
Treat the three encoded motions as one vector ``u_enc = [X, Y, Z]`` and map
it to components along the NIfTI voxel axes ``i, j, k`` with one matrix::

    u_ijk = M @ u_enc        (M is 3 x 3, columns in label order)

``M`` is a signed permutation (orthogonal), so ``u_enc = M.T @ u_ijk`` and
the vector, its length and its angles to other vectors are preserved. Apply
any further change of frame the same way, as a matrix on the whole vector,
never by relabelling or flipping single components.

The overall sign of ``M`` cannot be told from the data (it is the sign
convention of the phase). :data:`DEFAULT_MOTION_TO_VOXEL` picks the
proper rotation (``det(M) = +1``).

:func:`check_motion_axes` tests a matrix on real data: brain tissue is
nearly incompressible, so in the true frame the wavefield's divergence is
small compared with its curl. Every signed permutation is scored by
``RMS |div u| / RMS |curl u|`` and the lowest is the physical map.
"""

from __future__ import annotations

import itertools

import numpy as np

__all__ = [
    "DEFAULT_MOTION_TO_VOXEL",
    "DEFAULT_MOTION_TO_VOXEL_SOURCE",
    "motion_to_voxel_matrix",
    "to_voxel_components",
    "divergence_curl_ratio",
    "signed_permutations",
    "check_motion_axes",
]

#: Voxel-axis direction (components along NIfTI i, j, k) of each encoded
#: motion label, for BPSMatlab ``recon_lr`` / ``proc_mbmre_lr_bids.m`` data
#: (``mre_lr_multiband_spiral``). Determined with :func:`check_motion_axes`
#: on 12 scans from three studies (MIME, CUPS, MTSJMRSI; 2026-12-02): this map
#: gave |div|/|curl| 0.09-0.40 against >= 0.32 for every other map, and the
#: left-right actuated scan moved almost only in X. Equivalently, raw
#: encoding direction n lies along ``mbmre_for_inversion.mat`` array dim n.
#: With the encoding directions labelled Y, X, Z (acquisition directions 1, 2,
#: 3, as in the legacy ``proc_mbmre_1.m``; corrected 2026-12-02 from Z, Y, X)
#: each label lies along its own NIfTI axis: X on i, Y on j, Z on k.
DEFAULT_MOTION_TO_VOXEL = {"X": (-1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, -1)}

DEFAULT_MOTION_TO_VOXEL_SOURCE = (
    "elphy.motion_axes.DEFAULT_MOTION_TO_VOXEL (divergence test on "
    "mre_lr_multiband_spiral data; overall sign is a convention, det = +1)"
)


def motion_to_voxel_matrix(labels, mapping=None):
    """Return ``M`` (3 x 3) with one column per entry of ``labels``.

    Parameters
    ----------
    labels : sequence of str
        Encoding labels in the order of the direction axis, e.g.
        ``["Z", "Y", "X"]``.
    mapping : dict, optional
        Voxel-axis vector for each label. Default
        :data:`DEFAULT_MOTION_TO_VOXEL`.
    """
    mapping = DEFAULT_MOTION_TO_VOXEL if mapping is None else mapping
    labels = [str(c).upper() for c in labels]
    M = np.array([mapping[c] for c in labels], dtype=float).T
    if M.shape != (3, 3) or not np.allclose(M.T @ M, np.eye(3)):
        raise ValueError(f"motion-to-voxel map must be orthogonal; got\n{M}")
    return M


def to_voxel_components(field, matrix, direction_axis=-1):
    """Apply ``matrix`` to the vector on ``direction_axis`` of ``field``."""
    f = np.moveaxis(np.asarray(field), direction_axis, -1)
    return np.moveaxis(f @ np.asarray(matrix).T, -1, direction_axis)


def _div_curl(u, spacing):
    g = [[np.gradient(u[..., a], spacing[b], axis=b) for b in range(3)] for a in range(3)]
    div = g[0][0] + g[1][1] + g[2][2]
    curl = np.stack([g[2][1] - g[1][2], g[0][2] - g[2][0], g[1][0] - g[0][1]], axis=-1)
    return div, curl


def divergence_curl_ratio(u_voxel, voxel_size, mask):
    """``RMS |div u| / RMS |curl u|`` over ``mask`` for ``u`` = ``[..., 3]`` along i, j, k.

    Derivatives are taken along the voxel axes with ``voxel_size``
    spacing, which is exact for an orthogonal affine.
    """
    div, curl = _div_curl(np.asarray(u_voxel), [float(v) for v in voxel_size])
    m = np.asarray(mask, bool)
    num = np.mean(np.abs(div[m]) ** 2)
    den = np.mean(np.sum(np.abs(curl[m]) ** 2, axis=-1))
    return float(np.sqrt(num / den))


def signed_permutations():
    """The 24 signed 3 x 3 permutation matrices, one of each ``±M`` pair (det = +1)."""
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            M[range(3), p] = s
            if np.linalg.det(M) > 0:
                out.append(M)
    return out


def check_motion_axes(wavefield, voxel_size, mask, *, smooth_sigma=1.0, erode=3):
    """Score every signed permutation map by how divergence-free it makes the field.

    Parameters
    ----------
    wavefield : complex ndarray, ``[x, y, z, 3]``
        First-harmonic displacement, components in label order.
    voxel_size : sequence of 3 floats
        Voxel spacing along i, j, k.
    mask : bool ndarray, ``[x, y, z]``
        Tissue mask; eroded by ``erode`` voxels to avoid edge derivatives.
    smooth_sigma : float, optional
        Gaussian smoothing (voxels) of the field before differentiating, to
        damp noise (default 1; 0 for none).

    Returns
    -------
    list of (float, ndarray)
        ``(ratio, M)`` sorted by ratio, lowest (most physical) first. ``M``
        has columns in the field's label order.
    """
    from scipy.ndimage import binary_erosion, gaussian_filter

    w = np.asarray(wavefield)
    if smooth_sigma:
        w = np.stack(
            [
                gaussian_filter(w[..., c].real, smooth_sigma)
                + 1j * gaussian_filter(w[..., c].imag, smooth_sigma)
                for c in range(3)
            ],
            axis=-1,
        )
    m = np.asarray(mask, bool)
    if erode:
        m = binary_erosion(m, iterations=erode)
    scores = [
        (divergence_curl_ratio(to_voxel_components(w, M), voxel_size, m), M)
        for M in signed_permutations()
    ]
    return sorted(scores, key=lambda t: t[0])
