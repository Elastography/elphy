import numpy as np
import pytest

from elphy.motion_axes import (
    DEFAULT_MOTION_TO_VOXEL,
    check_motion_axes,
    divergence_curl_ratio,
    motion_to_voxel_matrix,
    signed_permutations,
    to_voxel_components,
)

SHAPE = (32, 30, 28)
VOX = (2.0, 2.0, 2.5)


def _solenoidal_field(seed=0):
    """Complex divergence-free field along i, j, k: the curl of a smooth vector potential."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    a = [
        gaussian_filter(rng.normal(size=SHAPE), 2.5)
        + 1j * gaussian_filter(rng.normal(size=SHAPE), 2.5)
        for _ in range(3)
    ]
    g = [[np.gradient(a[c], VOX[b], axis=b) for b in range(3)] for c in range(3)]
    return np.stack([g[2][1] - g[1][2], g[0][2] - g[2][0], g[1][0] - g[0][1]], axis=-1)


def _mask():
    x, y, z = np.meshgrid(*(np.arange(n) for n in SHAPE), indexing="ij")
    c = [(n - 1) / 2 for n in SHAPE]
    return ((x - c[0]) / 13) ** 2 + ((y - c[1]) / 12) ** 2 + ((z - c[2]) / 11) ** 2 <= 1


def test_signed_permutations_are_the_24_rotations():
    ms = signed_permutations()
    assert len(ms) == 24
    for M in ms:
        np.testing.assert_allclose(M.T @ M, np.eye(3))
        assert np.linalg.det(M) == pytest.approx(1.0)


def test_matrix_columns_follow_label_order():
    xyz = motion_to_voxel_matrix("XYZ")
    zyx = motion_to_voxel_matrix(["Z", "Y", "X"])
    np.testing.assert_array_equal(zyx, xyz[:, ::-1])
    np.testing.assert_array_equal(xyz[:, 0], DEFAULT_MOTION_TO_VOXEL["X"])
    assert np.linalg.det(xyz) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        motion_to_voxel_matrix("XYZ", {"X": (1, 0, 0), "Y": (1, 0, 0), "Z": (0, 0, 1)})


def test_to_voxel_components_preserves_the_vector():
    u = np.random.default_rng(1).normal(size=(4, 5, 6, 3))
    M = motion_to_voxel_matrix("XYZ")
    v = to_voxel_components(u, M)
    np.testing.assert_allclose(np.linalg.norm(v, axis=-1), np.linalg.norm(u, axis=-1))
    np.testing.assert_allclose(to_voxel_components(v, M.T), u)
    w = to_voxel_components(np.moveaxis(u, -1, 0), M, direction_axis=0)
    np.testing.assert_allclose(np.moveaxis(w, 0, -1), v)


def test_check_motion_axes_recovers_the_map():
    u_ijk = _solenoidal_field()
    mask = _mask()
    assert divergence_curl_ratio(u_ijk, VOX, mask) < 0.05
    M = motion_to_voxel_matrix("XYZ")
    encoded = to_voxel_components(u_ijk, M.T)  # what the scanner would store as X, Y, Z
    scores = check_motion_axes(encoded, VOX, mask, smooth_sigma=0)
    best_ratio, best_M = scores[0]
    np.testing.assert_array_equal(best_M, M)
    assert best_ratio < 0.05 < scores[1][0]


def test_oss_snr_uses_the_motion_matrix():
    """OSS-SNR of encoded data with its matrix equals that of the voxel-frame field."""
    from elphy.pipeline import _oss_snr_physical

    rng = np.random.default_rng(2)
    u_ijk = _solenoidal_field(seed=3)
    u_ijk = u_ijk / np.abs(u_ijk).max()
    mask = _mask()
    t = np.arange(4) * 2 * np.pi / 4
    offsets = np.real(u_ijk[..., None, :] * np.exp(1j * t)[:, None])  # [x, y, z, offset, dir]
    offsets = offsets + 0.02 * rng.normal(size=offsets.shape)
    M = motion_to_voxel_matrix("XYZ")
    encoded = to_voxel_components(offsets, M.T)
    ref, ref_map = _oss_snr_physical(offsets, mask, np.eye(3), VOX)
    snr, snr_map = _oss_snr_physical(encoded, mask, M, VOX)
    assert snr == pytest.approx(ref, rel=1e-6)
    np.testing.assert_allclose(snr_map, ref_map, rtol=1e-6, atol=1e-9)
    wrong, _ = _oss_snr_physical(encoded, mask, np.eye(3), VOX)
    assert wrong != pytest.approx(ref, rel=0.01)
