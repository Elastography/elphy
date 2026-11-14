"""Tests for elphy.export (solver-agnostic inversion handoff)."""

import json
import os

import numpy as np
import pytest

import elphy


def _payload(nfreq=2):
    rng = np.random.default_rng(0)
    shape = (6, 5, 4, 3, nfreq)
    field = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    mask = np.zeros((6, 5, 4), dtype=bool)
    mask[1:-1, 1:-1, 1:-1] = True
    mag = rng.standard_normal((6, 5, 4))
    freqs = [50.0, 60.0][:nfreq]
    return elphy.build_inversion_payload(
        field,
        voxel_size=(3.0, 3.0, 3.0),
        frequencies=freqs,
        mask=mask,
        magnitude=mag,
        quality={"oss_snr": 12.3},
        name="unit",
    ), field


def test_build_promotes_4d_to_single_frequency():
    field = np.zeros((4, 4, 4, 3), dtype=complex)
    p = elphy.build_inversion_payload(field, 3.0, frequencies=50.0)
    assert p.wavefield.shape == (4, 4, 4, 3, 1)
    assert p.frequencies_hz.tolist() == [50.0]
    assert p.voxel_size_mm.tolist() == [3.0, 3.0, 3.0]


def test_build_rejects_bad_direction_length():
    field = np.zeros((4, 4, 4, 2, 1), dtype=complex)
    with pytest.raises(ValueError, match="direction"):
        elphy.build_inversion_payload(field, 3.0, frequencies=50.0)


def test_build_rejects_frequency_mismatch():
    field = np.zeros((4, 4, 4, 3, 2), dtype=complex)
    with pytest.raises(ValueError, match="frequenc"):
        elphy.build_inversion_payload(field, 3.0, frequencies=[50.0])


def test_npz_roundtrip_lossless(tmp_path):
    p, field = _payload()
    f = tmp_path / "wf.npz"
    elphy.export_inversion_npz(f, p)
    q = elphy.read_inversion_npz(f)
    assert np.allclose(q.wavefield, p.wavefield)
    assert np.array_equal(q.mask, p.mask)
    assert np.allclose(q.magnitude, p.magnitude)
    assert np.allclose(q.frequencies_hz, p.frequencies_hz)
    assert q.quality["oss_snr"] == pytest.approx(12.3)
    assert q.name == "unit"
    assert q.metadata["wavefield_layout"] == "[x, y, z, direction, frequency]"


def test_mat_export_direction_mapping(tmp_path):
    from scipy.io import loadmat

    p, field = _payload()
    f = tmp_path / "inv.mat"
    elphy.export_inversion_mat(f, p, frequency_index=0)
    m = loadmat(str(f))
    # Xmotion=dir0, Ymotion=dir1, Zmotion=dir2 at frequency index 0.
    assert np.allclose(m["Xmotion"], field[:, :, :, 0, 0])
    assert np.allclose(m["Ymotion"], field[:, :, :, 1, 0])
    assert np.allclose(m["Zmotion"], field[:, :, :, 2, 0])
    assert "mask" in m and "t2stack" in m


def test_mat_params_struct(tmp_path):
    from scipy.io import loadmat

    p, _ = _payload()
    f = tmp_path / "inv.mat"
    elphy.export_inversion_mat(f, p, frequency_index=1)
    m = loadmat(str(f), squeeze_me=True, struct_as_record=False)
    mp = m["mreParams"]
    assert mp.freq == 60.0
    assert mp.nx == 5 and mp.ny == 6 and mp.nz == 4
    assert mp.FOVx == pytest.approx(5 * 3.0)
    assert mp.oss_snr == pytest.approx(12.3)


def test_multifreq_mat_requires_index(tmp_path):
    p, _ = _payload()
    with pytest.raises(ValueError, match="frequency_index"):
        elphy.export_inversion_mat(tmp_path / "x.mat", p)


def test_custom_direction_names(tmp_path):
    from scipy.io import loadmat

    p, field = _payload()
    f = tmp_path / "inv.mat"
    elphy.export_inversion_mat(f, p, frequency_index=0, direction_names=("Ux", "Uy", "Uz"))
    m = loadmat(str(f))
    assert np.allclose(m["Ux"], field[:, :, :, 0, 0])
    assert "Xmotion" not in m


def test_nifti_export_components(tmp_path):
    nib = pytest.importorskip("nibabel")
    p, field = _payload()
    paths = elphy.export_inversion_nifti(tmp_path / "nii", p, frequency_index=0)
    # 3 directions x (real, imag) + mask + magnitude = 8 files.
    assert len(paths) == 8
    img = nib.load([q for q in paths if q.endswith("ux_real.nii.gz")][0])
    assert np.allclose(img.get_fdata(), field[:, :, :, 0, 0].real, atol=1e-5)
    # Voxel spacing lands in the affine.
    assert np.allclose(np.abs(np.diag(img.affine))[:3], [3.0, 3.0, 3.0])


def test_export_wavefield_dispatch(tmp_path):
    p, _ = _payload(nfreq=1)
    elphy.export_wavefield(tmp_path / "a.npz", p)
    assert (tmp_path / "a.npz").exists()
    elphy.export_wavefield(tmp_path / "b.mat", p)
    assert (tmp_path / "b.mat").exists()
    with pytest.raises(ValueError, match="cannot infer"):
        elphy.export_wavefield(tmp_path / "c.foo", p)


def test_shear_stiffness_formula():
    from elphy.export import shear_stiffness

    g = np.array([3300 + 1188j, 1000 + 0j, 0 + 0j])
    mu = shear_stiffness(g)
    mag = np.abs(g[0])
    assert np.isclose(mu[0], 2 * mag**2 / (g[0].real + mag))
    assert np.isclose(mu[1], 1000.0)  # an elastic material: mu equals G'
    assert np.isnan(mu[2])


def test_nifti_export_bids_names_and_like(tmp_path):
    nib = pytest.importorskip("nibabel")
    from elphy.export import build_inversion_payload, export_inversion_nifti

    rng = np.random.default_rng(0)
    field = rng.standard_normal((4, 5, 6, 3)) + 1j * rng.standard_normal((4, 5, 6, 3))
    payload = build_inversion_payload(
        field,
        voxel_size=(1.6, 1.6, 1.6),
        frequencies=50.0,
        mask=np.ones((4, 5, 6), bool),
        magnitude=np.ones((4, 5, 6)),
        name="x",
    )
    aff = np.array([[0, -1.6, 0, 10.0], [1.6, 0, 0, -20.0], [0, 0, 1.6, 5.0], [0, 0, 0, 1]])
    like = tmp_path / "t2bet.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 5, 6), np.float32), aff), like)

    out = tmp_path / "out"
    written = export_inversion_nifti(
        out, payload, prefix="sub-T_ses-A", naming="bids", like=like, space="MRE"
    )
    names = sorted(os.path.basename(p) for p in written)
    assert names == sorted(
        [
            "sub-T_ses-A_space-MRE_desc-magnitude_mremap.nii.gz",
            "sub-T_ses-A_space-MRE_desc-mask_mremap.nii.gz",
        ]
        + [
            f"sub-T_ses-A_space-MRE_desc-u{c}_part-{p}_mremap.nii.gz"
            for c in "xyz"
            for p in ("real", "imag")
        ]
    )
    img = nib.load(out / "sub-T_ses-A_space-MRE_desc-ux_part-real_mremap.nii.gz")
    assert np.allclose(img.affine, aff)
    assert np.allclose(img.get_fdata(), field[..., 0].real.astype(np.float32))

    with pytest.raises(ValueError, match="shape"):
        bad = tmp_path / "bad.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), np.float32), aff), bad)
        export_inversion_nifti(out, payload, prefix="y", naming="bids", like=bad)
    with pytest.raises(ValueError, match="naming"):
        export_inversion_nifti(out, payload, prefix="y", naming="other")


def test_nli_export_bids_names(tmp_path):
    nib = pytest.importorskip("nibabel")
    from elphy.export import MaterialPropertyMap, export_nli_nifti, shear_stiffness

    rng = np.random.default_rng(1)
    shape = (3, 4, 5)
    g = rng.uniform(1000, 4000, shape) + 1j * rng.uniform(100, 1500, shape)
    payload = MaterialPropertyMap(
        shear_modulus_pa=g,
        bulk_modulus_pa=g * 10,
        density_kg_m3=np.full(shape, 1000 + 0j),
        damping_ratio=g.imag / (2 * g.real),
        rayleigh_composition=np.zeros(shape),
        voxel_size_mm=np.array([2.0, 2.0, 2.0]),
        magnitude=np.ones((6, 6, 6)),
        magnitude_voxel_size_mm=np.array([1.0, 1.0, 1.0]),
        name="nli",
        metadata={"solver": "test"},
    )
    out = tmp_path / "out"
    written = export_nli_nifti(out, payload, prefix="sub-T_ses-A", naming="bids")
    names = sorted(os.path.basename(p) for p in written)
    assert names == sorted(
        [
            f"sub-T_ses-A_space-MRE_desc-{d}_mremap.nii.gz"
            for d in ("Gp", "Gpp", "Kp", "Kpp", "rhop", "rhopp", "DR", "RC", "mu")
        ]
        + ["sub-T_ses-A_space-MRE_desc-magnitude_T2w.nii.gz", "sub-T_ses-A_space-MRE_mremap.json"]
    )
    mu = nib.load(out / "sub-T_ses-A_space-MRE_desc-mu_mremap.nii.gz").get_fdata()
    assert np.allclose(mu, shear_stiffness(g).astype(np.float32))
    meta = json.loads((out / "sub-T_ses-A_space-MRE_mremap.json").read_text())
    assert meta["solver"] == "test" and meta["Units"]["mu"] == "Pa"
    # the structural image is on its own grid: its own voxel size
    mag = nib.load(out / "sub-T_ses-A_space-MRE_desc-magnitude_T2w.nii.gz")
    assert np.allclose(np.diag(mag.affine)[:3], [1.0, 1.0, 1.0])
