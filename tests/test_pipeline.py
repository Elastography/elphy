"""Tests for elphy.io.load_bids_mre, elphy.mask, elphy.pipeline, and `elphy mre-process`."""

import json

import numpy as np
import pytest
from click.testing import CliRunner

from elphy.cli import main
from elphy.io import _mbmre_axes_to_nifti, load_bids_mre
from elphy.mask import brain_mask, erode_inplane
from elphy.pipeline import phase_scale_from_metadata, process_bids_mre

nib = pytest.importorskip("nibabel")

SHAPE = (24, 22, 10)
N_OFF = 4
LABELS = ["Z", "Y", "X"]
AMPLITUDES = {"Z": 0.5, "Y": 0.7, "X": 0.9}

# The phantom's plane wave is not divergence-free, so the motion-axis check
# prefers another map; that warning is tested on its own below.
pytestmark = pytest.mark.filterwarnings("ignore:.*MotionToVoxelMatrix gives:UserWarning")
VOX = (2.5, 2.5, 3.0)
SCALE = 1.764
STEM = "sub-TEST_ses-A_run-1"


def _phantom_mask():
    x, y, z = np.meshgrid(*(np.arange(n) for n in SHAPE), indexing="ij")
    c = [(n - 1) / 2 for n in SHAPE]
    r = ((x - c[0]) / 9) ** 2 + ((y - c[1]) / 8) ** 2 + ((z - c[2]) / 6) ** 2
    return r <= 1.0


def _true_wavefield():
    """Complex first-harmonic phase per direction (in LABELS order), [x y z dir]."""
    x = np.arange(SHAPE[0])[:, None, None]
    psi = 2 * np.pi * x / SHAPE[0] + np.zeros(SHAPE)
    return np.stack(
        [AMPLITUDES[c] * np.exp(1j * (psi + 0.3 * i)) for i, c in enumerate(LABELS)], axis=-1
    )


def _write_bids_run(root, noise=0.0, seed=0, scale=SCALE, extra=None):
    """Write a run in the layout of proc_mbmre_lr_bids.m; return the true wavefield (XYZ)."""
    rng = np.random.default_rng(seed)
    obj = _phantom_mask()
    ref = np.where(obj, 1000.0, 20.0) + rng.normal(0, 5.0, SHAPE)

    amp = _true_wavefield()
    t = 2 * np.pi * np.arange(N_OFF) / N_OFF
    # Chronological series Re(A exp(i t)), stored with the offsets reversed.
    series = np.real(amp[:, :, :, None, :] * np.exp(1j * t)[None, None, None, :, None])
    phase = np.flip(series, axis=3) + rng.normal(0, noise, series.shape)
    phase = np.angle(np.exp(1j * phase))
    phase[0, 0, 0, 0, 0] = np.nan  # F_tot ratios can be NaN outside the object

    mre = root / "sub-TEST" / "ses-A" / "mre"
    mre.mkdir(parents=True)
    aff = np.diag([*VOX, 1.0])
    aff[:3, 3] = VOX  # make_nii origin convention used by proc_mbmre_lr_bids.m
    for name, arr in (
        ("part-phase_MRE", phase),
        ("part-mag_MRE", np.ones_like(phase)),
        ("MREref", ref),
    ):
        img = nib.Nifti1Image(arr.astype(np.float32), aff)
        img.header.set_xyzt_units("mm")
        img.set_sform(aff, code=2)
        nib.save(img, mre / f"{STEM}_{name}.nii.gz")
    meta = {
        "VibrationFrequencyHz": 50,
        "DimensionLabels": ["x", "y", "z", "offset", "direction"],
        "EncodingDirectionLabels": LABELS,
        "OffsetsReversed": True,
        "PhaseToDisplacementScale": scale,
        "VoxelSizeMM": list(VOX),
    }
    if scale is None:
        del meta["PhaseToDisplacementScale"]
    meta.update(extra or {})
    (mre / f"{STEM}_MRE.json").write_text(json.dumps(meta))
    return aff, np.stack([amp[..., LABELS.index(c)] for c in "XYZ"], axis=-1)


def _out(root, suffix):
    return root / "derivatives" / "elphy" / "sub-TEST" / "ses-A" / "mre" / f"{STEM}_{suffix}"


# ---- io ----


def test_mbmre_axes_to_nifti_is_its_own_inverse():
    a = np.arange(4 * 3 * 2 * 5).reshape(4, 3, 2, 5)
    np.testing.assert_array_equal(_mbmre_axes_to_nifti(_mbmre_axes_to_nifti(a)), a)


def test_load_bids_mre(tmp_path):
    aff, _ = _write_bids_run(tmp_path)
    data = load_bids_mre(tmp_path, "sub-TEST", "ses-A", 1)
    assert data.stem == STEM
    assert data.phase.shape == (*SHAPE, N_OFF, 3)
    assert data.reference.shape == SHAPE
    np.testing.assert_allclose(data.affine, aff)
    np.testing.assert_allclose(data.voxel_size_mm, VOX)
    assert data.frequency_hz == 50.0
    assert data.direction_labels == LABELS
    assert data.paths["magnitude"].endswith("_part-mag_MRE.nii.gz")
    assert data.bids_uri("reference") == f"bids:raw:sub-TEST/ses-A/mre/{STEM}_MREref.nii.gz"


def test_load_bids_mre_missing_and_bad_labels(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bids_mre(tmp_path, "TEST", "A")
    with pytest.raises(ValueError, match="alphanumeric"):
        load_bids_mre(tmp_path, "TE_ST", "A")


# ---- mask ----


def test_erode_inplane_matches_matlab_strel_diamond():
    mask = np.zeros((11, 11, 3), dtype=bool)
    mask[2:9, 2:9, :] = True
    out = erode_inplane(mask, radius=2, iterations=1)
    # In-plane only: every slice is eroded identically, none removed.
    expected = np.zeros_like(mask)
    expected[4:7, 4:7, :] = True
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(erode_inplane(mask, iterations=0), mask)
    # As imerode, the volume border is not background.
    full = np.ones((5, 5, 2), dtype=bool)
    np.testing.assert_array_equal(erode_inplane(full), full)


@pytest.mark.parametrize("method", ["otsu", "median_otsu"])
def test_brain_mask_finds_phantom(method):
    kwargs = {}
    if method == "median_otsu":
        pytest.importorskip("dipy")
        # The phantom is only 10 slices thick: a smaller median filter than
        # the brain-sized default keeps its edges.
        kwargs = {"median_radius": 1, "numpass": 1}
    rng = np.random.default_rng(1)
    obj = _phantom_mask()
    mag = np.where(obj, 1000.0, 20.0) + rng.normal(0, 5.0, SHAPE)
    mask = brain_mask(mag, method=method, **kwargs)
    dice = 2 * (mask & obj).sum() / (mask.sum() + obj.sum())
    assert dice > 0.95


@pytest.mark.parametrize("method", ["otsu", "median_otsu"])
def test_brain_mask_fills_dark_interior(method):
    # A dark tube through every slice, like iron-rich pallidum in an MRE
    # magnitude image: open at the top and bottom slice, so only the
    # slice-wise fill closes it.
    kwargs = {}
    if method == "median_otsu":
        pytest.importorskip("dipy")
        # finalize_mask=False: dipy's own clean-up closes a tube this small,
        # though it left 17.5 mL of such holes in a real 192x192x96 run.
        kwargs = {"median_radius": 1, "numpass": 1, "finalize_mask": False}
    rng = np.random.default_rng(2)
    obj = _phantom_mask()
    x, y, _ = np.meshgrid(*(np.arange(n) for n in SHAPE), indexing="ij")
    tube = ((x - 11.5) ** 2 + (y - 10.5) ** 2 <= 2.5**2) & obj
    mag = np.where(obj & ~tube, 1000.0, 20.0) + rng.normal(0, 5.0, SHAPE)
    filled = brain_mask(mag, method=method, **kwargs)
    assert filled[tube].all()
    unfilled = brain_mask(mag, method=method, fill_holes=False, **kwargs)
    assert unfilled[tube].mean() < 0.5


def test_brain_mask_rejects_unknown_method():
    with pytest.raises(ValueError, match="method"):
        brain_mask(np.ones((4, 4, 4)), method="bet2")


# ---- pipeline ----


def test_process_bids_mre_outputs(tmp_path):
    aff, expected = _write_bids_run(tmp_path, noise=0.01)
    written = process_bids_mre(tmp_path, "TEST", "A", mask_method="otsu")

    deriv = tmp_path / "derivatives" / "elphy"
    desc = json.loads((deriv / "dataset_description.json").read_text())
    assert desc["DatasetType"] == "derivative"
    assert desc["GeneratedBy"][0]["Name"] == "elphy"
    assert "**/mre/" in (deriv / ".bidsignore").read_text()

    names = [
        "space-MRE_desc-brain_mask",
        "space-MRE_desc-brain_MREref",
        "space-MRE_desc-eroded_mask",
        "space-MRE_desc-final_mask",
        "space-MRE_desc-masked_MREref",
        "part-phase_space-MRE_desc-masked_MRE",
        "part-phase_space-MRE_desc-unwrapped_MRE",
        "space-MRE_desc-displacement_MRE",
        "part-real_space-MRE_desc-wavefield_MRE",
        "part-imag_space-MRE_desc-wavefield_MRE",
        "space-MRE_desc-osssnr_MRE",
    ]
    for name in names:
        nii, js = _out(tmp_path, f"{name}.nii.gz"), _out(tmp_path, f"{name}.json")
        assert str(nii) in written and str(js) in written
        img = nib.load(nii)
        # Same grid as the raw run, including the translation and sform code.
        np.testing.assert_allclose(img.affine, aff)
        assert int(img.header["sform_code"]) == 2
        assert "Sources" in json.loads(js.read_text())

    assert nib.load(_out(tmp_path, "space-MRE_desc-displacement_MRE.nii.gz")).shape == (
        *SHAPE,
        N_OFF,
        3,
    )
    assert nib.load(_out(tmp_path, "part-real_space-MRE_desc-wavefield_MRE.nii.gz")).shape == (
        *SHAPE,
        3,
    )

    final = np.asarray(nib.load(_out(tmp_path, "space-MRE_desc-final_mask.nii.gz")).dataobj) > 0
    eroded = np.asarray(nib.load(_out(tmp_path, "space-MRE_desc-eroded_mask.nii.gz")).dataobj) > 0
    np.testing.assert_array_equal(final, eroded)

    re = nib.load(_out(tmp_path, "part-real_space-MRE_desc-wavefield_MRE.nii.gz")).get_fdata()
    im = nib.load(_out(tmp_path, "part-imag_space-MRE_desc-wavefield_MRE.nii.gz")).get_fdata()
    wave = re + 1j * im
    # Added phase noise of 0.01 rad gives ~0.0125 per component after scaling.
    err = np.abs(wave[final] - SCALE * expected[final])
    assert np.median(err) < 0.02 and err.max() < 0.1
    assert np.all(wave[~final] == 0)

    meta = json.loads(_out(tmp_path, "part-real_space-MRE_desc-wavefield_MRE.json").read_text())
    assert meta["EncodingDirectionLabels"] == ["X", "Y", "Z"]
    assert meta["VibrationFrequencyHz"] == 50.0
    assert meta["FieldOfViewMM"] == pytest.approx([s * v for s, v in zip(SHAPE, VOX)])
    assert np.isfinite(meta["OSSSNR"]) and meta["OSSSNR"] > 0
    assert meta["VolumeMeanRemoved"] is False
    assert np.array(meta["OffsetWrapCycles"]).shape == (N_OFF, 3)
    snr_map = nib.load(_out(tmp_path, "space-MRE_desc-osssnr_MRE.nii.gz")).get_fdata()
    assert snr_map.shape == SHAPE and np.all(snr_map[~final] == 0) and snr_map.max() > 0
    assert "Units" not in meta
    assert (
        meta["Sources"][-1] == f"bids::sub-TEST/ses-A/mre/{STEM}_space-MRE_desc-final_mask.nii.gz"
    )


def test_process_bids_mre_motion_to_voxel(tmp_path):
    from elphy.motion_axes import DEFAULT_MOTION_TO_VOXEL, motion_to_voxel_matrix

    _write_bids_run(tmp_path)
    with pytest.warns(UserWarning, match="MotionToVoxelMatrix gives"):
        process_bids_mre(tmp_path, "TEST", "A", mask_method="otsu")
    wave = json.loads(_out(tmp_path, "part-real_space-MRE_desc-wavefield_MRE.json").read_text())
    disp = json.loads(_out(tmp_path, "space-MRE_desc-displacement_MRE.json").read_text())
    M = np.array(wave["MotionToVoxelMatrix"])
    np.testing.assert_array_equal(M, motion_to_voxel_matrix("XYZ"))
    # Columns follow each file's own label order (Z, Y, X for the displacement).
    np.testing.assert_array_equal(np.array(disp["MotionToVoxelMatrix"]), M[:, ::-1])
    np.testing.assert_array_equal(M[:, 1], DEFAULT_MOTION_TO_VOXEL["Y"])
    check = wave["MotionAxisCheck"]
    assert check["MatrixIsBest"] is False
    assert check["BestDivergenceCurlRatio"] < check["DivergenceCurlRatio"]


def test_process_bids_mre_motion_to_voxel_from_sidecar(tmp_path):
    axes = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}
    _write_bids_run(tmp_path, extra={"MotionToVoxelAxes": axes})
    process_bids_mre(tmp_path, "TEST", "A", mask_method="otsu", check_axes=False)
    wave = json.loads(_out(tmp_path, "part-real_space-MRE_desc-wavefield_MRE.json").read_text())
    np.testing.assert_array_equal(wave["MotionToVoxelMatrix"], np.eye(3))
    assert wave["MotionToVoxelSource"] == "MotionToVoxelAxes in the MRE sidecar"
    assert "MotionAxisCheck" not in wave


def test_process_bids_mre_phase_scale(tmp_path):
    # No scale or MEG description in the sidecar and none passed: refuse
    # rather than guess.
    _write_bids_run(tmp_path, scale=None)
    with pytest.raises(ValueError, match="MotionEncodingGradient"):
        process_bids_mre(tmp_path, "TEST", "A", mask_method="otsu")

    # An explicit scale wins over the sidecar's.
    _, expected = _write_bids_run(tmp_path / "b")
    process_bids_mre(tmp_path / "b", "TEST", "A", mask_method="otsu", phase_scale=2.5)
    root = tmp_path / "b"
    final = np.asarray(nib.load(_out(root, "space-MRE_desc-final_mask.nii.gz")).dataobj) > 0
    re = nib.load(_out(root, "part-real_space-MRE_desc-wavefield_MRE.nii.gz")).get_fdata()
    im = nib.load(_out(root, "part-imag_space-MRE_desc-wavefield_MRE.nii.gz")).get_fdata()
    np.testing.assert_allclose((re + 1j * im)[final], 2.5 * expected[final], atol=1e-4)
    meta = json.loads(_out(root, "space-MRE_desc-displacement_MRE.json").read_text())
    assert meta["PhaseToDisplacementScale"] == 2.5


# CYCLE / MTSJMRSI: mre3Dmb, 50 Hz, flow-compensated 78 mT/m MEG with
# 1500 us ramps, spin echo, polarity difference stored as the phase.
MEG = {
    "AmplitudeMilliTeslaPerMeter": 78,
    "RampMicroseconds": 1500,
    "Shape": "flow_compensated",
    "RasterMicroseconds": 10,
    "NumberOfBlocks": 2,
}


def test_phase_scale_from_metadata():
    meta = {"VibrationFrequencyHz": 50, "MotionEncodingGradient": MEG, "PolarityCombined": True}
    # calculate_efficiency.m gives 2.466866... um/rad per polarity with
    # gamma = 42.58 MHz/T; elphy's gamma is 2.67513e8 rad/s/T.
    expected = 2.466866412098665 / 2 * (42.58e6 * 2 * np.pi / 267.513e6)
    assert phase_scale_from_metadata(meta) == pytest.approx(expected, rel=1e-12)
    single = dict(meta, PolarityCombined=False)
    assert phase_scale_from_metadata(single) == pytest.approx(2 * expected, rel=1e-12)
    with pytest.raises(ValueError, match="RampMicroseconds"):
        bad = {k: v for k, v in MEG.items() if k != "RampMicroseconds"}
        phase_scale_from_metadata(dict(meta, MotionEncodingGradient=bad))
    with pytest.raises(ValueError, match="PolarityCombined"):
        phase_scale_from_metadata({"VibrationFrequencyHz": 50, "MotionEncodingGradient": MEG})


def test_process_bids_mre_computes_scale_from_meg(tmp_path):
    _, expected = _write_bids_run(
        tmp_path, scale=None, extra={"MotionEncodingGradient": MEG, "PolarityCombined": True}
    )
    process_bids_mre(tmp_path, "TEST", "A", mask_method="otsu")
    meta = json.loads(_out(tmp_path, "space-MRE_desc-displacement_MRE.json").read_text())
    k = phase_scale_from_metadata(
        {"VibrationFrequencyHz": 50, "MotionEncodingGradient": MEG, "PolarityCombined": True}
    )
    assert meta["PhaseToDisplacementScale"] == pytest.approx(k)
    assert "computed" in meta["PhaseToDisplacementScaleSource"]
    assert meta["Units"] == "um"
    final = np.asarray(nib.load(_out(tmp_path, "space-MRE_desc-final_mask.nii.gz")).dataobj) > 0
    re = nib.load(_out(tmp_path, "part-real_space-MRE_desc-wavefield_MRE.nii.gz")).get_fdata()
    im = nib.load(_out(tmp_path, "part-imag_space-MRE_desc-wavefield_MRE.nii.gz")).get_fdata()
    np.testing.assert_allclose((re + 1j * im)[final], k * expected[final], atol=1e-4)


def test_process_bids_mre_keeps_edited_mask(tmp_path):
    _write_bids_run(tmp_path, noise=0.01)
    process_bids_mre(tmp_path, "TEST", "A", mask_method="otsu", mask_only=True)
    assert not _out(tmp_path, "part-phase_space-MRE_desc-unwrapped_MRE.nii.gz").exists()

    # Hand-edit the final mask (as in ITK-SNAP): drop the top slices.
    path = _out(tmp_path, "space-MRE_desc-final_mask.nii.gz")
    img = nib.load(path)
    edited = np.asarray(img.dataobj).copy()
    edited[:, :, 7:] = 0
    nib.save(nib.Nifti1Image(edited, img.affine, img.header), path)

    with pytest.raises(FileExistsError):
        process_bids_mre(tmp_path, "TEST", "A", mask_method="otsu")
    process_bids_mre(tmp_path, "TEST", "A", mask_method="otsu", overwrite=True)
    np.testing.assert_array_equal(np.asarray(nib.load(path).dataobj), edited)
    unwrapped = nib.load(
        _out(tmp_path, "part-phase_space-MRE_desc-unwrapped_MRE.nii.gz")
    ).get_fdata()
    assert np.all(unwrapped[:, :, 7:] == 0)

    # replace_mask reseeds the final mask and keeps the edited one.
    process_bids_mre(tmp_path, "TEST", "A", mask_method="otsu", overwrite=True, replace_mask=True)
    prev = _out(tmp_path, "space-MRE_desc-finalprev_mask.nii.gz")
    np.testing.assert_array_equal(np.asarray(nib.load(prev).dataobj), edited)
    assert _out(tmp_path, "space-MRE_desc-finalprev_mask.json").exists()
    assert np.asarray(nib.load(path).dataobj)[:, :, 7:].any()


def test_cli_mre_process(tmp_path):
    _write_bids_run(tmp_path, noise=0.01)
    runner = CliRunner()
    args = ["mre-process", str(tmp_path), "--sub", "TEST", "--ses", "A", "--mask-method", "otsu"]
    result = runner.invoke(main, [*args, "--displacement-units", "um"])
    assert result.exit_code == 0, result.output
    assert str(_out(tmp_path, "part-real_space-MRE_desc-wavefield_MRE.nii.gz")) in result.output
    meta = json.loads(_out(tmp_path, "space-MRE_desc-displacement_MRE.json").read_text())
    assert meta["Units"] == "um"

    again = runner.invoke(main, args)
    assert again.exit_code != 0
    assert "already exist" in again.output
