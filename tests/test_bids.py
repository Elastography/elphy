"""Tests for elphy.bids (BIDS layout and draft MRE metadata)."""

import json

import numpy as np
import pytest
from click.testing import CliRunner

import elphy
from elphy import bids
from elphy.cli import main

from .test_io import _write_mbmre_mat


def _snapshots(n_offsets=4, shape=(5, 4, 3, 3), seed=0):
    """Real per-offset motion A*cos(2*pi*k/N + phi), offset axis 3."""
    rng = np.random.default_rng(seed)
    amp = rng.random(shape)
    phi = rng.uniform(-np.pi, np.pi, shape)
    k = np.arange(n_offsets).reshape((1, 1, 1, -1, 1))
    return amp[:, :, :, None, :] * np.cos(2 * np.pi * k / n_offsets + phi[:, :, :, None, :])


@pytest.mark.parametrize("n_offsets", [3, 4, 8])
@pytest.mark.parametrize("flip", [False, True])
def test_harmonic_to_offsets_inverts_temporal_harmonic(n_offsets, flip):
    snaps = _snapshots(n_offsets)
    u = elphy.temporal_harmonic(snaps, offset_axis=3, flip=flip)
    back = elphy.harmonic_to_offsets(u, n_offsets, offset_axis=3, flip=flip)
    # Pure first-harmonic motion is recovered exactly, in acquisition order.
    np.testing.assert_allclose(back, snaps, atol=1e-12)
    np.testing.assert_allclose(elphy.temporal_harmonic(back, flip=flip), u, atol=1e-12)


def test_harmonic_to_offsets_keeps_only_drive_frequency():
    snaps = _snapshots(8) + 0.3  # add a temporal mean (DC)
    u = elphy.temporal_harmonic(snaps)
    back = elphy.harmonic_to_offsets(u, 8)
    np.testing.assert_allclose(back, snaps - 0.3, atol=1e-12)
    np.testing.assert_allclose(elphy.harmonic_to_offsets(u, 8, dc=0.3), snaps, atol=1e-12)
    with pytest.raises(ValueError, match="at least 3"):
        elphy.harmonic_to_offsets(u, 2)


def test_validate_mre_metadata():
    ok = {"VibrationFrequency": 50, "NumberOfPhaseOffsets": 4, "WavefieldUnits": "um"}
    assert bids.validate_mre_metadata(ok) == []
    assert (
        bids.validate_mre_metadata({"VibrationFrequency": [30, 50, 70], "NumberOfPhaseOffsets": 8})
        == []
    )
    problems = bids.validate_mre_metadata({"VibrationFrequency": -1, "WavefieldUnits": "mm"})
    assert any("NumberOfPhaseOffsets" in p for p in problems)
    assert any("positive number" in p for p in problems)
    assert any("WavefieldUnits" in p for p in problems)
    phase = {"VibrationFrequency": 50, "NumberOfPhaseOffsets": 4, "PhaseUnwrapped": True}
    assert any("PhaseUnwrappingMethod" in p for p in bids.validate_mre_metadata(phase, "phase"))
    assert any("PhaseUnwrapped" in p for p in bids.validate_mre_metadata(ok, "phase"))


def test_write_mre_sidecar_merges(tmp_path):
    path = tmp_path / "mre" / "sub-01_run-1.json"
    bids.write_mre_sidecar(path, VibrationFrequency=np.float64(50.0), NumberOfPhaseOffsets=None)
    meta = bids.write_mre_sidecar(path, NumberOfPhaseOffsets=4)
    assert meta == {"VibrationFrequency": 50.0, "NumberOfPhaseOffsets": 4}
    assert bids.read_mre_sidecar(path) == meta
    assert bids.read_mre_sidecar(tmp_path / "missing.json") == {}
    assert bids.write_mre_sidecar(path, update=False, Foo=1) == {"Foo": 1}


def _bids_run(tmp_path, n_offsets=4, sidecar=True):
    nib = pytest.importorskip("nibabel")
    snaps = _snapshots(n_offsets, shape=(6, 5, 4, 3))
    u = elphy.temporal_harmonic(snaps, offset_axis=3)
    d = tmp_path / "bids" / "sub-01" / "ses-A" / "mre"
    d.mkdir(parents=True)
    aff = np.diag([1.6, 1.6, 1.6, 1.0])
    prefix = "sub-01_ses-A_run-1"
    for i, c in enumerate("xyz"):
        for part in ("real", "imag"):
            arr = getattr(u[..., i], part).astype(np.float32)
            nib.save(nib.Nifti1Image(arr, aff), d / f"{prefix}_u{c}_{part}.nii.gz")
    nib.save(
        nib.Nifti1Image(np.ones((6, 5, 4), np.float32), aff), d / f"{prefix}_magnitude.nii.gz"
    )
    if sidecar:
        bids.write_mre_sidecar(
            d / f"{prefix}.json", VibrationFrequency=50.0, NumberOfPhaseOffsets=n_offsets
        )
    return tmp_path / "bids", snaps


def test_bids_wavefield_offsets(tmp_path):
    root, snaps = _bids_run(tmp_path)
    (run,) = bids.find_bids_mre(root)
    field, zooms, meta = bids.load_bids_wavefield(run)
    assert field.shape == (6, 5, 4, 3) and np.iscomplexobj(field)
    assert zooms == pytest.approx((1.6, 1.6, 1.6))
    out, meta = bids.bids_wavefield_offsets(run)
    assert meta["VibrationFrequency"] == 50.0
    np.testing.assert_allclose(out, snaps, atol=1e-5)  # float32 storage


def test_bids_wavefield_offsets_needs_offset_count(tmp_path):
    root, snaps = _bids_run(tmp_path, sidecar=False)
    (run,) = bids.find_bids_mre(root)
    with pytest.raises(ValueError, match="NumberOfPhaseOffsets"):
        bids.bids_wavefield_offsets(run)
    assert bids.bids_wavefield_offsets(run, n_offsets=4)[0].shape == snaps.shape


def test_phase_sourcedata_round_trip_and_unwrap(tmp_path):
    pytest.importorskip("nibabel")
    x = np.linspace(0, 6 * np.pi, 16)
    ramp = np.broadcast_to(x[:, None, None, None, None], (16, 8, 4, 4, 3))
    wrapped = elphy.wrap_to_pi(ramp)
    d = tmp_path / "sourcedata" / "sub-01" / "mre"

    with pytest.raises(ValueError, match="PhaseUnwrappingMethod"):
        bids.export_phase_sourcedata(d, "sub-01_run-1", ramp, 1.6, 50, unwrapped=True)
    with pytest.raises(ValueError, match="5-D"):
        bids.export_phase_sourcedata(d, "sub-01_run-1", ramp[..., 0], 1.6, 50, unwrapped=False)

    nii, side = bids.export_phase_sourcedata(d, "sub-01_run-1", wrapped, 1.6, 50, unwrapped=False)
    meta = json.loads(open(side).read())
    assert meta["PhaseUnwrapped"] is False
    assert meta["NumberOfPhaseOffsets"] == 4
    assert meta["DimensionOrder"] == ["x", "y", "z", "offset", "direction"]
    assert bids.validate_mre_metadata(meta, "phase") == []

    phase, zooms, meta = bids.load_phase_sourcedata(nii)
    np.testing.assert_allclose(phase, wrapped, atol=1e-6)
    phase, _, meta = bids.load_phase_sourcedata(nii, unwrap=True)
    assert meta["PhaseUnwrapped"] is True and "unwrap_field" in meta["PhaseUnwrappingMethod"]
    # Unwrapping removes the 2*pi jumps (up to a global 2*pi*k offset).
    np.testing.assert_allclose(np.diff(phase, axis=0), np.diff(ramp, axis=0), atol=1e-5)


def test_cli_mbmre2nifti_writes_sidecar(tmp_path):
    pytest.importorskip("nibabel")
    mat = tmp_path / "mbmre_for_inversion.mat"
    _write_mbmre_mat(mat)
    args = ["mbmre2nifti", str(mat), "--prefix", "sub-01_run-1", "-o", str(tmp_path / "o")]
    result = CliRunner().invoke(main, [*args, "--n-offsets", "4", "--wavefield-units", "um"])
    assert result.exit_code == 0, result.output
    meta = json.loads((tmp_path / "o" / "sub-01_run-1.json").read_text())
    assert meta == {
        "NumberOfPhaseOffsets": 4,
        "VibrationFrequency": 50.0,
        "WavefieldTemporalHarmonic": 1,
        "WavefieldUnits": "um",
    }


def test_cli_mre_sidecar_annotates_runs(tmp_path):
    root, _ = _bids_run(tmp_path, sidecar=False)
    result = CliRunner().invoke(main, ["mre-sidecar", str(root), "--vibration-frequency", "50"])
    assert result.exit_code == 0, result.output
    assert "missing required field NumberOfPhaseOffsets" in result.output

    result = CliRunner().invoke(
        main, ["mre-sidecar", str(root), "--n-offsets", "4", "--offsets-in-order"]
    )
    assert result.exit_code == 0, result.output
    assert "missing" not in result.output
    side = root / "sub-01" / "ses-A" / "mre" / "sub-01_ses-A_run-1.json"
    assert json.loads(side.read_text()) == {
        "NumberOfPhaseOffsets": 4,
        "TemporalOffsetsReversed": False,
        "VibrationFrequency": 50.0,
    }
