"""Tests for elphy.overview and `elphy overview`."""

import re

import numpy as np
import pytest
from click.testing import CliRunner

from elphy.cli import main
from elphy.overview import _unwrapped_share, overview_path, write_overview
from elphy.pipeline import process_bids_mre

from .test_pipeline import STEM, _write_bids_run

pytest.importorskip("matplotlib")
nib = pytest.importorskip("nibabel")

pytestmark = pytest.mark.filterwarnings("ignore:.*MotionToVoxelMatrix gives:UserWarning")


def _images(text):
    return re.findall(r'<img alt="([^"]*)" src="data:image/png;base64,', text)


def test_overview_path():
    path = overview_path("/data/bids", "sub-TEST", "A", 2)
    assert path == (
        "/data/bids/derivatives/elphy/sub-TEST/ses-A/figures/sub-TEST_ses-A_run-2_overview.html"
    )


def test_write_overview_full_run(tmp_path):
    _write_bids_run(tmp_path, noise=0.05)
    process_bids_mre(tmp_path, "TEST", "A", mask_method="otsu", erode=0)

    path = write_overview(tmp_path, "TEST", "A", n_slices=4)

    assert path == overview_path(tmp_path, "TEST", "A")
    text = open(path, encoding="utf-8").read()
    assert text.startswith("<!DOCTYPE html>")
    assert f"MRE overview: {STEM}" in text
    for heading in ("Summary", "Acquisition", "Masks", "Phase", "Wavefield", "OSS-SNR"):
        assert f"<h2>{heading}</h2>" in text
    assert "Missing derivatives" not in text
    assert _images(text) == [
        "orthogonal views with masks",
        "axial mosaic with masks",
        "wrapped phase",
        "unwrapped phase",
        "wavefield real part",
        "wavefield amplitude",
        "OSS-SNR mosaic",
    ]
    assert "Final mask volume (mL)" in text
    assert "Vibration frequency (Hz)" in text
    ignore = (tmp_path / "derivatives" / "elphy" / ".bidsignore").read_text().split()
    assert ignore == ["**/mre/", "**/figures/"]

    # Writing again neither duplicates the .bidsignore line nor fails.
    write_overview(tmp_path, "TEST", "A", n_slices=4)
    ignore = (tmp_path / "derivatives" / "elphy" / ".bidsignore").read_text().split()
    assert ignore == ["**/mre/", "**/figures/"]


def test_write_overview_after_mask_only_notes_missing(tmp_path):
    _write_bids_run(tmp_path)
    process_bids_mre(tmp_path, "TEST", "A", mask_method="otsu", mask_only=True)
    out = tmp_path / "custom" / "ov.html"

    path = write_overview(tmp_path, "TEST", "A", out_path=out)

    assert path == str(out)
    text = out.read_text(encoding="utf-8")
    assert "Missing derivatives" in text
    assert "unwrapped phase (desc-unwrapped)" in text
    assert "<h2>Wavefield</h2>" not in text and "<h2>OSS-SNR</h2>" not in text
    # The raw phase stands in for the masked phase; no unwrapped figure.
    assert "wrapped phase" in _images(text) and "unwrapped phase" not in _images(text)
    # An explicit out_path leaves the derivative dataset's .bidsignore alone.
    ignore = (tmp_path / "derivatives" / "elphy" / ".bidsignore").read_text().split()
    assert ignore == ["**/mre/"]


def test_write_overview_needs_the_raw_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="MREref"):
        write_overview(tmp_path, "TEST", "A")


def test_unwrapped_share_ignores_whole_volume_shifts():
    cycles = np.zeros((4, 4, 2, 2))
    cycles[..., 0] = 1  # offset 1: the whole volume moved one branch up
    cycles[0, 0, 0, 1] = -1  # offset 2: one voxel unwrapped
    valid = np.ones_like(cycles, bool)
    assert _unwrapped_share(cycles, valid) == pytest.approx(100.0 / 32)
    valid[0, 0, 0, :] = False
    assert _unwrapped_share(cycles, valid) == 0.0


def test_cli_overview(tmp_path):
    _write_bids_run(tmp_path)
    process_bids_mre(tmp_path, "TEST", "A", mask_method="otsu")
    out = tmp_path / "ov.html"

    result = CliRunner().invoke(
        main,
        [
            "overview",
            str(tmp_path),
            "--sub",
            "TEST",
            "--ses",
            "A",
            "-o",
            str(out),
            "--slices",
            "3",
        ],
    )

    assert result.exit_code == 0, result.output
    assert result.output.strip() == str(out)
    assert out.exists()

    bad = CliRunner().invoke(main, ["overview", str(tmp_path), "--sub", "NOPE", "--ses", "A"])
    assert bad.exit_code != 0
    assert "not found" in bad.output
