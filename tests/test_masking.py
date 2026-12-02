"""Tests for elphy.masking (nnU-Net automatic masking).

nnU-Net and PyTorch are optional; the predictor is replaced by a stub here,
so these tests check elphy's side of the contract (axis order, spacing,
model resolution, dataset/split writing) without trained weights.
"""

import hashlib
import json
import os
import sys
import types
import zipfile

import numpy as np
import pytest
from click.testing import CliRunner

from elphy import bids as elphy_bids
from elphy import masking
from elphy.cli import main

DATASET = masking.MASK_MODELS["brain-magnitude"].dataset
LEAF = "nnUNetTrainer__nnUNetPlans__3d_fullres"


def _make_model_folder(path, channels=("T2",)):
    path.mkdir(parents=True)
    (path / "plans.json").write_text("{}")
    (path / "dataset.json").write_text(
        json.dumps({"channel_names": {str(i): c for i, c in enumerate(channels)}})
    )
    (path / "fold_0").mkdir()
    (path / "fold_0" / "checkpoint_final.pth").write_bytes(b"")
    return path


class _StubPredictor:
    """Records its inputs and thresholds channel 0 as the 'segmentation'."""

    calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def initialize_from_trained_model_folder(self, folder, use_folds, checkpoint_name):
        self.folder, self.use_folds = folder, use_folds

    def predict_single_npy_array(self, data, props, prev, out, probs):
        _StubPredictor.calls.append((data, props))
        return (data[0] > 0).astype(np.uint8)


@pytest.fixture
def stub_nnunet(monkeypatch):
    torch = types.ModuleType("torch")
    torch.device = lambda d: types.SimpleNamespace(type=str(d).split(":")[0])
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    predict_mod = types.ModuleType("nnunetv2.inference.predict_from_raw_data")
    predict_mod.nnUNetPredictor = _StubPredictor
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "nnunetv2", types.ModuleType("nnunetv2"))
    monkeypatch.setitem(sys.modules, "nnunetv2.inference", types.ModuleType("nnunetv2.inference"))
    monkeypatch.setitem(sys.modules, "nnunetv2.inference.predict_from_raw_data", predict_mod)
    _StubPredictor.calls = []
    return _StubPredictor


@pytest.fixture
def models_root(tmp_path, monkeypatch):
    root = tmp_path / "models"
    _make_model_folder(root / DATASET / LEAF)
    monkeypatch.setenv("ELPHY_MODELS_DIR", str(root))
    return root


def test_keep_largest_component():
    m = np.zeros((10, 10, 10), dtype=bool)
    m[1:5, 1:5, 1:5] = True  # 64 voxels
    m[7:9, 7:9, 7:9] = True  # 8 voxels
    out = masking.keep_largest_component(m)
    assert out.sum() == 64
    assert not out[8, 8, 8]
    # Diagonal (26-connected) neighbours belong to the same component.
    d = np.zeros((4, 4, 4), dtype=bool)
    d[0, 0, 0] = d[1, 1, 1] = True
    assert masking.keep_largest_component(d).sum() == 2


def test_models_dir_env_and_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("ELPHY_MODELS_DIR", str(tmp_path))
    assert masking.models_dir() == str(tmp_path)
    monkeypatch.delenv("ELPHY_MODELS_DIR")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert masking.models_dir() == str(tmp_path / "cache" / "elphy" / "models")


def test_resolve_model_dir_layouts(models_root):
    leaf = models_root / DATASET / LEAF
    assert masking.resolve_model_dir() == str(leaf)
    for given in (models_root, models_root / DATASET, leaf):
        assert masking.resolve_model_dir(model_dir=given) == str(leaf)


def test_resolve_model_dir_missing_is_helpful(tmp_path, monkeypatch):
    monkeypatch.setenv("ELPHY_MODELS_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="ELPHY_MODELS_DIR"):
        masking.resolve_model_dir(configuration="2d")
    with pytest.raises(ValueError, match="unknown model"):
        masking.resolve_model_dir("not-a-model")


def _zip_model(path):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{DATASET}/{LEAF}/plans.json", "{}")
        zf.writestr(f"{DATASET}/{LEAF}/dataset.json", '{"channel_names": {"0": "T2"}}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_fetch_model_on_first_use(tmp_path, monkeypatch):
    archive = tmp_path / "model.zip"
    sha = _zip_model(archive)
    root = tmp_path / "cache"
    monkeypatch.setenv("ELPHY_MODELS_DIR", str(root))
    spec = masking.MaskModel(DATASET, "test", url=archive.as_uri(), sha256=sha)
    assert masking.resolve_model_dir(spec) == str(root / DATASET / LEAF)

    bad = masking.MaskModel(DATASET, "test", url=archive.as_uri(), sha256="0" * 64)
    with pytest.raises(OSError, match="checksum"):
        masking.fetch_model(bad, root=tmp_path / "other")


def test_fetch_model_rejects_unsafe_paths(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(OSError, match="unsafe"):
        masking.fetch_model(
            masking.MASK_MODELS["brain-magnitude"], root=tmp_path / "r", url=archive.as_uri()
        )
    assert not (tmp_path / "escape.txt").exists()


def test_masker_axis_order_and_spacing(stub_nnunet, models_root):
    rng = np.random.default_rng(0)
    vol = rng.standard_normal((6, 5, 4))
    vol[0, 0, 0] = np.nan
    masker = masking.BrainMasker(largest_component=False)
    out = masker(vol, (1.0, 2.0, 3.0))

    data, props = stub_nnunet.calls[0]
    # nnU-Net sees SimpleITK order: channels first, then [z, y, x].
    assert data.shape == (1, 4, 5, 6)
    assert props == {"spacing": [3.0, 2.0, 1.0]}
    assert out.shape == vol.shape and out.dtype == bool
    np.testing.assert_array_equal(out, np.nan_to_num(vol) > 0)


def test_masker_channel_count_checked(stub_nnunet, models_root):
    masker = masking.BrainMasker()
    vol = np.ones((4, 4, 4))
    with pytest.raises(ValueError, match="1 channel"):
        masker([vol, vol], 1.6)
    with pytest.raises(ValueError, match="identical shape"):
        masker([np.ones((4, 4))], 1.6)


def test_write_nnunet_dataset(tmp_path):
    nib = pytest.importorskip("nibabel")
    rng = np.random.default_rng(1)
    cases = [
        (
            f"SUBJ{i}",
            [rng.random((5, 4, 3)), rng.random((5, 4, 3))],
            rng.random((5, 4, 3)) > 0.5,
            1.6,
        )
        for i in range(2)
    ]
    d = tmp_path / "Dataset999_Test"
    assert masking.write_nnunet_dataset(d, cases, channel_names=("T2", "PHASE")) == 2

    meta = json.loads((d / "dataset.json").read_text())
    assert meta["channel_names"] == {"0": "T2", "1": "PHASE"}
    assert meta["numTraining"] == 2
    assert meta["labels"] == {"background": 0, "brain": 1}
    img = nib.load(d / "imagesTr" / "SUBJ1_0001.nii.gz")
    np.testing.assert_allclose(img.get_fdata(), cases[1][1][1].astype(np.float32))
    assert img.header.get_zooms() == pytest.approx((1.6, 1.6, 1.6))
    lab = np.asarray(nib.load(d / "labelsTr" / "SUBJ0.nii.gz").dataobj)
    np.testing.assert_array_equal(lab, cases[0][2].astype(np.uint8))


def test_write_grouped_splits_never_splits_a_subject(tmp_path):
    case_groups = {f"S{s:02d}_{k:04d}": f"S{s:02d}" for s in range(12) for k in range(3)}
    splits = masking.write_grouped_splits(tmp_path / "splits_final.json", case_groups)
    assert json.loads((tmp_path / "splits_final.json").read_text()) == splits
    assert len(splits) == 5
    val_all = []
    for fold in splits:
        tr = {case_groups[c] for c in fold["train"]}
        va = {case_groups[c] for c in fold["val"]}
        assert not tr & va
        val_all += fold["val"]
    assert sorted(val_all) == sorted(case_groups)
    with pytest.raises(ValueError, match="fewer than"):
        masking.write_grouped_splits(tmp_path / "x.json", {"a": 1, "b": 2})


def test_package_model_strips_training_state(tmp_path):
    torch = pytest.importorskip("torch")
    src = _make_model_folder(tmp_path / "results" / DATASET / LEAF)
    for f in (0, 1):
        (src / f"fold_{f}").mkdir(exist_ok=True)
        torch.save(
            {
                "network_weights": {"w": torch.ones(2)},
                "init_args": {"configuration": "3d_fullres"},
                "trainer_name": "nnUNetTrainer",
                "inference_allowed_mirroring_axes": (0, 1, 2),
                "optimizer_state": {"big": torch.zeros(1000)},
            },
            src / f"fold_{f}" / "checkpoint_final.pth",
        )
    out = tmp_path / "model.zip"
    sha = masking.package_model(src, out)
    assert sha == hashlib.sha256(out.read_bytes()).hexdigest()

    masking.fetch_model(
        masking.MASK_MODELS["brain-magnitude"], root=tmp_path / "m", url=out.as_uri(), sha256=sha
    )
    leaf = tmp_path / "m" / DATASET / LEAF
    ckpt = torch.load(leaf / "fold_1" / "checkpoint_final.pth", weights_only=False)
    assert "optimizer_state" not in ckpt
    assert ckpt["trainer_name"] == "nnUNetTrainer"
    assert (leaf / "plans.json").exists()


def _bids(tmp_path, runs=("sub-01/ses-A", "sub-01/ses-B", "sub-02/ses-A", "sub-03")):
    """A small BIDS tree laid out like ``elphy mbmre2nifti`` output."""
    nib = pytest.importorskip("nibabel")
    rng = np.random.default_rng(2)
    root = tmp_path / "bids"
    aff = np.diag([1.6, 1.6, 1.6, 1.0])
    for run in runs:
        d = root / run / "mre"
        d.mkdir(parents=True)
        prefix = "_".join(run.split("/")) + "_run-1"
        vol = rng.standard_normal((6, 5, 4)).astype(np.float32)
        nib.save(nib.Nifti1Image(vol, aff), d / f"{prefix}_magnitude.nii.gz")
        nib.save(nib.Nifti1Image((vol > 0).astype(np.uint8), aff), d / f"{prefix}_mask.nii.gz")
        nib.save(nib.Nifti1Image(vol, aff), d / f"{prefix}_ux_real.nii.gz")
    # Derivatives must never be picked up as inputs.
    deriv = root / "derivatives" / "nli" / "sub-01" / "ses-A" / "mre"
    deriv.mkdir(parents=True)
    nib.save(nib.Nifti1Image(vol, aff), deriv / "sub-01_ses-A_run-1_acq-NLI_magnitude.nii.gz")
    return root


def test_find_bids_mre_and_label_filters(tmp_path):
    root = _bids(tmp_path)
    runs = elphy_bids.find_bids_mre(root)
    assert [r.prefix for r in runs] == [
        "sub-01_ses-A_run-1",
        "sub-01_ses-B_run-1",
        "sub-02_ses-A_run-1",
        "sub-03_run-1",
    ]
    assert runs[0].subdir == os.path.join("sub-01", "ses-A", "mre")
    assert runs[3].path("mask") == str(root / "sub-03" / "mre" / "sub-03_run-1_mask.nii.gz")

    def prefixes(**kw):
        return [r.prefix for r in elphy_bids.find_bids_mre(root, **kw)]

    assert prefixes(participant_label="01") == ["sub-01_ses-A_run-1", "sub-01_ses-B_run-1"]
    assert prefixes(participant_label=["sub-02", "03"]) == ["sub-02_ses-A_run-1", "sub-03_run-1"]
    assert prefixes(session_label="B") == ["sub-01_ses-B_run-1"]


def test_mask_bids_writes_derivatives(stub_nnunet, models_root, tmp_path):
    nib = pytest.importorskip("nibabel")
    root = _bids(tmp_path)
    written = masking.mask_bids(root)
    assert len(written) == 4 and len(stub_nnunet.calls) == 4

    out = root / "derivatives" / "nnunet"
    mre = out / "sub-01" / "ses-A" / "mre"
    mask_path = mre / "sub-01_ses-A_run-1_acq-nnUNet_mask.nii.gz"
    assert str(mask_path) in written
    src = nib.load(root / "sub-01" / "ses-A" / "mre" / "sub-01_ses-A_run-1_magnitude.nii.gz")
    img = nib.load(mask_path)
    np.testing.assert_allclose(img.affine, src.affine)
    assert img.get_data_dtype() == np.uint8
    side = json.loads((mre / "sub-01_ses-A_run-1_acq-nnUNet.json").read_text())
    assert side["Sources"] == [
        "bids:raw:" + os.path.join("sub-01", "ses-A", "mre", "sub-01_ses-A_run-1_magnitude.nii.gz")
    ]
    assert side["model"] == DATASET and side["folds"] == [0]
    assert side["configuration"] == "3d_fullres"
    desc = json.loads((out / "dataset_description.json").read_text())
    assert desc["DatasetType"] == "derivative"
    # The raw mask is untouched and existing outputs are skipped.
    assert (root / "sub-01" / "ses-A" / "mre" / "sub-01_ses-A_run-1_mask.nii.gz").exists()
    assert masking.mask_bids(root) == []
    assert len(masking.mask_bids(root, participant_label="02", overwrite=True)) == 1


def test_bids_training_cases_and_grouped_splits(tmp_path):
    root = _bids(tmp_path)
    (root / "sub-03" / "mre" / "sub-03_run-1_mask.nii.gz").unlink()
    cases = list(masking.bids_training_cases(root, case_prefix="STUDY"))
    ids = [c[0] for c in cases]
    assert ids == [
        "STUDY_sub-01_ses-A_run-1",
        "STUDY_sub-01_ses-B_run-1",
        "STUDY_sub-02_ses-A_run-1",
    ]
    case_id, mag, mask, zooms = cases[0]
    assert mag.shape == mask.shape == (6, 5, 4) and mask.dtype == bool
    assert zooms == pytest.approx((1.6, 1.6, 1.6))

    splits = masking.write_grouped_splits(tmp_path / "s.json", ids, n_folds=2)
    for fold in splits:
        both_sessions = {"STUDY_sub-01_ses-A_run-1", "STUDY_sub-01_ses-B_run-1"}
        assert both_sessions <= set(fold["train"]) or both_sessions <= set(fold["val"])


def test_write_nnunet_dataset_appends_studies(tmp_path):
    a = _bids(tmp_path / "a", runs=("sub-01", "sub-02"))
    b = _bids(tmp_path / "b", runs=("sub-01",))
    d = tmp_path / "Dataset999_Test"
    assert masking.write_nnunet_dataset(d, masking.bids_training_cases(a, case_prefix="A")) == 2
    assert masking.write_nnunet_dataset(d, masking.bids_training_cases(b, case_prefix="B")) == 1
    assert json.loads((d / "dataset.json").read_text())["numTraining"] == 3
    assert sorted(p.name for p in (d / "labelsTr").iterdir()) == [
        "A_sub-01_run-1.nii.gz",
        "A_sub-02_run-1.nii.gz",
        "B_sub-01_run-1.nii.gz",
    ]
    with pytest.raises(ValueError, match="channels"):
        masking.write_nnunet_dataset(d, [], channel_names=("T2", "PHASE"))


def test_cli_mask_bids(stub_nnunet, models_root, tmp_path):
    root = _bids(tmp_path)
    out = tmp_path / "deriv"
    result = CliRunner().invoke(
        main, ["mask", str(root), "-o", str(out), "--participant-label", "02"]
    )
    assert result.exit_code == 0, result.output
    expected = out / "sub-02" / "ses-A" / "mre" / "sub-02_ses-A_run-1_acq-nnUNet_mask.nii.gz"
    assert result.output.split() == [str(expected)]


def test_cli_mask_dataset_and_splits(tmp_path):
    root = _bids(tmp_path)
    d = tmp_path / "Dataset999_Test"
    result = CliRunner().invoke(main, ["mask-dataset", str(root), str(d), "--case-prefix", "S"])
    assert result.exit_code == 0, result.output
    assert "wrote 4 case(s)" in result.output

    pre = tmp_path / "pre"
    (pre / "gt_segmentations").mkdir(parents=True)
    for f in (d / "labelsTr").iterdir():
        (pre / "gt_segmentations" / f.name).write_bytes(b"")
    result = CliRunner().invoke(main, ["mask-splits", str(pre), "-k", "3"])
    assert result.exit_code == 0, result.output
    splits = json.loads((pre / "splits_final.json").read_text())
    assert len(splits) == 3
    for fold in splits:
        assert {"S_sub-01_ses-A_run-1", "S_sub-01_ses-B_run-1"} & set(fold["val"]) in (
            set(),
            {"S_sub-01_ses-A_run-1", "S_sub-01_ses-B_run-1"},
        )

    result = CliRunner().invoke(main, ["mask-splits", str(tmp_path)])
    assert result.exit_code != 0 and "plan_and_preprocess" in result.output


# ---- nnunet as a mask method of elphy.mask / elphy.pipeline ----


def test_brain_mask_nnunet_method(stub_nnunet, models_root):
    from elphy.mask import MASK_METHODS, brain_mask

    assert "nnunet" in MASK_METHODS
    vol = np.zeros((6, 5, 4))
    vol[1:4, 1:4, 1:3] = 1.0
    mask = brain_mask(vol, method="nnunet", voxel_size=(1.0, 2.0, 3.0))
    assert mask.dtype == bool and mask.shape == vol.shape
    assert np.array_equal(mask, vol > 0)
    assert stub_nnunet.calls[-1][1]["spacing"] == [3.0, 2.0, 1.0]

    with pytest.raises(ValueError, match="voxel_size"):
        brain_mask(vol, method="nnunet")


def test_brain_mask_nnunet_fills_holes(stub_nnunet, models_root):
    # The stub predicts vol > 0; a dark interior (e.g. thalamus at 7 T) is a hole.
    from elphy.mask import brain_mask

    vol = np.zeros((9, 9, 7))
    vol[1:8, 1:8, 1:6] = 1.0
    vol[3:6, 3:6, 2:5] = 0.0
    mask = brain_mask(vol, method="nnunet", voxel_size=(1.0, 1.0, 1.0))
    assert mask[4, 4, 3]
    assert mask.sum() == 7 * 7 * 5
    raw = brain_mask(vol, method="nnunet", voxel_size=(1.0, 1.0, 1.0), fill_holes=False)
    assert not raw[4, 4, 3]


def test_process_bids_mre_nnunet_mask(stub_nnunet, models_root, tmp_path):
    from elphy.pipeline import process_bids_mre

    from .test_pipeline import VOX, _out, _write_bids_run

    bids_root = tmp_path / "bids"
    bids_root.mkdir()
    _write_bids_run(bids_root, noise=0.01)
    process_bids_mre(bids_root, "TEST", "A", mask_method="nnunet", erode=0, mask_only=True)

    assert stub_nnunet.calls[-1][1]["spacing"] == [VOX[2], VOX[1], VOX[0]]
    meta = json.loads(_out(bids_root, "space-MRE_desc-brain_mask.json").read_text())
    assert meta["MaskMethod"] == "nnunet"
    assert meta["MaskParameters"] == {"model": "brain-magnitude"}
    assert _out(bids_root, "space-MRE_desc-final_mask.nii.gz").exists()


def test_cli_mre_process_nnunet(stub_nnunet, models_root, tmp_path):
    from .test_pipeline import _out, _write_bids_run

    bids_root = tmp_path / "bids"
    bids_root.mkdir()
    _write_bids_run(bids_root, noise=0.01)
    runner = CliRunner()
    args = ["mre-process", str(bids_root), "--sub", "TEST", "--ses", "A", "--mask-only"]
    result = runner.invoke(
        main, [*args, "--mask-method", "nnunet", "--model-dir", str(models_root), "--erode", "0"]
    )
    assert result.exit_code == 0, result.output
    meta = json.loads(_out(bids_root, "space-MRE_desc-brain_mask.json").read_text())
    assert meta["MaskParameters"]["model_dir"] == str(models_root)

    bad = runner.invoke(main, [*args, "--mask-method", "otsu", "--device", "cpu", "--overwrite"])
    assert bad.exit_code != 0
    assert "apply only to --mask-method nnunet" in bad.output
