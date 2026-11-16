"""Automatic brain masking of MRE data with pre-trained nnU-Net models.

Wraps `nnU-Net v2 <https://github.com/MIC-DKFZ/nnUNet>`_ (Isensee et al.,
*Nat. Methods* 18 (2021) 203) to predict a binary brain mask from the MRE
magnitude image.  The released model was trained by J. D. Squire on 77
manually masked brain MRE exams from several studies (1.6 mm isotropic,
~150 x 150 x 64).

BIDS layout
-----------
Inputs and outputs follow the layout elphy's NIfTI exporters write (see
``elphy mbmre2nifti`` / ``elphy nli2nifti``)::

    <bids>/sub-<label>/[ses-<label>/]mre/<prefix>_magnitude.nii.gz   input
    <bids>/sub-<label>/[ses-<label>/]mre/<prefix>_mask.nii.gz        training label
    <bids>/derivatives/nnunet/sub-<label>/[ses-<label>/]mre/
        <prefix>_acq-nnUNet_mask.nii.gz                                prediction
        <prefix>_acq-nnUNet.json                                       provenance

where ``<prefix>`` is e.g. ``sub-01_ses-A_run-1``.  :func:`mask_bids`
writes the predictions (never overwriting the raw ``_mask``), and
:func:`bids_training_cases` reads magnitude / mask pairs for training.

Model weights
-------------
Trained weights are several hundred MB per model and are *not* shipped with
the package.  They are resolved, in order, from:

1. an explicit ``model_dir`` (an nnU-Net trained-model folder),
2. the ``ELPHY_MODELS_DIR`` environment variable,
3. the per-user cache (``$XDG_CACHE_HOME/elphy/models``, default
   ``~/.cache/elphy/models``), downloading the model archive into it on
   first use when a ``url`` is registered for that model in
   :data:`MASK_MODELS`.

A models root uses the same layout as nnU-Net's own ``nnUNet_results``
directory (``<root>/<DatasetXXX_Name>/nnUNetTrainer__nnUNetPlans__<config>``),
so an existing ``nnUNet_results`` folder can be used directly as
``ELPHY_MODELS_DIR``.  :func:`package_model` builds a slim, distributable
archive (final weights only, optimizer state stripped) from a full nnU-Net
training run.

Training a new model is done with nnU-Net's own command-line tools;
:func:`write_nnunet_dataset` writes a raw dataset in nnU-Net's layout and
:func:`write_grouped_splits` writes cross-validation folds that keep every
case of one subject in the same fold.

Axis convention
---------------
Volumes are ``[x, y, z]`` arrays in the voxel orientation of elphy's BIDS
``mre`` NIfTI files (that of ``mre_toolbox``'s ``t2stack.nii``, which the
model was trained on).  nnU-Net uses only the voxel spacing, not the
affine, so a volume in a different voxel orientation must be reoriented
before prediction.

Requires the optional ``nnunet`` extra (``pip install elphy[nnunet]``), which
pulls in PyTorch and ``nnunetv2``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

__all__ = [
    "MaskModel",
    "MASK_MODELS",
    "BrainMasker",
    "predict_mask",
    "keep_largest_component",
    "models_dir",
    "resolve_model_dir",
    "fetch_model",
    "package_model",
    "mask_bids",
    "bids_training_cases",
    "write_nnunet_dataset",
    "write_grouped_splits",
]


@dataclass(frozen=True)
class MaskModel:
    """A registered pre-trained nnU-Net masking model.

    Attributes
    ----------
    dataset : str
        nnU-Net dataset folder name, e.g. ``"Dataset418_BrainMagnitudeMRE"``.
    description : str
        One-line summary.
    configuration : str
        Default nnU-Net configuration (``"3d_fullres"`` or ``"2d"``).
    url : str or None
        Download URL of a :func:`package_model` archive, or ``None`` if the
        model must be supplied locally.
    sha256 : str or None
        Expected SHA-256 of the archive at ``url``.
    """

    dataset: str
    description: str
    configuration: str = "3d_fullres"
    url: str | None = None
    sha256: str | None = None


#: Pre-trained brain-masking models, keyed by short name.  The magnitude
#: model's cross-validated Dice is 0.970 (3d_fullres) over 77 subjects.
MASK_MODELS = {
    "brain-magnitude": MaskModel(
        dataset="Dataset418_BrainMagnitudeMRE",
        description="Brain mask from the MRE magnitude image.",
    ),
}

_TRAINER_PLANS = "nnUNetTrainer__nnUNetPlans"
# Checkpoint entries nnU-Net's predictor reads; everything else (optimizer
# state, grad scaler, training logs) is only needed to resume training.
_INFERENCE_KEYS = (
    "network_weights",
    "init_args",
    "trainer_name",
    "inference_allowed_mirroring_axes",
)


def models_dir():
    """Return the models root: ``$ELPHY_MODELS_DIR`` or the per-user cache."""
    env = os.environ.get("ELPHY_MODELS_DIR")
    if env:
        return env
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "elphy", "models")


def _get_model(model):
    if isinstance(model, MaskModel):
        return model
    try:
        return MASK_MODELS[model]
    except KeyError:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MASK_MODELS)}") from None


def _is_trained_model_folder(path):
    return os.path.isfile(os.path.join(path, "plans.json")) and os.path.isfile(
        os.path.join(path, "dataset.json")
    )


def resolve_model_dir(model="brain-magnitude", configuration=None, model_dir=None, download=True):
    """Locate the nnU-Net trained-model folder for ``model``.

    Parameters
    ----------
    model : str or MaskModel
        Registered model name (see :data:`MASK_MODELS`).
    configuration : str, optional
        ``"3d_fullres"`` or ``"2d"``; defaults to the model's configuration.
    model_dir : str or path-like, optional
        Explicit location.  May be the trained-model folder itself (holding
        ``plans.json``, ``dataset.json`` and ``fold_*``), its dataset folder,
        or a models root in ``nnUNet_results`` layout.
    download : bool
        Fetch the model into :func:`models_dir` if it is missing and a URL
        is registered.

    Returns
    -------
    str
        Path to the trained-model folder, suitable for
        :class:`BrainMasker`.

    Raises
    ------
    FileNotFoundError
        If the model cannot be found or downloaded.
    """
    spec = _get_model(model)
    config = configuration or spec.configuration
    leaf = f"{_TRAINER_PLANS}__{config}"

    roots = [os.fspath(model_dir)] if model_dir is not None else [models_dir()]
    for root in roots:
        for cand in (root, os.path.join(root, leaf), os.path.join(root, spec.dataset, leaf)):
            if _is_trained_model_folder(cand):
                return cand

    if model_dir is None and download and spec.url:
        fetch_model(spec)
        cand = os.path.join(models_dir(), spec.dataset, leaf)
        if _is_trained_model_folder(cand):
            return cand

    raise FileNotFoundError(
        f"no trained model for {spec.dataset} ({config}) under {roots[0]!r}. Pass model_dir=, "
        "or set ELPHY_MODELS_DIR to a folder laid out like nnUNet_results "
        f"(<root>/{spec.dataset}/{leaf}). See the 'Automatic masking' docs page."
    )


def _sha256(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_model(model, root=None, url=None, sha256=None):
    """Download and unpack a :func:`package_model` archive into ``root``.

    Parameters
    ----------
    model : str or MaskModel
        Registered model; its ``url``/``sha256`` are used unless overridden.
    root : str or path-like, optional
        Models root to unpack into.  Default :func:`models_dir`.
    url, sha256 : str, optional
        Override the registered download URL / checksum.

    Returns
    -------
    str
        The models root the archive was unpacked into.
    """
    import tempfile
    import urllib.request
    import zipfile

    spec = _get_model(model)
    url = url or spec.url
    sha256 = sha256 or spec.sha256
    if not url:
        raise ValueError(f"no download URL registered for {spec.dataset}")
    root = os.fspath(root) if root is not None else models_dir()
    os.makedirs(root, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = os.path.join(tmp, "model.zip")
        urllib.request.urlretrieve(url, archive)
        if sha256 and _sha256(archive) != sha256.lower():
            raise OSError(f"checksum mismatch for {url}")
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                dest = os.path.realpath(os.path.join(root, name))
                if not dest.startswith(os.path.realpath(root) + os.sep):
                    raise OSError(f"unsafe path {name!r} in {url}")
            zf.extractall(root)
    return root


def package_model(trained_model_dir, out_path, folds=None, checkpoint="checkpoint_final.pth"):
    """Write a slim, distributable archive of a trained nnU-Net model.

    Keeps ``dataset.json``, ``plans.json``, the cross-validation
    ``postprocessing.json`` (if present) and, for each fold, ``checkpoint``
    reduced to the entries inference needs (dropping optimizer state).  The
    archive unpacks into a models root as
    ``<DatasetXXX_Name>/nnUNetTrainer__nnUNetPlans__<config>/...``, so it can
    be uploaded (e.g. as a GitHub release asset or to Zenodo) and fetched
    with :func:`fetch_model`.  Requires PyTorch.

    Parameters
    ----------
    trained_model_dir : str or path-like
        nnU-Net trained-model folder (``.../DatasetXXX_Name/nnUNetTrainer__
        nnUNetPlans__<config>``).
    out_path : str or path-like
        Destination ``.zip`` path.
    folds : sequence of int, optional
        Folds to include.  Default: every ``fold_*`` holding ``checkpoint``.
    checkpoint : str
        Checkpoint filename to package.

    Returns
    -------
    str
        SHA-256 of the written archive (for :class:`MaskModel`).
    """
    import glob
    import io
    import zipfile

    import torch

    src = os.path.abspath(os.fspath(trained_model_dir))
    if not _is_trained_model_folder(src):
        raise FileNotFoundError(f"{src!r} is not an nnU-Net trained-model folder")
    prefix = os.path.join(os.path.basename(os.path.dirname(src)), os.path.basename(src))

    if folds is None:
        fold_dirs = sorted(glob.glob(os.path.join(src, "fold_*")))
        fold_dirs = [d for d in fold_dirs if os.path.isfile(os.path.join(d, checkpoint))]
    else:
        fold_dirs = [os.path.join(src, f"fold_{f}") for f in folds]
    if not fold_dirs:
        raise FileNotFoundError(f"no fold_*/{checkpoint} under {src!r}")

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in ("dataset.json", "plans.json"):
            zf.write(os.path.join(src, name), os.path.join(prefix, name))
        pp = glob.glob(os.path.join(src, "crossval_results_folds_*", "postprocessing.json"))
        if pp:
            zf.write(pp[0], os.path.join(prefix, "postprocessing.json"))
        for d in fold_dirs:
            ckpt = torch.load(os.path.join(d, checkpoint), map_location="cpu", weights_only=False)
            slim = {k: ckpt[k] for k in _INFERENCE_KEYS if k in ckpt}
            buf = io.BytesIO()
            torch.save(slim, buf)
            zf.writestr(os.path.join(prefix, os.path.basename(d), checkpoint), buf.getvalue())
    return _sha256(out_path)


def keep_largest_component(mask):
    """Keep only the largest 26-connected foreground component of ``mask``.

    This is the post-processing nnU-Net's cross-validation selected for all
    of the brain-masking models.
    """
    from scipy import ndimage

    mask = np.asarray(mask, dtype=bool)
    labels, n = ndimage.label(mask, structure=np.ones((3,) * mask.ndim))
    if n <= 1:
        return mask
    sizes = np.bincount(labels.ravel())[1:]
    return labels == (np.argmax(sizes) + 1)


def _default_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BrainMasker:
    """A loaded nnU-Net masking model, reusable across many volumes.

    Loading the ensemble of fold checkpoints takes a few seconds, so batch
    work should build one masker and call it per volume.

    Parameters
    ----------
    model : str or MaskModel
        Registered model name (see :data:`MASK_MODELS`).
    model_dir : str or path-like, optional
        Explicit model location (see :func:`resolve_model_dir`).
    configuration : str, optional
        ``"3d_fullres"`` (default) or ``"2d"``.
    folds : sequence of int, optional
        Folds to ensemble.  Default: every ``fold_*`` holding ``checkpoint``.
    device : str or torch.device, optional
        ``"cuda"``, ``"cpu"``, ...  Default: CUDA when available.
    checkpoint : str
        Checkpoint filename inside each ``fold_*``.
    use_mirroring : bool
        Test-time mirroring augmentation (nnU-Net default; ~8x slower in 3-D).
    largest_component : bool
        Apply :func:`keep_largest_component` to the prediction.
    """

    def __init__(
        self,
        model="brain-magnitude",
        model_dir=None,
        configuration=None,
        folds=None,
        device=None,
        checkpoint="checkpoint_final.pth",
        use_mirroring=True,
        largest_component=True,
    ):
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        self.spec = _get_model(model)
        self.model_dir = resolve_model_dir(self.spec, configuration, model_dir)
        with open(os.path.join(self.model_dir, "dataset.json")) as f:
            self.channel_names = json.load(f)["channel_names"]
        self.largest_component = largest_component
        if folds is None:
            folds = sorted(
                int(d[len("fold_") :])
                for d in os.listdir(self.model_dir)
                if d[len("fold_") :].isdigit()
                and os.path.isfile(os.path.join(self.model_dir, d, checkpoint))
            )
            if not folds:
                raise FileNotFoundError(f"no fold_*/{checkpoint} under {self.model_dir!r}")
        self.folds = tuple(folds)
        self.configuration = os.path.basename(self.model_dir).rsplit("__", 1)[-1]

        device = torch.device(device) if device is not None else _default_device()
        self._predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=use_mirroring,
            perform_everything_on_device=device.type == "cuda",
            device=device,
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False,
        )
        self._predictor.initialize_from_trained_model_folder(
            self.model_dir,
            use_folds=self.folds,
            checkpoint_name=checkpoint,
        )

    def __call__(self, images, voxel_size):
        """Predict a brain mask.

        Parameters
        ----------
        images : array_like or sequence of array_like
            One ``[x, y, z]`` volume per model channel, in channel order
            (e.g. ``magnitude`` or ``(magnitude, phase)``).  A single array
            is accepted for one-channel models.
        voxel_size : float or sequence of float
            Voxel spacing ``(dx, dy, dz)`` in mm.

        Returns
        -------
        numpy.ndarray of bool
            Brain mask, shape ``[x, y, z]``.
        """
        from .export import _as_spacing

        if isinstance(images, np.ndarray) and images.ndim == 3:
            images = [images]
        images = [np.asarray(im, dtype=np.float32) for im in images]
        if len(images) != len(self.channel_names):
            raise ValueError(
                f"model expects {len(self.channel_names)} channel(s) "
                f"{list(self.channel_names.values())}, got {len(images)}"
            )
        shape = images[0].shape
        if any(im.shape != shape for im in images) or len(shape) != 3:
            raise ValueError("images must be 3-D [x, y, z] volumes of identical shape")
        dx, dy, dz = _as_spacing(voxel_size)

        # nnU-Net's default NIfTI reader (SimpleITK) yields [z, y, x] arrays
        # with spacing in the same reversed order; match it exactly.
        data = np.stack([np.nan_to_num(im).transpose(2, 1, 0) for im in images])
        props = {"spacing": [float(dz), float(dy), float(dx)]}
        seg = self._predictor.predict_single_npy_array(data, props, None, None, False)
        mask = np.asarray(seg).transpose(2, 1, 0) > 0
        return keep_largest_component(mask) if self.largest_component else mask


def predict_mask(images, voxel_size, model="brain-magnitude", **kwargs):
    """Predict a brain mask in one call.

    Convenience wrapper around :class:`BrainMasker`; ``kwargs`` are passed
    to its constructor.  Build a :class:`BrainMasker` directly to mask many
    volumes without reloading the model each time.

    Examples
    --------
    >>> img = nibabel.load("sub-01/ses-A/mre/sub-01_ses-A_run-1_magnitude.nii.gz")
    >>> mask = elphy.masking.predict_mask(img.get_fdata(), img.header.get_zooms()[:3])
    """
    return BrainMasker(model, **kwargs)(images, voxel_size)


_MASK_PIPELINE = "nnunet"
_MASK_ACQ = "acq-nnUNet"


def _write_derivative_description(out_dir):
    from . import __version__

    path = os.path.join(out_dir, "dataset_description.json")
    if os.path.exists(path):
        return
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(
            {
                "Name": "elphy nnU-Net brain masks",
                "BIDSVersion": "1.8.0",
                "DatasetType": "derivative",
                "GeneratedBy": [{"Name": "elphy", "Version": __version__}],
            },
            f,
            indent=2,
        )


def mask_bids(
    bids_dir,
    output_dir=None,
    participant_label=None,
    session_label=None,
    masker=None,
    overwrite=False,
    **masker_kwargs,
):
    """Predict brain masks for every MRE run in a BIDS dataset.

    For each ``<prefix>_magnitude.nii.gz`` found by :func:`elphy.bids.find_bids_mre`,
    writes ``<prefix>_acq-nnUNet_mask.nii.gz`` (with the magnitude's
    header) and a ``<prefix>_acq-nnUNet.json`` provenance sidecar to the
    same ``sub-*/[ses-*/]mre`` sub-path of ``output_dir``.

    Parameters
    ----------
    bids_dir : str or path-like
        BIDS dataset root.
    output_dir : str or path-like, optional
        Derivatives root.  Default ``<bids_dir>/derivatives/nnunet``.
    participant_label, session_label : str or sequence of str, optional
        Restrict to these subjects / sessions.
    masker : BrainMasker, optional
        A loaded model.  Default: built from ``masker_kwargs``.
    overwrite : bool
        Re-predict runs whose output mask already exists.

    Returns
    -------
    list of str
        The mask paths written.
    """
    import nibabel as nib

    from . import __version__
    from .bids import find_bids_mre

    root = os.path.abspath(os.fspath(bids_dir))
    out_root = os.fspath(output_dir) if output_dir is not None else None
    out_root = out_root or os.path.join(root, "derivatives", _MASK_PIPELINE)

    runs = find_bids_mre(root, participant_label, session_label)
    todo = [
        r
        for r in runs
        if overwrite
        or not os.path.exists(
            os.path.join(out_root, r.subdir, f"{r.prefix}_{_MASK_ACQ}_mask.nii.gz")
        )
    ]
    if not todo:
        return []
    masker = masker or BrainMasker(**masker_kwargs)
    _write_derivative_description(out_root)

    written = []
    for run in todo:
        src = run.path("magnitude")
        img = nib.load(src)
        mask = masker(np.asarray(img.dataobj), img.header.get_zooms()[:3])

        dest_dir = os.path.join(out_root, run.subdir)
        os.makedirs(dest_dir, exist_ok=True)
        header = img.header.copy()
        header.set_data_dtype(np.uint8)
        dest = os.path.join(dest_dir, f"{run.prefix}_{_MASK_ACQ}_mask.nii.gz")
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), img.affine, header), dest)
        sidecar = {
            "Sources": [f"bids:raw:{os.path.join(run.subdir, os.path.basename(src))}"],
            "model": masker.spec.dataset,
            "configuration": masker.configuration,
            "folds": list(masker.folds),
            "largest_component": masker.largest_component,
            "elphy_version": __version__,
        }
        with open(os.path.join(dest_dir, f"{run.prefix}_{_MASK_ACQ}.json"), "w") as f:
            json.dump(sidecar, f, indent=2)
        written.append(dest)
    return written


def bids_training_cases(bids_dir, participant_label=None, session_label=None, case_prefix=""):
    """Yield training cases from the masked MRE runs of a BIDS dataset.

    Pairs each ``<prefix>_magnitude.nii.gz`` with its ``<prefix>_mask.nii.gz``
    (runs without a mask are skipped), in the form
    :func:`write_nnunet_dataset` takes.

    Parameters
    ----------
    bids_dir : str or path-like
        BIDS dataset root.
    participant_label, session_label : str or sequence of str, optional
        Restrict to these subjects / sessions.
    case_prefix : str
        Prepended to each case ID as ``<case_prefix>_<prefix>``; use a study
        name to keep case IDs unique when pooling datasets whose subject
        labels may collide.

    Yields
    ------
    tuple
        ``(case_id, magnitude, mask, voxel_size)``.
    """
    import nibabel as nib

    from .bids import find_bids_mre

    for run in find_bids_mre(bids_dir, participant_label, session_label):
        mask_path = run.path("mask")
        if not os.path.exists(mask_path):
            continue
        img = nib.load(run.path("magnitude"))
        mask = np.asarray(nib.load(mask_path).dataobj) > 0
        case_id = f"{case_prefix}_{run.prefix}" if case_prefix else run.prefix
        yield case_id, np.asarray(img.dataobj), mask, img.header.get_zooms()[:3]


def write_nnunet_dataset(
    directory,
    cases,
    channel_names=("T2",),
    labels=None,
    file_ending=".nii.gz",
):
    """Write training cases as an nnU-Net v2 raw dataset.

    Produces ``imagesTr/<case>_<channel:04d>.nii.gz``,
    ``labelsTr/<case>.nii.gz`` and ``dataset.json`` under ``directory``,
    which should be ``$nnUNet_raw/DatasetXXX_Name``.  Calling it again on
    the same directory adds cases (e.g. from another study), and
    ``numTraining`` counts every case present.

    Parameters
    ----------
    directory : str or path-like
        Dataset folder to create or add to.
    cases : iterable of tuple
        ``(case_id, images, label, voxel_size)`` per case, e.g. from
        :func:`bids_training_cases`: ``images`` is one ``[x, y, z]`` volume
        or a sequence of them (one per channel), ``label`` an
        integer/boolean ``[x, y, z]`` mask, and ``voxel_size`` the spacing
        in mm.
    channel_names : sequence of str
        Name of each input channel (only used for ``dataset.json``).  The
        released model uses ``"T2"`` for the magnitude image.
    labels : dict, optional
        nnU-Net label map.  Default ``{"background": 0, "brain": 1}``.
    file_ending : str
        Image file extension.

    Returns
    -------
    int
        Number of cases written by this call.
    """
    import nibabel as nib

    from .export import _affine, _as_spacing

    directory = os.fspath(directory)
    images_dir = os.path.join(directory, "imagesTr")
    labels_dir = os.path.join(directory, "labelsTr")
    channels = {str(i): name for i, name in enumerate(channel_names)}
    meta_path = os.path.join(directory, "dataset.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            existing = json.load(f)["channel_names"]
        if existing != channels:
            raise ValueError(f"{meta_path} has channels {existing}, not {channels}")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    n = 0
    for case_id, images, label, voxel_size in cases:
        if isinstance(images, np.ndarray) and images.ndim == 3:
            images = [images]
        if len(images) != len(channel_names):
            raise ValueError(f"case {case_id!r}: expected {len(channel_names)} channel(s)")
        aff = _affine(_as_spacing(voxel_size))
        for i, im in enumerate(images):
            p = os.path.join(images_dir, f"{case_id}_{i:04d}{file_ending}")
            nib.save(nib.Nifti1Image(np.asarray(im, dtype=np.float32), aff), p)
        p = os.path.join(labels_dir, f"{case_id}{file_ending}")
        nib.save(nib.Nifti1Image(np.asarray(label, dtype=np.uint8), aff), p)
        n += 1

    dataset = {
        "channel_names": channels,
        "labels": labels or {"background": 0, "brain": 1},
        "numTraining": sum(f.endswith(file_ending) for f in os.listdir(labels_dir)),
        "file_ending": file_ending,
    }
    with open(meta_path, "w") as f:
        json.dump(dataset, f, indent=4)
    return n


def _subject_of(case_id):
    """Group key of a case ID: everything up to its ``sub-<label>`` entity."""
    import re

    m = re.match(r"^(.*?sub-[^_]+)", case_id)
    return m.group(1) if m else case_id


def write_grouped_splits(path, case_groups, n_folds=5, seed=12345):
    """Write nnU-Net cross-validation folds that never split a subject.

    nnU-Net's default folds are drawn per *case*; when one subject
    contributes several cases (several sessions or runs) that leaks the
    subject between training and validation and inflates the
    cross-validated Dice.  This writes a ``splits_final.json`` with whole
    subjects assigned to folds, which nnU-Net uses in place of its own split
    when present.

    Parameters
    ----------
    path : str or path-like
        Output file, normally
        ``$nnUNet_preprocessed/DatasetXXX_Name/splits_final.json``
        (write it after ``nnUNetv2_plan_and_preprocess``, before training).
    case_groups : dict or iterable of str
        Maps each case ID to its group, or just the case IDs, in which case
        each is grouped by its BIDS subject (everything up to its
        ``sub-<label>`` entity, so ``PTE_sub-01_ses-A_run-1`` groups as
        ``PTE_sub-01``).
    n_folds : int
        Number of folds.
    seed : int
        Seed for the group shuffle.

    Returns
    -------
    list of dict
        The ``[{"train": [...], "val": [...]}, ...]`` folds written.
    """
    if not isinstance(case_groups, dict):
        case_groups = {c: _subject_of(c) for c in case_groups}
    groups = sorted(set(case_groups.values()))
    if len(groups) < n_folds:
        raise ValueError(f"{len(groups)} groups is fewer than n_folds={n_folds}")
    order = np.random.default_rng(seed).permutation(len(groups))
    fold_of = {groups[g]: i % n_folds for i, g in enumerate(order)}
    cases = sorted(case_groups)
    splits = [
        {
            "train": [c for c in cases if fold_of[case_groups[c]] != k],
            "val": [c for c in cases if fold_of[case_groups[c]] == k],
        }
        for k in range(n_folds)
    ]
    with open(os.fspath(path), "w") as f:
        json.dump(splits, f, indent=4)
    return splits
