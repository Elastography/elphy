"""Console script for elphy."""

import os
import sys

import click


@click.group()
@click.version_option()
def main():
    """elphy: MR elastography processing toolkit."""


_n_offsets_option = click.option(
    "--n-offsets",
    type=click.IntRange(min=3),
    default=None,
    help="Number of phase offsets acquired per vibration cycle (NumberOfPhaseOffsets).",
)
_units_option = click.option(
    "--wavefield-units",
    type=click.Choice(["rad", "um"]),
    default=None,
    help="Units of the u{x,y,z} wavefield (WavefieldUnits).",
)


@main.command("mbmre2nifti")
@click.argument("mat_path", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--prefix",
    required=True,
    help="Filename prefix for the written NIfTI files, e.g. sub-DEV3_ses-A_run-1.",
)
@click.option(
    "-o",
    "--out",
    "out_dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Output directory. Default: an 'mbmre_nifti' directory next to MAT_PATH.",
)
@_n_offsets_option
@_units_option
def mbmre2nifti(mat_path, prefix, out_dir, n_offsets, wavefield_units):
    """Convert a historical mbmre_for_inversion.mat handoff to NIfTI.

    Writes MAGNITUDE, MASK, and per-direction real/imag motion NIfTI
    volumes (see :func:`elphy.export.export_inversion_nifti`), in the
    same voxel orientation as mre_toolbox's own t2stack.nii/maskx.nii
    (see :func:`elphy.io.load_mbmre_for_inversion`), plus a <prefix>.json
    MRE sidecar (see :mod:`elphy.bids`) with the drive frequency from
    mreParams and, when given, the offset count and wavefield units.
    """
    from .bids import write_mre_sidecar
    from .export import export_inversion_nifti
    from .io import load_mbmre_for_inversion

    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(mat_path)), "mbmre_nifti")

    payload = load_mbmre_for_inversion(mat_path)
    written = export_inversion_nifti(out_dir, payload, prefix=prefix)
    sidecar = os.path.join(out_dir, f"{prefix}.json")
    freqs = payload.frequencies_hz.tolist()
    write_mre_sidecar(
        sidecar,
        VibrationFrequency=freqs[0] if len(freqs) == 1 else freqs,
        NumberOfPhaseOffsets=n_offsets,
        WavefieldUnits=wavefield_units,
        WavefieldTemporalHarmonic=1,
    )
    for p in [*written, sidecar]:
        click.echo(p)


@main.command("mre-sidecar")
@click.argument("bids_dir", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--vibration-frequency",
    type=float,
    multiple=True,
    help="Drive frequency in Hz (VibrationFrequency). Repeat for multifrequency runs.",
)
@_n_offsets_option
@_units_option
@click.option(
    "--offsets-reversed/--offsets-in-order",
    default=None,
    help="Whether the offset axis was reversed before the temporal FFT (TemporalOffsetsReversed).",
)
@click.option(
    "--participant-label",
    multiple=True,
    help="Subject(s) to annotate, with or without 'sub-'. Repeatable. Default: all.",
)
@click.option(
    "--session-label",
    multiple=True,
    help="Session(s) to annotate, with or without 'ses-'. Repeatable. Default: all.",
)
def mre_sidecar(
    bids_dir,
    vibration_frequency,
    n_offsets,
    wavefield_units,
    offsets_reversed,
    participant_label,
    session_label,
):
    """Add MRE acquisition metadata to the runs of a BIDS dataset.

    Writes or updates <prefix>.json next to every
    sub-*/[ses-*/]mre/<prefix>_magnitude.nii.gz, keeping fields already
    there unless they are given again. Reports runs still missing required
    fields.
    """
    from .bids import find_bids_mre, validate_mre_metadata, write_mre_sidecar

    freqs = list(vibration_frequency)
    runs = find_bids_mre(bids_dir, participant_label or None, session_label or None)
    for run in runs:
        path = os.path.join(run.directory, f"{run.prefix}.json")
        meta = write_mre_sidecar(
            path,
            VibrationFrequency=(freqs[0] if len(freqs) == 1 else freqs) or None,
            NumberOfPhaseOffsets=n_offsets,
            WavefieldUnits=wavefield_units,
            TemporalOffsetsReversed=offsets_reversed,
        )
        problems = validate_mre_metadata(meta, "run")
        click.echo(path + ("" if not problems else "  (" + "; ".join(problems) + ")"))


@main.command("nli2nifti")
@click.argument("mat_path", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--prefix",
    required=True,
    help="Filename prefix for the written NIfTI/JSON files, e.g. sub-DEV3_ses-A_run-1.",
)
@click.option(
    "-o",
    "--out",
    "out_dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Output directory. Default: an 'nli_nifti' directory next to MAT_PATH.",
)
def nli2nifti(mat_path, prefix, out_dir):
    """Convert an NLI *.ReconProps.mat material-property handoff to NIfTI.

    Writes real/imaginary shear modulus, bulk modulus, and density, a
    damping-ratio map, a Rayleigh-composition classification, and the
    structural MagIm reference as NIfTI volumes (see
    :func:`elphy.export.export_nli_nifti`), in the same voxel orientation
    as mre_toolbox's own maskx.nii/t2stack.nii (see
    :func:`elphy.io.load_nli_reconprops`), plus a JSON sidecar with the
    reconstruction parameters.
    """
    from .export import export_nli_nifti
    from .io import load_nli_reconprops

    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(mat_path)), "nli_nifti")

    payload = load_nli_reconprops(mat_path)
    written = export_nli_nifti(out_dir, payload, prefix=prefix)
    for p in written:
        click.echo(p)


_label_options = [
    click.option(
        "--participant-label",
        multiple=True,
        help="Subject(s) to process, with or without 'sub-'. Repeatable. Default: all.",
    ),
    click.option(
        "--session-label",
        multiple=True,
        help="Session(s) to process, with or without 'ses-'. Repeatable. Default: all.",
    ),
]


def _with_label_options(f):
    for option in reversed(_label_options):
        f = option(f)
    return f


def _folds(value):
    return None if value is None else [int(f) for f in value.split(",")]


@main.command("mask")
@click.argument("bids_dir", type=click.Path(exists=True, file_okay=False))
@click.option(
    "-o",
    "--out",
    "out_dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Derivatives directory. Default: BIDS_DIR/derivatives/nnunet.",
)
@_with_label_options
@click.option(
    "--model",
    default="brain-magnitude",
    show_default=True,
    help="Registered model name (see elphy.masking.MASK_MODELS).",
)
@click.option(
    "--model-dir",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="nnU-Net trained-model folder or models root. Default: $ELPHY_MODELS_DIR "
    "or the elphy model cache.",
)
@click.option(
    "-c",
    "--configuration",
    type=click.Choice(["3d_fullres", "2d"]),
    default=None,
    help="nnU-Net configuration. Default: the model's (3d_fullres).",
)
@click.option("--folds", default=None, help="Comma-separated folds to ensemble. Default: all.")
@click.option(
    "--device", default=None, help="Torch device, e.g. cuda, cuda:1, cpu. Default: auto."
)
@click.option("--overwrite", is_flag=True, help="Re-predict runs that already have a mask.")
def mask(
    bids_dir,
    out_dir,
    participant_label,
    session_label,
    model,
    model_dir,
    configuration,
    folds,
    device,
    overwrite,
):
    """Predict brain masks for the MRE runs of a BIDS dataset with nnU-Net.

    Reads every sub-*/[ses-*/]mre/<prefix>_magnitude.nii.gz in BIDS_DIR and
    writes <prefix>_acq-nnUNet_mask.nii.gz plus a JSON provenance sidecar to
    the same sub-path of the derivatives directory. Runs that already have
    a mask there are skipped unless --overwrite is given. Requires the
    'mask' extra (pip install elphy[mask]).
    """
    from .masking import mask_bids

    written = mask_bids(
        bids_dir,
        output_dir=out_dir,
        participant_label=participant_label or None,
        session_label=session_label or None,
        overwrite=overwrite,
        model=model,
        model_dir=model_dir,
        configuration=configuration,
        folds=_folds(folds),
        device=device,
    )
    for p in written:
        click.echo(p)


@main.command("mask-dataset")
@click.argument("bids_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("dataset_dir", type=click.Path(file_okay=False))
@_with_label_options
@click.option(
    "--case-prefix",
    default="",
    help="Prefix for case IDs (e.g. a study name), to keep them unique when "
    "pooling several BIDS datasets into one DATASET_DIR.",
)
def mask_dataset(bids_dir, dataset_dir, participant_label, session_label, case_prefix):
    """Add the masked MRE runs of BIDS_DIR to an nnU-Net training dataset.

    Each run's <prefix>_magnitude.nii.gz becomes an image and its
    <prefix>_mask.nii.gz the label. DATASET_DIR should be
    $nnUNet_raw/DatasetXXX_Name; run once per BIDS dataset to pool studies.
    """
    from .masking import bids_training_cases, write_nnunet_dataset

    cases = bids_training_cases(
        bids_dir,
        participant_label=participant_label or None,
        session_label=session_label or None,
        case_prefix=case_prefix,
    )
    n = write_nnunet_dataset(dataset_dir, cases)
    click.echo(f"wrote {n} case(s) to {dataset_dir}")


@main.command("mask-splits")
@click.argument("preprocessed_dir", type=click.Path(exists=True, file_okay=False))
@click.option("-k", "--n-folds", default=5, show_default=True, help="Number of folds.")
@click.option("--seed", default=12345, show_default=True, help="Seed for the subject shuffle.")
def mask_splits(preprocessed_dir, n_folds, seed):
    """Write subject-grouped cross-validation folds for an nnU-Net dataset.

    PREPROCESSED_DIR is $nnUNet_preprocessed/DatasetXXX_Name, after
    nnUNetv2_plan_and_preprocess. Cases are grouped by their sub-<label>
    entity so no subject is split between training and validation; writes
    splits_final.json there, which nnUNetv2_train then uses.
    """
    from .masking import write_grouped_splits

    gt = os.path.join(preprocessed_dir, "gt_segmentations")
    if not os.path.isdir(gt):
        raise click.UsageError(f"{gt} not found; run nnUNetv2_plan_and_preprocess first")
    cases = [f[: -len(".nii.gz")] for f in os.listdir(gt) if f.endswith(".nii.gz")]
    path = os.path.join(preprocessed_dir, "splits_final.json")
    splits = write_grouped_splits(path, cases, n_folds=n_folds, seed=seed)
    for k, fold in enumerate(splits):
        click.echo(f"fold {k}: {len(fold['train'])} train, {len(fold['val'])} val")
    click.echo(path)


@main.command("mask-package")
@click.argument("trained_model_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("out_path", type=click.Path(dir_okay=False))
@click.option("--folds", default=None, help="Comma-separated folds to include. Default: all.")
def mask_package(trained_model_dir, out_path, folds):
    """Write a slim, distributable zip of an nnU-Net TRAINED_MODEL_DIR.

    Keeps the final checkpoint of each fold without optimizer state, plus
    dataset.json, plans.json and postprocessing.json. Prints the archive's
    SHA-256 for registering it in elphy.masking.MASK_MODELS.
    """
    from .masking import package_model

    click.echo(package_model(trained_model_dir, out_path, folds=_folds(folds)))


if __name__ == "__main__":
    sys.exit(main())  # pragma: no cover
