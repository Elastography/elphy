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
@click.option(
    "--bids/--legacy",
    "bids",
    default=False,
    help="Write BIDS-style names (space-<SPACE>, desc-<map>, suffix mremap) "
    "instead of the legacy names.",
)
@click.option(
    "--like",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="NIfTI image on the same grid whose affine and header are written into every volume.",
)
@click.option(
    "--space", default="MRE", show_default=True, help="The space- label of the BIDS names."
)
@_n_offsets_option
@_units_option
def mbmre2nifti(mat_path, prefix, out_dir, bids, like, space, n_offsets, wavefield_units):
    """Convert a historical mbmre_for_inversion.mat handoff to NIfTI.

    Writes MAGNITUDE, MASK, and per-direction real/imag motion NIfTI
    volumes (see :func:`elphy.export.export_inversion_nifti`), in the
    same voxel orientation as mre_toolbox's own t2stack.nii/maskx.nii
    (see :func:`elphy.io.load_mbmre_for_inversion`), plus a JSON MRE
    sidecar (see :mod:`elphy.bids`) with the drive frequency from
    mreParams and, when given, the offset count and wavefield units. With
    --bids the files are named
    <prefix>_part-real_space-MRE_desc-ux_mremap.nii.gz and so on, and the
    sidecar <prefix>_space-MRE_mremap.json (<prefix>.json otherwise);
    --like copies the affine of a NIfTI on the same grid (for example the
    registered t2bet.nii) into every volume.
    """
    from .bids import write_mre_sidecar
    from .export import export_inversion_nifti
    from .io import load_mbmre_for_inversion

    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(mat_path)), "mbmre_nifti")

    payload = load_mbmre_for_inversion(mat_path)
    written = export_inversion_nifti(
        out_dir,
        payload,
        prefix=prefix,
        naming="bids" if bids else "legacy",
        like=like,
        space=space,
    )
    sidecar_name = f"{prefix}_space-{space}_mremap.json" if bids else f"{prefix}.json"
    sidecar = os.path.join(out_dir, sidecar_name)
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
@click.option(
    "--bids/--legacy",
    "bids",
    default=False,
    help="Write BIDS-style names (space-<SPACE>, desc-<map>, suffix mremap) "
    "instead of the legacy names.",
)
@click.option(
    "--like",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="NIfTI image on the same grid whose affine and header are written into every volume.",
)
@click.option(
    "--space", default="MRE", show_default=True, help="The space- label of the BIDS names."
)
def nli2nifti(mat_path, prefix, out_dir, bids, like, space):
    """Convert an NLI *.ReconProps.mat material-property handoff to NIfTI.

    Writes real/imaginary shear modulus, bulk modulus, and density, a
    damping-ratio map, a Rayleigh-composition classification, and the
    structural MagIm reference as NIfTI volumes (see
    :func:`elphy.export.export_nli_nifti`), in the same voxel orientation
    as mre_toolbox's own maskx.nii/t2stack.nii (see
    :func:`elphy.io.load_nli_reconprops`), plus a JSON sidecar with the
    reconstruction parameters. With --bids the maps are named
    <prefix>_space-MRE_desc-{Gp,Gpp,Kp,Kpp,rhop,rhopp,DR,RC,mu}_mremap.nii.gz
    (mu: the shear stiffness 2|G|^2/(G'+|G|)) and the structural image
    <prefix>_space-MRE_desc-magnitude_T2w.nii.gz; --like copies the
    affine of a NIfTI on the same grid into the maps.
    """
    from .export import export_nli_nifti
    from .io import load_nli_reconprops

    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(mat_path)), "nli_nifti")

    payload = load_nli_reconprops(mat_path)
    written = export_nli_nifti(
        out_dir,
        payload,
        prefix=prefix,
        naming="bids" if bids else "legacy",
        like=like,
        space=space,
    )
    for p in written:
        click.echo(p)


@main.command("mre-process")
@click.argument("bids_root", type=click.Path(exists=True, file_okay=False))
@click.option("--sub", required=True, help="Subject label, e.g. VIVO123 (or sub-VIVO123).")
@click.option("--ses", required=True, help="Session label, e.g. A (or ses-A).")
@click.option("--run", default=1, show_default=True, type=int, help="Run index.")
@click.option(
    "--mask-method",
    type=click.Choice(["median_otsu", "otsu", "nnunet"]),
    default="median_otsu",
    show_default=True,
    help="Automatic brain-masking method (median_otsu needs dipy: pip install elphy[mask]; "
    "nnunet needs torch and nnunetv2: pip install elphy[nnunet]).",
)
@click.option(
    "--model",
    default=None,
    help="nnunet: registered model name (see elphy.masking.MASK_MODELS; default brain-magnitude).",
)
@click.option(
    "--model-dir",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="nnunet: trained-model folder or models root. Default: $ELPHY_MODELS_DIR "
    "or the elphy model cache.",
)
@click.option(
    "--device", default=None, help="nnunet: torch device, e.g. cuda, cuda:1, cpu. Default: auto."
)
@click.option(
    "--median-radius",
    type=int,
    default=None,
    help="median_otsu median filter radius in voxels (default 2).",
)
@click.option(
    "--numpass",
    type=int,
    default=None,
    help="median_otsu number of median-filter passes (default 2).",
)
@click.option(
    "--erode",
    default=1,
    show_default=True,
    type=click.IntRange(min=0),
    help="Number of in-plane diamond erosions of the brain mask (MATLAB 'erodes').",
)
@click.option(
    "--replace-mask",
    is_flag=True,
    help="Reseed desc-final_mask from the new eroded mask, keeping the old one as "
    "desc-finalprev_mask (MATLAB 'replacex').",
)
@click.option(
    "--mask-only",
    is_flag=True,
    help="Stop after writing the masks, e.g. to edit desc-final_mask in ITK-SNAP.",
)
@click.option(
    "--overwrite",
    is_flag=True,
    help="Replace existing outputs (never an existing desc-final_mask; see --replace-mask).",
)
@click.option(
    "--pipeline-name",
    default="elphy",
    show_default=True,
    help="Derivative dataset name under BIDS_ROOT/derivatives/.",
)
@click.option(
    "--displacement-units",
    default=None,
    help="Units of the displacement/wavefield outputs for their sidecars, e.g. um.",
)
@click.option(
    "--phase-scale",
    type=float,
    default=None,
    help="Displacement per radian (um/rad). Default: the sidecar's PhaseToDisplacementScale, "
    "else computed from its MotionEncodingGradient and PolarityCombined.",
)
@click.option(
    "--remove-mean",
    is_flag=True,
    help="Subtract each offset volume's mean phase in the mask before the displacement "
    "(also removes real bulk motion). Default: only whole 2*pi cycles are corrected.",
)
def mre_process(
    bids_root,
    sub,
    ses,
    run,
    mask_method,
    model,
    model_dir,
    device,
    median_radius,
    numpass,
    erode,
    replace_mask,
    mask_only,
    overwrite,
    pipeline_name,
    displacement_units,
    phase_scale,
    remove_mean,
):
    """Mask, unwrap, and build the displacement wavefield for a BIDS MRE run.

    FSL-free Python port of mre_toolbox's proc_mbmre_lr_1.m and
    proc_mbmre_2.m (see :func:`elphy.pipeline.process_bids_mre`). Reads the
    run written by proc_mbmre_lr_bids.m from BIDS_ROOT and writes NIfTI +
    JSON derivatives to BIDS_ROOT/derivatives/<pipeline-name>/.
    """
    from .pipeline import process_bids_mre

    mask_kwargs = {}
    if mask_method == "median_otsu":
        if median_radius is not None:
            mask_kwargs["median_radius"] = median_radius
        if numpass is not None:
            mask_kwargs["numpass"] = numpass
    elif median_radius is not None or numpass is not None:
        raise click.UsageError("--median-radius/--numpass apply only to --mask-method median_otsu")
    nnunet_opts = {"model": model, "model_dir": model_dir, "device": device}
    if mask_method == "nnunet":
        mask_kwargs.update({k: v for k, v in nnunet_opts.items() if v is not None})
    elif any(v is not None for v in nnunet_opts.values()):
        raise click.UsageError("--model/--model-dir/--device apply only to --mask-method nnunet")

    try:
        written = process_bids_mre(
            bids_root,
            sub,
            ses,
            run,
            pipeline_name=pipeline_name,
            mask_method=mask_method,
            mask_kwargs=mask_kwargs,
            erode=erode,
            replace_mask=replace_mask,
            mask_only=mask_only,
            overwrite=overwrite,
            displacement_units=displacement_units,
            phase_scale=phase_scale,
            remove_mean=remove_mean,
        )
    except ImportError as exc:
        extra = "nnunet" if mask_method == "nnunet" else "mask"
        raise click.ClickException(
            f"{exc}; --mask-method {mask_method} needs: pip install elphy[{extra}]"
        ) from exc
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    for p in written:
        click.echo(p)


@main.command("overview")
@click.argument("bids_root", type=click.Path(exists=True, file_okay=False))
@click.option("--sub", required=True, help="Subject label, e.g. VIVO123 (or sub-VIVO123).")
@click.option("--ses", required=True, help="Session label, e.g. A (or ses-A).")
@click.option("--run", default=1, show_default=True, type=int, help="Run index.")
@click.option(
    "--pipeline-name",
    default="elphy",
    show_default=True,
    help="Derivative dataset to read, under BIDS_ROOT/derivatives/.",
)
@click.option(
    "-o",
    "--out",
    "out_path",
    type=click.Path(dir_okay=False),
    default=None,
    help="HTML file to write. Default: derivatives/<pipeline-name>/sub-<sub>/ses-<ses>/"
    "figures/<stem>_overview.html.",
)
@click.option(
    "--slices",
    default=12,
    show_default=True,
    type=click.IntRange(min=1),
    help="Axial slices in the mosaics.",
)
def overview(bids_root, sub, ses, run, pipeline_name, out_path, slices):
    """Write a one-page HTML overview of a processed BIDS MRE run.

    Shows the acquisition and processing parameters, mask volume, OSS-SNR,
    wavefield amplitudes and the motion-axis check, with figures of the
    masks, wrapped and unwrapped phase, wavefield and OSS-SNR map (see
    :func:`elphy.overview.write_overview`). The HTML is self-contained.
    Needs matplotlib: pip install elphy[report].
    """
    from .overview import write_overview

    try:
        path = write_overview(
            bids_root,
            sub,
            ses,
            run,
            pipeline_name=pipeline_name,
            out_path=out_path,
            n_slices=slices,
        )
    except (ImportError, FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(path)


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
    'nnunet' extra (pip install elphy[nnunet]).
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
