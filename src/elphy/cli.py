"""Console script for elphy."""

import os
import sys

import click


@click.group()
@click.version_option()
def main():
    """elphy: MR elastography processing toolkit."""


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
def mbmre2nifti(mat_path, prefix, out_dir, bids, like, space):
    """Convert a historical mbmre_for_inversion.mat handoff to NIfTI.

    Writes MAGNITUDE, MASK, and per-direction real/imag motion NIfTI
    volumes (see :func:`elphy.export.export_inversion_nifti`), in the
    same voxel orientation as mre_toolbox's own t2stack.nii/maskx.nii
    (see :func:`elphy.io.load_mbmre_for_inversion`). With --bids the
    files are named <prefix>_space-MRE_desc-ux_part-real_mremap.nii.gz
    and so on; --like copies the affine of a NIfTI on the same grid
    (for example the registered t2bet.nii) into every volume.
    """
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
    for p in written:
        click.echo(p)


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
    type=click.Choice(["median_otsu", "otsu"]),
    default="median_otsu",
    show_default=True,
    help="Automatic brain-masking method (median_otsu needs dipy: pip install elphy[mask]).",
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
def mre_process(
    bids_root,
    sub,
    ses,
    run,
    mask_method,
    median_radius,
    numpass,
    erode,
    replace_mask,
    mask_only,
    overwrite,
    pipeline_name,
    displacement_units,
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
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    for p in written:
        click.echo(p)


if __name__ == "__main__":
    sys.exit(main())  # pragma: no cover
