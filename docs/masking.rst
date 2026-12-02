=================
Automatic masking
=================

:mod:`elphy.masking` predicts a brain mask for the MRE runs of a BIDS
dataset with a pre-trained `nnU-Net v2 <https://github.com/MIC-DKFZ/nnUNet>`_
model, replacing manual masking of the magnitude image.  The model was
trained by J. D. Squire on 77 manually masked brain MRE exams from several
studies (1.6 mm isotropic, ~150 x 150 x 64 voxels).

Within the BIDS pipeline
------------------------

``elphy mre-process --mask-method nnunet`` (:func:`elphy.pipeline.process_bids_mre`)
uses the same model on the run's ``_MREref`` image in place of the classical
``median_otsu`` / ``otsu`` methods of :mod:`elphy.mask`, and writes the result
as ``space-MRE_desc-brain_mask`` in ``derivatives/elphy``.  The model predicts the final
brain mask directly, so pass ``--erode 0`` unless further erosion is wanted.

Installation
------------

Masking needs PyTorch and nnU-Net, which are optional::

    pip install elphy[nnunet]

For GPU inference, install a CUDA build of PyTorch first (see
https://pytorch.org); otherwise the CPU build is used.  A GPU is not
required.  On CPU, one run takes about 70 s with the full five-fold
ensemble, and less with fewer ``--folds``.

Data layout
-----------

Masking reads and writes the BIDS layout elphy's exporters produce (e.g.
``elphy mbmre2nifti --prefix sub-01_ses-A_run-1``)::

    bids/
      sub-01/ses-A/mre/
        sub-01_ses-A_run-1_magnitude.nii.gz        input
        sub-01_ses-A_run-1_mask.nii.gz             label, for training
        sub-01_ses-A_run-1_ux_real.nii.gz ...
      derivatives/nnunet/
        dataset_description.json
        sub-01/ses-A/mre/
          sub-01_ses-A_run-1_acq-nnUNet_mask.nii.gz   predicted mask
          sub-01_ses-A_run-1_acq-nnUNet.json          model provenance

Predictions go to ``derivatives/nnunet``, alongside other pipelines such as
``derivatives/nli``.  The raw ``_mask`` is never modified, so a predicted
mask must be reviewed and copied over explicitly if it is to replace it.
The ``_magnitude`` volumes must be in elphy's voxel orientation (that of
``mre_toolbox``'s ``t2stack.nii``, which the model was trained on), since
nnU-Net uses the voxel spacing but ignores the affine.

Getting the trained weights
---------------------------

The weights are too large for the git repository (2.7 GB per configuration
as nnU-Net saves them, 616 MB for 3D and 413 MB for 2D after
:func:`~elphy.masking.package_model` strips training-only state).  elphy
looks for them, in order:

1. ``model_dir=`` / ``--model-dir``, pointing at a trained-model folder
   (``.../Dataset418_BrainMagnitudeMRE/nnUNetTrainer__nnUNetPlans__3d_fullres``),
   its dataset folder, or a models root;
2. ``$ELPHY_MODELS_DIR``, a models root;
3. the per-user cache ``~/.cache/elphy/models``, downloading the archive
   into it on first use if a URL is registered for the model in
   :data:`elphy.masking.MASK_MODELS`.

A models root has the same layout as nnU-Net's ``nnUNet_results``
directory, so an existing training output folder works as-is::

    export ELPHY_MODELS_DIR=/path/to/nnUNet_results

Predicting masks
----------------

From the command line::

    elphy mask /data/study/bids
    elphy mask /data/study/bids --participant-label 01 --participant-label 02
    elphy mask /data/study/bids --device cuda:1 --folds 0,1,2

Runs that already have a predicted mask are skipped, so an interrupted or
growing dataset can be re-run; ``--overwrite`` re-predicts them.

From Python::

    from elphy.masking import BrainMasker, mask_bids

    masker = BrainMasker(device="cuda")      # load once, reuse
    mask_bids("/data/study/bids", masker=masker)

or, for a single volume::

    import nibabel as nib

    img = nib.load("sub-01_ses-A_run-1_magnitude.nii.gz")
    mask = masker(img.get_fdata(), img.header.get_zooms()[:3])

The mask is post-processed to its largest connected component, the
post-processing nnU-Net's cross-validation selected for this model.

Training a new model
--------------------

Training uses nnU-Net's own tools on the masked runs of one or more BIDS
datasets, and needs a CUDA GPU (several hours to a day per fold for
``3d_fullres``).  Each run's ``_magnitude`` is the image and its ``_mask``
the label, so masks should be reviewed before training on them.

**1. Set nnU-Net's working directories**, which need a lot of space (about
250 GB in total for the original six datasets)::

    export nnUNet_raw=/data/nnUNet_raw
    export nnUNet_preprocessed=/data/nnUNet_preprocessed
    export nnUNet_results=/data/nnUNet_results

**2. Build the training dataset** from BIDS.  Pick an unused dataset ID
(the released model is 418) and run once per study.  ``--case-prefix``
keeps case IDs unique when two studies share subject labels::

    D=$nnUNet_raw/Dataset424_BrainMagnitudeMRE
    elphy mask-dataset /data/PTE/bids   $D --case-prefix PTE
    elphy mask-dataset /data/CIVIC/bids $D --case-prefix CIVIC

**3. Plan and preprocess**::

    nnUNetv2_plan_and_preprocess -d 424 -c 3d_fullres 2d --verify_dataset_integrity

**4. Group the folds by subject.**  nnU-Net's default folds split *cases*,
so a subject with several sessions or runs would land in both training and
validation and inflate the cross-validated Dice.  This writes
``splits_final.json``, which nnU-Net then uses::

    elphy mask-splits $nnUNet_preprocessed/Dataset424_BrainMagnitudeMRE

**5. Train the five folds**, one per GPU at a time::

    CUDA_VISIBLE_DEVICES=0 nnUNetv2_train 424 3d_fullres 0 --npz &
    CUDA_VISIBLE_DEVICES=1 nnUNetv2_train 424 3d_fullres 1 --npz &
    wait   # ...then folds 2, 3, 4

To adapt the existing model to new data instead of training from scratch,
add ``-pretrained_weights <fold_X/checkpoint_final.pth>`` (the new dataset
must use the same plans; see the nnU-Net documentation on pretraining).

**6. Evaluate** and determine post-processing::

    nnUNetv2_find_best_configuration 424 -c 3d_fullres 2d

The cross-validated Dice is written to
``$nnUNet_results/Dataset424_BrainMagnitudeMRE/.../crossval_results_folds_0_1_2_3_4/``.

**7. Use it** straight from the results folder::

    elphy mask /data/study/bids --model-dir \
        $nnUNet_results/Dataset424_BrainMagnitudeMRE/nnUNetTrainer__nnUNetPlans__3d_fullres

The same steps are available from Python through
:func:`~elphy.masking.bids_training_cases`,
:func:`~elphy.masking.write_nnunet_dataset` and
:func:`~elphy.masking.write_grouped_splits`.

Publishing a model
------------------

Package the trained model into a slim archive and note its checksum::

    elphy mask-package \
        $nnUNet_results/Dataset418_BrainMagnitudeMRE/nnUNetTrainer__nnUNetPlans__3d_fullres \
        brain-magnitude-3d_fullres.zip

Upload the archive somewhere persistent, e.g. a Zenodo record (which gives a
citable DOI) or a GitHub release asset (2 GB limit per file).  Then
register its URL and SHA-256 in :data:`elphy.masking.MASK_MODELS`; users
will download it automatically on first use::

    "brain-magnitude": MaskModel(
        dataset="Dataset418_BrainMagnitudeMRE",
        description="...",
        url="https://zenodo.org/records/<id>/files/brain-magnitude-3d_fullres.zip",
        sha256="<printed by elphy mask-package>",
    ),

Before publishing, confirm that sharing weights trained on the study data
is permitted by the relevant IRB protocols and data-use agreements.

Reference
---------

Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a
self-configuring method for deep learning-based biomedical image
segmentation. *Nat Methods* 18, 203-211 (2021).
