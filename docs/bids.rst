====================
BIDS layout for MRE
====================

There is no BIDS extension for MR elastography yet.  elphy reads and writes
the layout below and records the acquisition metadata it needs as a working
draft toward one, following the precedent of the qMRI-BIDS extension
(BEP001).  :mod:`elphy.bids` implements it.

Layout
------

::

    bids/
      sub-01/ses-A/mre/
        sub-01_ses-A_run-1.json                 run metadata
        sub-01_ses-A_run-1_magnitude.nii.gz
        sub-01_ses-A_run-1_mask.nii.gz
        sub-01_ses-A_run-1_u{x,y,z}_{real,imag}.nii.gz
      sourcedata/sub-01/ses-A/mre/
        sub-01_ses-A_run-1_phase.nii.gz         [x, y, z, offset, direction]
        sub-01_ses-A_run-1_phase.json           phase metadata
      derivatives/
        nli/sub-01/ses-A/mre/sub-01_ses-A_run-1_acq-NLI_*
        nnunet/sub-01/ses-A/mre/sub-01_ses-A_run-1_acq-nnUNet_mask.nii.gz

The ``u{x,y,z}`` volumes are the processed **wavefield**: the complex
amplitude of motion at the drive frequency for each direction (the first
temporal harmonic, :func:`elphy.wavefield.temporal_harmonic`).  The phase
it was computed from goes in ``sourcedata``.  That phase is stored *after*
image reconstruction and polarity combination, and its sidecar records
whether it has also been spatially unwrapped.

Run metadata
------------

``mre/<prefix>.json``, written by ``elphy mbmre2nifti`` or added to an
existing dataset with ``elphy mre-sidecar``:

==============================  ========  =============================================
Field                           Required  Description
==============================  ========  =============================================
``VibrationFrequency``          yes       Drive frequency in Hz (a list for
                                          multifrequency runs).
``NumberOfPhaseOffsets``        yes       Phase offsets (snapshots) acquired per
                                          vibration cycle.
``WavefieldUnits``              no        ``"rad"`` (unwrapped phase) or ``"um"``.
``WavefieldTemporalHarmonic``   no        Temporal harmonic stored (1 = drive
                                          frequency).
``TemporalOffsetsReversed``     no        Whether the offset axis was reversed before
                                          the temporal FFT (conjugating the wavefield).
``MotionEncodingSensitivity``   no        Phase per displacement in rad/um.
==============================  ========  =============================================

``VibrationFrequency`` and ``NumberOfPhaseOffsets`` are what is needed to
go back from the wavefield to the phase offsets: offset ``k`` is the motion
at time ``t_k = k / (N f)`` and is resynthesized as
``Re(U exp(2 pi i k / N))`` by :func:`elphy.wavefield.harmonic_to_offsets`
(or, for a BIDS run, :func:`elphy.bids.bids_wavefield_offsets`).  Only the
drive-frequency content comes back.  The temporal mean, higher harmonics
and noise were discarded by the temporal FFT, which is why the phase itself
is kept as ``sourcedata``.  ``TemporalOffsetsReversed`` is needed to return
the offsets in acquisition order, and ``WavefieldUnits`` with
``MotionEncodingSensitivity`` to convert between phase and displacement.

Annotating an existing dataset, e.g. a 50 Hz study with 4 offsets::

    elphy mre-sidecar /data/PTE/bids --vibration-frequency 50 --n-offsets 4

Runs still missing a required field are reported.

Phase sourcedata
----------------

``sourcedata/.../mre/<prefix>_phase.nii.gz`` is a 5-D
``[x, y, z, offset, direction]`` array in radians, with sidecar
``<prefix>_phase.json``:

==========================  ========  ==============================================
Field                       Required  Description
==========================  ========  ==============================================
``VibrationFrequency``      yes       As above.
``NumberOfPhaseOffsets``    yes       As above (matches the offset axis length).
``PhaseUnwrapped``          yes       ``true`` if spatially unwrapped, ``false``
                                      if wrapped to (-pi, pi].
``PhaseUnwrappingMethod``   if true   How it was unwrapped, e.g.
                                      ``"elphy.unwrap_field (skimage)"``;
                                      required when ``PhaseUnwrapped`` is true.
``PolarityCombined``        no        Whether positive/negative motion-encoding
                                      polarities were combined.
``Units``                   no        ``"rad"``.
``DimensionOrder``          no        ``["x", "y", "z", "offset", "direction"]``.
==========================  ========  ==============================================

Writing it from reconstructed phase with elphy's own processing::

    from elphy import combine_encodings, unwrap_field
    from elphy.bids import export_phase_sourcedata

    phase = combine_encodings(raw_phase)          # [x, y, z, offset, direction]
    phase = unwrap_field(phase, mask=mask)
    export_phase_sourcedata(
        "bids/sourcedata/sub-01/ses-A/mre", "sub-01_ses-A_run-1",
        phase, voxel_size=1.6, vibration_frequency=50,
        unwrapped=True, unwrapping_method="elphy.unwrap_field (skimage)",
    )

Wrapped phase can be stored with ``unwrapped=False`` and unwrapped on
reading with ``load_phase_sourcedata(path, unwrap=True, mask=mask)``.
