=======
History
=======

Unreleased
----------

* New ``elphy overview`` (``elphy.overview.write_overview``): a
  self-contained HTML page for checking one processed BIDS MRE run, with
  the acquisition and processing parameters, mask volume, OSS-SNR,
  wavefield amplitudes and the motion-axis check, and figures of the
  masks, wrapped and unwrapped phase, wavefield and OSS-SNR map. Written to
  ``derivatives/<pipeline>/sub-*/ses-*/figures/`` by default. Needs
  matplotlib (new ``report`` extra).
* New ``elphy.motion_axes``: the encoded X, Y, Z motions are one vector,
  mapped to the NIfTI voxel axes by ``u_ijk = MotionToVoxelMatrix @ u``.
  A divergence test on 12 ``recon_lr`` scans (``check_motion_axes``)
  found that encoding direction n lies along ``mbmre_for_inversion.mat``
  dim n, so the ``proc_mbmre_2.m`` labels Z, Y, X were wrong. ``process_bids_mre`` writes ``MotionToVoxelMatrix`` (columns in
  each file's label order) to every direction-indexed sidecar, takes
  ``motion_to_voxel`` or the raw sidecar's ``MotionToVoxelAxes``, and
  records ``MotionAxisCheck`` on the wavefield, warning when another map
  fits better (``check_axes``).
* Encoding directions 1, 2, 3 are labelled Y, X, Z (as in the legacy
  ``proc_mbmre_1.m``), not Z, Y, X. ``DEFAULT_MOTION_TO_VOXEL`` is now
  X = -i, Y = +j, Z = -k: the same physical map with the corrected labels,
  so each label lies along its own NIfTI axis. ``BIDSMRERun.direction_labels``
  defaults to Y, X, Z. Raw sidecars written with Z, Y, X labels must be
  regenerated (or given ``MotionToVoxelAxes``) before rerunning
  ``process_bids_mre``; ``MotionAxisCheck`` warns if they are not.
* ``process_bids_mre`` computes the OSS-SNR with the encoded motion rotated
  into the voxel frame by ``MotionToVoxelMatrix``, so each strain pairs a
  displacement component with the derivative along the same axis. It
  previously paired X, Y, Z with ``mbmre_for_inversion.mat`` dims 1, 2, 3,
  which is not physical (nor ``Strain_SNR.m``'s frame, whose ``meshgrid``
  fit puts x on dim 2 and flips X's sign). OSS-SNR values change; rerun
  older derivatives before comparing.
* ``scripts/dti_to_mre.py`` brings a DTI tensor fit into MRE space (FA, MD,
  V1-V3), with vectors also in the encoded-motion basis (``frame-motion``).
* Add wavefield core (polarity combination, phase unwrapping, Muthupillai
  phase-to-displacement) and MRE data I/O, including a loader for the
  Feng et al. 2025 public dataset.
* BIDS names follow one scheme, with entities in BIDS order (``part``
  before ``space`` before ``desc``): ``process_bids_mre`` derivatives gain
  ``space-MRE`` (e.g. ``<stem>_part-phase_space-MRE_desc-unwrapped_MRE``,
  ``<stem>_space-MRE_desc-final_mask``), and ``mbmre2nifti``/``nli2nifti
  --bids`` put ``part`` first (``<prefix>_part-real_space-MRE_desc-ux_mremap``).
* ``brain_mask(method="median_otsu")`` (the default) now fills holes in 3-D
  and slice by slice, as the ``otsu`` method already did (``fill_holes``,
  default true). Without it, dark iron-rich deep grey matter dropped out of
  the mask (89% of pallidum and 30% of putamen in a test subject).
* ``brain_mask(method="nnunet")`` (and ``elphy mre-process --mask-method
  nnunet``) fills holes the same way (``fill_holes``, default true). On 7 T
  references the predicted mask could leave out the dark thalamus (about half
  of it in a test subject). ``elphy mask`` still writes the raw prediction.
* ``process_bids_mre`` / ``elphy mre-process`` put every offset of an
  encoding direction on one ``2*pi`` branch after spatial unwrapping
  (``wavefield.correct_offset_wraps``). Unwrapping picks its constant per
  volume, and a whole-cycle step between offsets became a spatially uniform
  harmonic motion in the wavefield (as large as the median wave amplitude in
  test subjects). The removed cycles are listed in the sidecars
  (``OffsetWrapCycles``). ``remove_mean`` / ``--remove-mean`` also subtracts
  each volume's mean phase (``wavefield.remove_volume_mean``), which removes
  real bulk motion too and is off by default.
* The OSS-SNR now removes each offset volume's spatial mean first, as
  ``oss_snr_filter.m`` does, and its per-voxel map is written as
  ``<stem>_space-MRE_desc-osssnr_MRE``. Values are still not on the scale of
  historical ``mreParams.oss_snr`` (no pre-filtering or empirical factors).
* ``process_bids_mre`` / ``elphy mre-process`` no longer fall back to
  MATLAB's hard-coded 1.764 phase-to-displacement scale. The scale is
  computed from the raw sidecar's ``MotionEncodingGradient`` and
  ``PolarityCombined`` (``phase_scale_from_metadata``), or taken from
  ``PhaseToDisplacementScale`` (older runs) or ``phase_scale`` /
  ``--phase-scale``.
* Add ``meg_waveform`` (sampled trapezoidal flow-compensated or bipolar MEG)
  and ``meg_encoding_efficiency`` (phase per metre of displacement for any
  sampled MEG waveform), the general form of ``mre_toolbox``'s
  ``calculate_efficiency.m``.
* Add temporal first-harmonic extraction (``temporal_harmonic``) and an
  optional ``harmonic`` step in ``raw_phase_to_wavefield``.
* Add an ``elphy.operators`` module with opt-in wavefield operators:
  curl, divergence, and a radial Butterworth k-space band-pass filter.
* Add an ``elphy.strain`` module with the octahedral shear strain SNR of
  McGarry et al. (2011): strain tensor, time-averaged OSS/ONS, motion-noise
  amplitude, and ``oss_snr`` (scalar and per-voxel distribution).
* Add an ``elphy.export`` module: a solver-agnostic inversion payload with
  writers for MATLAB ``.mat`` (the ``mbmre`` handoff), NumPy ``.npz``
  (lossless round trip via ``read_inversion_npz``), and per-component
  NIfTI.
* Add an ``elphy.inversion`` module with two locally homogeneous
  material-property estimators: curl-based algebraic (direct) Helmholtz
  inversion for the complex shear modulus, and local frequency estimation
  (lognormal quadrature filter bank) for shear stiffness.
* Add an FSL-free BIDS MRE pipeline (``elphy mre-process`` /
  ``process_bids_mre``), the Python port of ``mre_toolbox``'s
  ``proc_mbmre_lr_1.m`` and ``proc_mbmre_2.m``: ``load_bids_mre`` reads runs
  written by ``proc_mbmre_lr_bids.m``; an ``elphy.mask`` module adds
  ``brain_mask`` (dipy ``median_otsu``, optional ``elphy[mask]`` extra, an Otsu
  fallback, or the nnU-Net model of ``elphy.masking``) and in-plane ``erode_inplane``; outputs are BIDS derivative
  NIfTI files with JSON sidecars that keep the source image's affine.
* Add an ``elphy.bids`` module with a draft BIDS layout and metadata for
  MRE: a run-level sidecar (``VibrationFrequency``,
  ``NumberOfPhaseOffsets``, wavefield units and harmonic convention)
  written by ``elphy mbmre2nifti`` or added with ``elphy mre-sidecar``, and
  post-reconstruction phase as ``sourcedata`` with ``PhaseUnwrapped`` /
  ``PhaseUnwrappingMethod``.
* Add ``harmonic_to_offsets``, the inverse of ``temporal_harmonic``, to
  resynthesize phase-offset snapshots from the complex wavefield.
* Add an ``elphy.masking`` module for automatic brain masking of BIDS MRE
  data with a pre-trained nnU-Net model (J. D. Squire): ``elphy mask``
  writes ``derivatives/nnunet`` masks, ``elphy mask-dataset`` and
  ``elphy mask-splits`` prepare nnU-Net training from BIDS with
  subject-grouped folds, and ``elphy mask-package`` builds a slim model
  archive for distribution.  Requires the new ``nnunet`` extra.
* Modernize packaging: PEP 621 ``pyproject.toml``, ``src/`` layout,
  GitHub Actions CI (Python 3.10-3.14), and ``ruff`` for linting and
  formatting.

0.1.0 (2018-09-27)
------------------

* First release on PyPI.
