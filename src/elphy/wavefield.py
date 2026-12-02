"""Core MRE wavefield operations.

This module contains the general, scanner-agnostic operations that turn
motion-encoded *phase* data into a *displacement* wavefield ready for a
material-property inversion.  Everything here operates on plain
:class:`numpy.ndarray` objects with an explicit, documented axis
convention so the functions can be reused regardless of how the data was
acquired or loaded.

Canonical axis convention
--------------------------
The full raw MRE phase array is 6-D::

    phase[x, y, z, encoding, direction, frequency]

* ``x, y, z``      -- spatial voxel indices.
* ``encoding``     -- motion-encoding samples.  For a balanced bipolar
                      acquisition there are ``2 * n_offset`` samples: the
                      motion-encoding-gradient (MEG) is played with both
                      positive and negative polarity at each temporal
                      offset (phase of the vibration cycle).  By the
                      convention used here (and by the Feng et al. 2025
                      public dataset) the samples are interleaved as
                      ``[+off0, -off0, +off1, -off1, ...]`` -- i.e. the
                      *even* Python indices ``0, 2, 4, ...`` are the
                      positive encodings and the *odd* indices
                      ``1, 3, 5, ...`` are the negative encodings.
* ``direction``    -- motion-encoding direction (typically 3: x, y, z).
* ``frequency``    -- vibration frequency.

Not every array carries all six axes (e.g. a single-frequency,
single-direction acquisition).  The functions below take the relevant
axis index as an argument and default to this canonical layout, so
trailing singleton axes can simply be omitted.

Physical model
--------------
A balanced bipolar MEG encodes tissue motion into the image phase as::

    phase_pos = +phi_motion + phi_background
    phase_neg = -phi_motion + phi_background

Subtracting the two polarities cancels the (static) background phase and
*doubles* the motion-encoded phase::

    phase_pos - phase_neg = 2 * phi_motion

so the combined phase has both a clean background and higher SNR.  The
combined phase is then spatially unwrapped and, optionally, scaled to a
physical displacement using the MEG sensitivity (radians per unit
displacement); see :func:`phase_to_displacement`.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "wrap_to_pi",
    "combine_encodings",
    "unwrap_field",
    "correct_offset_wraps",
    "remove_volume_mean",
    "phase_to_displacement",
    "meg_sensitivity_muthupillai",
    "MEG_SHAPES",
    "meg_waveform",
    "meg_encoding_efficiency",
    "temporal_harmonic",
    "harmonic_to_offsets",
    "raw_phase_to_wavefield",
]


def wrap_to_pi(phase):
    """Wrap phase values to the interval ``(-pi, pi]``.

    Parameters
    ----------
    phase : array_like
        Phase in radians.

    Returns
    -------
    numpy.ndarray
        Phase wrapped to ``(-pi, pi]``.
    """
    phase = np.asarray(phase)
    return np.angle(np.exp(1j * phase))


def combine_encodings(phase, encoding_axis=3, halve=False, polarity="even_positive"):
    """Combine positive/negative MEG polarities to cancel background phase.

    For a balanced bipolar acquisition each temporal offset is sampled
    with a positive and a negative motion-encoding-gradient polarity.
    Subtracting the two cancels the static background phase and doubles
    the motion-encoded phase (see module docstring).

    Parameters
    ----------
    phase : array_like
        Phase in radians with a motion-encoding axis holding
        ``2 * n_offset`` interleaved samples.
    encoding_axis : int, optional
        Axis holding the interleaved polarity/offset samples
        (default ``3``, the canonical layout).
    halve : bool, optional
        If ``True`` divide the polarity difference by two to recover the
        single-encoding motion phase ``phi_motion``.  If ``False``
        (default) return the full doubled-SNR difference
        ``2 * phi_motion``, matching the convention of the Feng et al.
        2025 public dataset.
    polarity : {"even_positive", "odd_positive"}, optional
        Which interleaved samples are the positive encodings.
        ``"even_positive"`` (default) treats Python indices
        ``0, 2, 4, ...`` as positive -- equivalent to the MATLAB
        convention where the *odd-numbered* (1-based) samples are
        positive.  ``"odd_positive"`` swaps the roles.

    Returns
    -------
    numpy.ndarray
        Combined, background-corrected motion phase, wrapped to
        ``(-pi, pi]``.  The length of ``encoding_axis`` is halved
        (one value per temporal offset).

    Raises
    ------
    ValueError
        If the encoding axis does not have an even length.
    """
    phase = np.asarray(phase, dtype=float)
    n = phase.shape[encoding_axis]
    if n % 2 != 0:
        raise ValueError(
            "encoding axis length must be even (positive/negative "
            f"polarity pairs); got {n} along axis {encoding_axis}"
        )
    if polarity == "even_positive":
        pos = np.take(phase, np.arange(0, n, 2), axis=encoding_axis)
        neg = np.take(phase, np.arange(1, n, 2), axis=encoding_axis)
    elif polarity == "odd_positive":
        pos = np.take(phase, np.arange(1, n, 2), axis=encoding_axis)
        neg = np.take(phase, np.arange(0, n, 2), axis=encoding_axis)
    else:
        raise ValueError(f"polarity must be 'even_positive' or 'odd_positive', got {polarity!r}")
    diff = wrap_to_pi(pos - neg)
    if halve:
        diff = diff / 2.0
    return diff


def unwrap_field(phase, mask=None, spatial_axes=(0, 1, 2)):
    """Spatially unwrap a (masked) phase field.

    Wraps :func:`skimage.restoration.unwrap_phase`, applying the
    unwrap over the spatial axes for each combination of the remaining
    (non-spatial) axes.  A boolean ``mask`` restricts unwrapping to the
    voxels of interest (e.g. the object), which greatly improves
    robustness in the presence of background noise.

    Parameters
    ----------
    phase : array_like
        Wrapped phase in radians.  May have arbitrary trailing axes
        (encoding/offset, direction, frequency) beyond the spatial ones.
    mask : ndarray of bool, optional
        Spatial mask with shape ``phase.shape[:3]`` (the spatial axes).
        Voxels where ``mask`` is ``False`` are excluded from the
        unwrap and returned as ``0``.  If ``None`` (default) the whole
        volume is unwrapped.
    spatial_axes : tuple of int, optional
        The spatial axes to unwrap over (default ``(0, 1, 2)``).  Must be
        the leading axes.

    Returns
    -------
    numpy.ndarray
        Unwrapped phase, same shape and dtype ``float`` as ``phase``.

    Notes
    -----
    ``skimage`` is imported lazily so that importing :mod:`elphy` does
    not require it unless unwrapping is actually used.
    """
    from skimage.restoration import unwrap_phase as _skimage_unwrap

    phase = np.asarray(phase, dtype=float)
    if spatial_axes != tuple(range(len(spatial_axes))):
        raise ValueError("spatial_axes must be the leading axes, e.g. (0, 1, 2)")
    nsp = len(spatial_axes)
    spatial_shape = phase.shape[:nsp]
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != spatial_shape:
            raise ValueError(
                f"mask shape {mask.shape} does not match spatial shape {spatial_shape}"
            )

    trailing_shape = phase.shape[nsp:]
    out = np.zeros_like(phase)
    # Iterate over every combination of the trailing axes.
    for idx in np.ndindex(*trailing_shape) if trailing_shape else [()]:
        vol = phase[(Ellipsis,) + idx] if idx else phase
        if mask is None:
            out[(Ellipsis,) + idx] = _skimage_unwrap(vol)
        else:
            masked = np.ma.array(vol, mask=~mask)
            uw = _skimage_unwrap(masked)
            filled = np.where(mask, np.ma.getdata(uw), 0.0)
            out[(Ellipsis,) + idx] = filled
    return out


def correct_offset_wraps(unwrapped, mask, offset_axis=3):
    """Put every offset volume of an unwrapped field on a common 2*pi branch.

    Spatial unwrapping (:func:`unwrap_field`, FSL ``prelude``) fixes each
    3-D volume only up to an additive multiple of ``2*pi``, chosen
    independently per volume. Across the offsets of one encoding direction
    such a jump is a spatially uniform step in time: after the temporal
    Fourier transform it becomes a uniform harmonic motion with no strain,
    which inflates the OSS-SNR noise term and is not a solution of the
    Navier equation.

    For each series along ``offset_axis`` (one per encoding direction, and
    any further trailing axes) the mean phase within ``mask`` is computed
    per volume, and ``2*pi*k`` with ``k = round((mean - median(mean)) /
    2*pi)`` is subtracted inside the mask. Only whole cycles are removed,
    so real bulk motion (the remaining per-volume mean) is kept; this
    assumes that motion stays below ``pi`` rad.

    Parameters
    ----------
    unwrapped : array_like
        Unwrapped phase ``[x, y, z, offset, ...]`` in radians.
    mask : array_like of bool
        Spatial mask ``[x, y, z]`` used for unwrapping.
    offset_axis : int, optional
        Axis of the phase offsets (default 3).

    Returns
    -------
    corrected : numpy.ndarray
        ``unwrapped`` with whole cycles removed per volume (zero outside
        ``mask``).
    cycles : numpy.ndarray of int
        The removed ``k`` per volume, shape ``unwrapped.shape[3:]`` with
        the offset axis first.
    """
    u = np.moveaxis(np.asarray(unwrapped, dtype=float), offset_axis, 3)
    m = np.asarray(mask, dtype=bool)
    if m.shape != u.shape[:3]:
        raise ValueError(f"mask shape {m.shape} does not match spatial shape {u.shape[:3]}")
    if not m.any():
        return np.moveaxis(u.copy(), 3, offset_axis), np.zeros(u.shape[3:], dtype=int)
    means = u[m].mean(axis=0)  # [offset, ...]
    k = np.rint((means - np.median(means, axis=0, keepdims=True)) / (2 * np.pi)).astype(int)
    out = np.where(m[(...,) + (None,) * (u.ndim - 3)], u - 2 * np.pi * k, 0.0)
    return np.moveaxis(out, 3, offset_axis), k


def remove_volume_mean(unwrapped, mask, offset_axis=3):
    """Subtract each volume's spatial mean within ``mask``.

    The per-volume mean removal of ``oss_snr_filter.m`` (``tmp3(1)=0`` on
    each offset volume). It removes uniform phase offsets of any size,
    including real bulk (rigid-body) motion.

    Returns the field with the mean removed inside ``mask`` and zero
    outside, in the input's axis order.
    """
    u = np.moveaxis(np.asarray(unwrapped, dtype=float), offset_axis, 3)
    m = np.asarray(mask, dtype=bool)
    if m.shape != u.shape[:3]:
        raise ValueError(f"mask shape {m.shape} does not match spatial shape {u.shape[:3]}")
    if not m.any():
        return np.moveaxis(u.copy(), 3, offset_axis)
    means = u[m].mean(axis=0)
    out = np.where(m[(...,) + (None,) * (u.ndim - 3)], u - means, 0.0)
    return np.moveaxis(out, 3, offset_axis)


def phase_to_displacement(phase, meg_sensitivity):
    """Convert motion-encoded phase to physical displacement.

    The motion-encoded phase relates to the physical displacement
    amplitude ``xi`` through the MEG sensitivity ``k`` (radians per unit
    displacement)::

        phase = k * xi   ==>   xi = phase / k

    This replaces any hard-coded phase-to-displacement scale factor with
    an explicit, physically meaningful calibration.  The sensitivity can
    be computed from the sequence parameters (see
    :func:`meg_sensitivity_muthupillai`) or, for the Feng et al. 2025
    dataset, taken from the per-frequency values reported in the data
    descriptor.

    Parameters
    ----------
    phase : array_like
        Motion-encoded phase in radians.
    meg_sensitivity : float or array_like
        MEG sensitivity in radians per unit displacement.  A scalar
        applies to the whole array; an array must broadcast against
        ``phase`` (e.g. one value per frequency along the last axis).

    Returns
    -------
    numpy.ndarray
        Displacement in the length unit implied by ``meg_sensitivity``
        (e.g. micrometres if ``k`` is in rad/micron).
    """
    phase = np.asarray(phase, dtype=float)
    k = np.asarray(meg_sensitivity, dtype=float)
    return phase / k


def meg_sensitivity_muthupillai(
    n_cycles, meg_period_s, gradient_T_per_m, gyromagnetic_ratio=267.513e6
):
    """MEG phase sensitivity from sequence parameters (Muthupillai 1995).

    Encoding sensitivity ``k`` (radians of phase per metre of
    displacement amplitude) for a sinusoidal motion-encoding gradient,
    following Muthupillai et al., *Science* 269:1854 (1995)::

        k = (2 * gamma * N * T * G) / pi

    where ``gamma`` is the gyromagnetic ratio (rad/s/T), ``N`` the number
    of gradient cycles, ``T`` the period of one gradient cycle (s), and
    ``G`` the gradient amplitude (T/m).  Port of the MATLAB
    ``mre_disp.m`` reference implementation.

    Parameters
    ----------
    n_cycles : float
        Number of motion-encoding-gradient cycles (``N``).
    meg_period_s : float
        Period of one MEG cycle in seconds (``T``); the reciprocal of
        the mechanical vibration frequency for a matched encoding.
    gradient_T_per_m : float
        MEG amplitude in tesla per metre (``G``).
    gyromagnetic_ratio : float, optional
        Proton gyromagnetic ratio in rad/s/T
        (default ``2.675e8`` = ``42.58 MHz/T * 2*pi``).

    Returns
    -------
    float
        Sensitivity ``k`` in radians per metre of displacement.  Divide
        a phase (radians) by this to obtain displacement in metres.
    """
    return (2.0 * gyromagnetic_ratio * n_cycles * meg_period_s * gradient_T_per_m) / np.pi


#: Lobe layouts supported by :func:`meg_waveform`, as
#: ``(fraction of the MEG period, relative polarity)`` per lobe.
MEG_SHAPES = {
    # -G for a quarter period, +G (area of both outer lobes) for a half
    # period, -G for a quarter period: zeroth and first moments are zero.
    "flow_compensated": ((0.25, -1.0), (0.5, 1.0), (0.25, -1.0)),
    # +G then -G, each a half period: zeroth moment zero only.
    "bipolar": ((0.5, 1.0), (0.5, -1.0)),
}


def _raster_ceil(duration_s, raster_s):
    # Round a duration up to whole raster steps, ignoring floating-point
    # noise (0.005 / 1e-5 is 499.99999999999994, not 500).
    return int(np.ceil(duration_s / raster_s - 1e-6))


def meg_waveform(
    meg_frequency_hz,
    amplitude_T_per_m,
    ramp_s,
    raster_s=10e-6,
    shape="flow_compensated",
    n_periods=1,
):
    """Sampled trapezoidal motion-encoding gradient (MEG) waveform.

    Each lobe fills its share of the MEG period (rounded up to the
    gradient raster) with a linear ramp up, a flat top and a linear ramp
    down.  The waveform covers a whole number of MEG periods.

    For ``"flow_compensated"`` the middle lobe is scaled so that its area
    equals the two outer lobes together, which makes the zeroth and first
    moments of the symmetric waveform zero.  Its amplitude is therefore a
    little below ``amplitude_T_per_m`` when the ramps are long.

    Parameters
    ----------
    meg_frequency_hz : float
        MEG frequency in Hz (one over the MEG period).  Equal to the
        vibration frequency for a matched encoding; higher for fractional
        encoding.
    amplitude_T_per_m : float
        Peak gradient amplitude in tesla per metre (``0.078`` for 78 mT/m).
    ramp_s : float
        Ramp time of each lobe in seconds (``1.5e-3`` for 1500 us).
    raster_s : float, optional
        Gradient raster time in seconds (default 10 microseconds).
    shape : {"flow_compensated", "bipolar"}, optional
        Lobe layout; see :data:`MEG_SHAPES`.
    n_periods : int, optional
        Number of MEG periods played back to back (default 1).

    Returns
    -------
    t : numpy.ndarray
        Sample times in seconds, ``raster_s`` apart, starting at 0.
    gradient : numpy.ndarray
        Gradient at each sample in tesla per metre.

    Raises
    ------
    ValueError
        If ``shape`` is unknown or a lobe is too short for its two ramps.
    """
    if shape not in MEG_SHAPES:
        raise ValueError(f"shape must be one of {sorted(MEG_SHAPES)}; got {shape!r}")
    period = 1.0 / meg_frequency_hz
    n_ramp = int(np.floor(ramp_s / raster_s + 0.5))
    ramp = np.linspace(0.0, 1.0, n_ramp)

    lobes = []
    for fraction, polarity in MEG_SHAPES[shape]:
        n_flat = _raster_ceil(fraction * period - 2 * ramp_s, raster_s)
        if n_flat < 0:
            raise ValueError(
                f"{ramp_s * 1e3:g} ms ramps do not fit a {fraction * period * 1e3:g} ms lobe"
            )
        unit = np.concatenate([ramp, np.ones(n_flat), ramp[::-1]])
        # Area of the unit trapezoid, in raster steps x amplitude.
        lobes.append([polarity, n_ramp + n_flat, unit])

    if shape == "flow_compensated":
        lobes[1][0] *= (lobes[0][1] + lobes[2][1]) / lobes[1][1]

    one_period = np.concatenate([p * amplitude_T_per_m * unit for p, _, unit in lobes])
    gradient = np.tile(one_period, int(n_periods))
    t = np.arange(gradient.size) * raster_s
    return t, gradient


def meg_encoding_efficiency(
    gradient_T_per_m,
    raster_s,
    vibration_frequency_hz,
    repeats=1,
    gyromagnetic_ratio=267.513e6,
):
    """Motion-encoding efficiency of a sampled MEG waveform.

    Phase accrued per metre of sinusoidal displacement amplitude
    (Equation 4 of https://pmc.ncbi.nlm.nih.gov/articles/PMC6585970/)::

        k = repeats * gamma * | integral G(t) exp(i 2 pi f t) dt |

    integrated with the trapezoidal rule over the samples.  The magnitude
    does not depend on the vibration's starting phase, so the waveform's
    time origin does not matter.

    This is the general form of ``mre_toolbox/calculate_efficiency.m`` and
    works for any sampled waveform, e.g. one from :func:`meg_waveform`.
    Choices specific to an acquisition and reconstruction (waveform
    shape, raster, spin echo, whether the phase is a polarity difference)
    belong with that acquisition's configuration.

    Parameters
    ----------
    gradient_T_per_m : array_like
        Gradient samples in tesla per metre, ``raster_s`` apart.
    raster_s : float
        Sample spacing in seconds.
    vibration_frequency_hz : float
        Mechanical vibration frequency in Hz.
    repeats : float, optional
        Number of MEG blocks whose phase adds (default 1).  Use 2 for a
        spin echo with the same MEG on each side of the refocusing pulse,
        timed to the vibration.  If the phase being scaled is the
        difference of positive and negative encodings, double it again.
    gyromagnetic_ratio : float, optional
        Proton gyromagnetic ratio in rad/s/T (default ``2.675e8``).

    Returns
    -------
    float
        Efficiency ``k`` in radians per metre of displacement.  Divide a
        phase by it (:func:`phase_to_displacement`) for displacement in
        metres; ``1e6 / k`` is the scale in micrometres per radian.
    """
    y = np.asarray(gradient_T_per_m, dtype=float) * np.exp(
        2j * np.pi * vibration_frequency_hz * np.arange(np.size(gradient_T_per_m)) * raster_s
    )
    integral = raster_s * (y.sum() - 0.5 * (y[0] + y[-1]))
    return float(repeats * gyromagnetic_ratio * np.abs(integral))


def temporal_harmonic(field, offset_axis=3, harmonic=1, flip=False):
    """Extract the complex harmonic amplitude from a temporal-offset series.

    A steady-state MRE acquisition samples the tissue motion at several
    equally spaced phase offsets (snapshots) across one vibration cycle.
    Taking the discrete Fourier transform along that offset axis
    decomposes the per-voxel time series into its temporal harmonics;
    the first harmonic is the complex amplitude of motion at the drive
    frequency, whose magnitude is the displacement amplitude and whose
    argument is the temporal phase of the travelling wave.

    For a real motion ``xi(t) = A * cos(2*pi*f*t + varphi)`` sampled at
    ``n_offset`` offsets, the FFT bin at the fundamental has magnitude
    ``A * n_offset / 2``.  Dividing by ``n_offset / 2`` therefore returns
    the physical complex amplitude ``A * exp(i*varphi)`` directly.  This
    ports the temporal-FFT step of the MATLAB ``proc_mbmre_2`` pipeline::

        fft_img = fft(disp_img, [], 5) / (nj / 2);
        wave_img = fft_img(:, :, :, :, 2);   % first harmonic

    Parameters
    ----------
    field : array_like
        Real motion field (unwrapped phase or displacement) with a
        temporal-offset axis.  In the canonical layout the offset axis
        is axis ``3`` after :func:`combine_encodings` has collapsed the
        polarity pairs to one value per offset.
    offset_axis : int, optional
        Axis holding the temporal offsets to transform over
        (default ``3``).
    harmonic : int, optional
        Which temporal harmonic to return (default ``1``, the
        fundamental at the drive frequency).  ``0`` returns the temporal
        mean (DC); note the ``n_offset / 2`` normalisation is not the
        conventional DC scaling.
    flip : bool, optional
        If ``True`` reverse the offset axis before the transform.  This
        conjugates the result (reverses the sign of the temporal phase /
        propagation direction) and matches the ``flip(pimg, 5)`` step in
        the MATLAB reference, whose orientation is acquisition-specific.
        Default ``False``.

    Returns
    -------
    numpy.ndarray
        Complex harmonic amplitude with the offset axis removed.  Its
        shape is ``field.shape`` without ``offset_axis``; magnitude is
        the displacement amplitude and phase is the temporal phase.

    Raises
    ------
    ValueError
        If ``harmonic`` is out of range for the number of offsets.
    """
    field = np.asarray(field, dtype=float)
    n_offset = field.shape[offset_axis]
    if not 0 <= harmonic < n_offset:
        raise ValueError(
            f"harmonic {harmonic} out of range for {n_offset} offsets along axis {offset_axis}"
        )
    if flip:
        field = np.flip(field, axis=offset_axis)
    spectrum = np.fft.fft(field, axis=offset_axis) / (n_offset / 2.0)
    return np.take(spectrum, harmonic, axis=offset_axis)


def harmonic_to_offsets(amplitude, n_offsets, offset_axis=3, flip=False, dc=None):
    """Resynthesize temporal-offset snapshots from a first-harmonic amplitude.

    The inverse of :func:`temporal_harmonic` (``harmonic=1``): for a complex
    amplitude ``U = A * exp(i*varphi)`` it returns the real snapshots

        xi_k = Re(U * exp(2*pi*i*k / n_offsets)) = A * cos(2*pi*k/n_offsets + varphi),

    for ``k = 0 .. n_offsets - 1``, i.e. the motion at times
    ``t_k = k / (n_offsets * f)`` across one vibration cycle at drive
    frequency ``f``.  ``temporal_harmonic(harmonic_to_offsets(U, n), ...)``
    returns ``U`` exactly.

    Only the drive-frequency content is recovered: the temporal mean (pass
    it as ``dc``) and any higher harmonics or noise that
    :func:`temporal_harmonic` discarded cannot be restored, so the result
    is a band-limited version of the acquired offsets.

    Parameters
    ----------
    amplitude : array_like
        Complex first-harmonic amplitude, e.g. ``field[x, y, z, direction]``
        (unwrapped phase in radians or displacement, as produced).
    n_offsets : int
        Number of phase offsets acquired per vibration cycle (at least 3;
        with 2 offsets the first harmonic is the Nyquist bin and its phase
        is not recoverable).
    offset_axis : int, optional
        Position of the new offset axis in the output (default ``3``, the
        canonical ``[x, y, z, offset, direction, ...]`` layout).
    flip : bool, optional
        Use the same value that was passed to :func:`temporal_harmonic`, so
        the offsets come back in acquisition order.  Default ``False``.
    dc : array_like, optional
        Temporal mean to add back, broadcastable against ``amplitude``.

    Returns
    -------
    numpy.ndarray
        Real array with an offset axis of length ``n_offsets`` inserted at
        ``offset_axis``.
    """
    if n_offsets < 3:
        raise ValueError("n_offsets must be at least 3 to recover the first harmonic")
    amplitude = np.asarray(amplitude, dtype=complex)
    phasor = np.exp(2j * np.pi * np.arange(n_offsets) / n_offsets)
    snaps = np.real(amplitude[..., np.newaxis] * phasor)
    if dc is not None:
        snaps = snaps + np.asarray(dc, dtype=float)[..., np.newaxis]
    snaps = np.moveaxis(snaps, -1, offset_axis)
    return np.flip(snaps, axis=offset_axis) if flip else snaps


def raw_phase_to_wavefield(
    phase,
    mask=None,
    encoding_axis=3,
    halve=False,
    polarity="even_positive",
    meg_sensitivity=None,
    unwrap=True,
    harmonic=None,
    harmonic_flip=False,
):
    """Full raw-phase to displacement-wavefield pipeline.

    Convenience wrapper chaining the standard steps:

    1. :func:`combine_encodings` -- cancel background, combine polarities.
    2. :func:`unwrap_field` -- spatial phase unwrap (optional).
    3. :func:`phase_to_displacement` -- scale to physical displacement
       (only if ``meg_sensitivity`` is given).

    Parameters
    ----------
    phase : array_like
        Raw motion-encoded phase, canonical layout
        ``[x, y, z, encoding, direction, frequency]`` (radians).
    mask : ndarray of bool, optional
        Spatial object mask, shape ``phase.shape[:3]``.  Strongly
        recommended for in vivo data.
    encoding_axis, halve, polarity
        Passed to :func:`combine_encodings`.
    meg_sensitivity : float or array_like, optional
        If given, the unwrapped phase is converted to physical
        displacement via :func:`phase_to_displacement`.  If ``None``
        (default) the result is returned as unwrapped phase in radians
        (matching the Feng et al. 2025 ``U`` convention).
    unwrap : bool, optional
        Whether to spatially unwrap the combined phase (default
        ``True``).
    harmonic : int or None, optional
        If given, extract this temporal harmonic across the offset axis
        via :func:`temporal_harmonic` as a final step, returning the
        complex motion amplitude at the drive frequency (``harmonic=1``).
        If ``None`` (default) the real per-offset wavefield is returned.
    harmonic_flip : bool, optional
        Passed to :func:`temporal_harmonic` as ``flip`` when
        ``harmonic`` is given; reverses the offset axis (conjugates the
        result).  Default ``False``.

    Returns
    -------
    numpy.ndarray
        The displacement wavefield.  With ``harmonic=None`` (default):
        real unwrapped phase in radians, or physical displacement if
        ``meg_sensitivity`` was supplied, with the encoding axis halved
        (one value per temporal offset).  With ``harmonic`` set: the
        complex harmonic amplitude with the offset axis removed.
    """
    combined = combine_encodings(
        phase, encoding_axis=encoding_axis, halve=halve, polarity=polarity
    )
    field = unwrap_field(combined, mask=mask) if unwrap else combined
    if meg_sensitivity is not None:
        field = phase_to_displacement(field, meg_sensitivity)
    if harmonic is not None:
        field = temporal_harmonic(
            field, offset_axis=encoding_axis, harmonic=harmonic, flip=harmonic_flip
        )
    return field
