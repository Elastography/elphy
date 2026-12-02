#!/usr/bin/env python
"""Tests for :mod:`elphy.wavefield`.

These tests use synthetic phase data with a known ground truth so they
run without any external data dependency.  The synthetic model mirrors a
balanced bipolar MRE acquisition::

    phase_pos = +phi_motion + phi_background
    phase_neg = -phi_motion + phi_background

so that combining the two polarities must recover ``2 * phi_motion`` and
cancel the background exactly.
"""

import numpy as np
import pytest

from elphy import wavefield as wf


def _synthetic_acquisition(nx=16, ny=16, nz=4, n_offset=4, n_dir=3, n_freq=2, motion_amp=0.4):
    """Build a synthetic raw-phase array with known motion/background.

    Returns
    -------
    phase : ndarray
        Raw phase, layout ``[x, y, z, 2*n_offset, n_dir, n_freq]`` with
        interleaved even=positive / odd=negative polarities.
    motion : ndarray
        Ground-truth single-encoding motion phase,
        ``[x, y, z, n_offset, n_dir, n_freq]``.
    background : ndarray
        Ground-truth background phase (per voxel, broadcast over the
        encoding axis).
    """
    # Smooth spatial background (large, slowly varying).
    xx, yy, zz = np.meshgrid(
        np.linspace(0, 1, nx),
        np.linspace(0, 1, ny),
        np.linspace(0, 1, nz),
        indexing="ij",
    )
    background = 0.9 * (xx + 0.5 * yy - 0.3 * zz)  # radians, smooth
    # Motion phase: small travelling wave, distinct per offset/dir/freq.
    motion = np.zeros((nx, ny, nz, n_offset, n_dir, n_freq))
    for o in range(n_offset):
        for d in range(n_dir):
            for f in range(n_freq):
                k = 2 * np.pi * (1 + f)
                phase0 = 2 * np.pi * o / n_offset
                motion[..., o, d, f] = motion_amp * np.sin(k * xx + 0.5 * d + phase0)
    # Assemble interleaved polarities: even=pos, odd=neg.
    phase = np.zeros((nx, ny, nz, 2 * n_offset, n_dir, n_freq))
    bg = background[..., None, None]  # broadcast over dir, freq
    for o in range(n_offset):
        phase[..., 2 * o, :, :] = motion[..., o, :, :] + bg
        phase[..., 2 * o + 1, :, :] = -motion[..., o, :, :] + bg
    return phase, motion, background


def test_wrap_to_pi_range():
    x = np.array([-3 * np.pi, -np.pi, 0.0, np.pi, 3 * np.pi, 10.0])
    w = wf.wrap_to_pi(x)
    assert np.all(w > -np.pi - 1e-9)
    assert np.all(w <= np.pi + 1e-9)
    # wrapping is idempotent
    np.testing.assert_allclose(wf.wrap_to_pi(w), w, atol=1e-12)


def test_combine_cancels_background_and_doubles_motion():
    phase, motion, background = _synthetic_acquisition(motion_amp=0.3)
    combined = wf.combine_encodings(phase, encoding_axis=3, halve=False)
    # Expected: 2 * motion (wrapped). Motion here is small enough not to wrap.
    expected = wf.wrap_to_pi(2 * motion)
    assert combined.shape == motion.shape
    np.testing.assert_allclose(combined, expected, atol=1e-10)


def test_combine_halve_recovers_single_encoding_motion():
    phase, motion, _ = _synthetic_acquisition(motion_amp=0.2)
    combined = wf.combine_encodings(phase, encoding_axis=3, halve=True)
    np.testing.assert_allclose(combined, motion, atol=1e-10)


def test_combine_polarity_convention():
    phase, motion, _ = _synthetic_acquisition(motion_amp=0.2)
    even_pos = wf.combine_encodings(phase, halve=False, polarity="even_positive")
    odd_pos = wf.combine_encodings(phase, halve=False, polarity="odd_positive")
    # Swapping which polarity is "positive" flips the sign.
    np.testing.assert_allclose(even_pos, -odd_pos, atol=1e-10)


def test_combine_odd_axis_raises():
    bad = np.zeros((4, 4, 2, 3))  # encoding axis length 3 (odd)
    with pytest.raises(ValueError):
        wf.combine_encodings(bad, encoding_axis=3)


def test_phase_to_displacement_scalar_and_array():
    phase = np.linspace(-2, 2, 24).reshape(2, 3, 4)
    # scalar sensitivity
    disp = wf.phase_to_displacement(phase, 2.0)
    np.testing.assert_allclose(disp, phase / 2.0)
    # array sensitivity broadcasting over last axis
    k = np.array([1.0, 2.0, 4.0, 8.0])
    disp2 = wf.phase_to_displacement(phase, k)
    np.testing.assert_allclose(disp2, phase / k)


def test_meg_sensitivity_muthupillai_formula():
    # k = 2 * gamma * N * T * G / pi
    gamma, N, T, G = 2.675e8, 4.0, 0.02, 0.04
    k = wf.meg_sensitivity_muthupillai(N, T, G, gyromagnetic_ratio=gamma)
    expected = 2 * gamma * N * T * G / np.pi
    assert k == pytest.approx(expected)
    # displacement round-trip: phase = k * xi  ->  xi = phase / k
    xi = 1e-6  # 1 micron
    phase = k * xi
    np.testing.assert_allclose(wf.phase_to_displacement(phase, k), xi, rtol=1e-12)


# Values from mre_toolbox/calculate_efficiency.m (50 Hz, 78 mT/m,
# 10 us raster, flow-compensated, x2 for the spin echo, gamma = 42.58 MHz/T).
@pytest.mark.parametrize(
    "ramp_s, um_per_rad",
    [(1.0e-3, 2.2108973842140354), (1.5e-3, 2.466866412098665)],
)
def test_meg_encoding_efficiency_matches_matlab(ramp_s, um_per_rad):
    _, g = wf.meg_waveform(50.0, 78e-3, ramp_s)
    k = wf.meg_encoding_efficiency(
        g, 10e-6, 50.0, repeats=2, gyromagnetic_ratio=42.58e6 * 2 * np.pi
    )
    assert 1e6 / k == pytest.approx(um_per_rad, rel=1e-12)


def test_meg_waveform_flow_compensated_moments():
    t, g = wf.meg_waveform(50.0, 78e-3, 1.5e-3)
    assert t[1] - t[0] == pytest.approx(10e-6)
    assert t[-1] == pytest.approx(0.02 - 10e-6)  # one 20 ms period
    assert g.min() == pytest.approx(-78e-3)
    assert 0 < g.max() < 78e-3  # middle lobe scaled down to balance area
    assert abs(g.sum()) < 1e-12  # zeroth moment
    assert abs((g * t).sum()) / (np.abs(g) * t).sum() < 1e-12  # first moment


def test_meg_waveform_bipolar_and_periods():
    t1, g1 = wf.meg_waveform(100.0, 0.03, 0.5e-3, shape="bipolar")
    assert abs(g1.sum()) < 1e-12
    t3, g3 = wf.meg_waveform(100.0, 0.03, 0.5e-3, shape="bipolar", n_periods=3)
    np.testing.assert_array_equal(g3, np.tile(g1, 3))
    assert t3.size == 3 * t1.size


def test_meg_waveform_rejects_bad_input():
    with pytest.raises(ValueError, match="shape"):
        wf.meg_waveform(50.0, 0.078, 1e-3, shape="sine")
    with pytest.raises(ValueError, match="do not fit"):
        wf.meg_waveform(200.0, 0.078, 1e-3)  # 1.25 ms lobes, 2 ms of ramps


def test_meg_encoding_efficiency_square_wave_matches_muthupillai():
    # A bipolar MEG with near-instant ramps is a square wave, for which
    # Muthupillai's k = 2 gamma N T G / pi holds.
    f, G, N, dt = 100.0, 0.03, 4, 1e-7
    _, g = wf.meg_waveform(f, G, dt, raster_s=dt, shape="bipolar", n_periods=N)
    k = wf.meg_encoding_efficiency(g, dt, f)
    assert k == pytest.approx(wf.meg_sensitivity_muthupillai(N, 1 / f, G), rel=1e-3)


def test_meg_encoding_efficiency_ignores_time_origin():
    _, g = wf.meg_waveform(50.0, 78e-3, 1.5e-3)
    k = wf.meg_encoding_efficiency(g, 10e-6, 50.0)
    shifted = np.concatenate([np.zeros(137), g])
    assert wf.meg_encoding_efficiency(shifted, 10e-6, 50.0) == pytest.approx(k, rel=1e-12)


def test_unwrap_recovers_ramp():
    # A phase ramp exceeding +-pi, wrapped, should unwrap back (up to a
    # global constant).
    nx = 32
    ramp = np.linspace(0, 6 * np.pi, nx)[:, None, None] * np.ones((nx, 4, 2))
    wrapped = wf.wrap_to_pi(ramp)
    unwrapped = wf.unwrap_field(wrapped[..., None, None])[..., 0, 0]
    # Remove global offset then compare.
    u = unwrapped - unwrapped[0]
    r = ramp - ramp[0]
    np.testing.assert_allclose(u, r, atol=1e-6)


def test_unwrap_mask_zeroes_outside():
    phase = wf.wrap_to_pi(np.linspace(0, 4 * np.pi, 8 * 8 * 2).reshape(8, 8, 2))
    mask = np.zeros((8, 8, 2), dtype=bool)
    mask[2:6, 2:6, :] = True
    out = wf.unwrap_field(phase[..., None], mask=mask)[..., 0]
    assert np.all(out[~mask] == 0.0)


def _wave_offsets(n_off=4, k=(0, 1, 0, -2), bulk=0.0):
    # [x, y, z, offset, direction]: a travelling wave plus per-volume 2*pi steps.
    x = np.arange(12)[:, None, None]
    t = 2 * np.pi * np.arange(n_off) / n_off
    vols = [
        0.8 * np.cos(2 * np.pi * x / 6 - ti) + bulk * np.cos(ti) + 2 * np.pi * ki
        for ti, ki in zip(t, k, strict=True)
    ]
    field = np.stack([np.broadcast_to(v, (12, 5, 4)) for v in vols], axis=3)
    return np.repeat(field[..., None], 3, axis=4)


def test_correct_offset_wraps_removes_whole_cycles_only():
    mask = np.ones((12, 5, 4), bool)
    mask[0] = False
    jumped = _wave_offsets(k=(0, 1, 0, -2), bulk=0.5)
    clean = _wave_offsets(k=(0, 0, 0, 0), bulk=0.5)
    out, cycles = wf.correct_offset_wraps(jumped, mask)
    assert cycles.shape == (4, 3)
    np.testing.assert_array_equal(cycles[:, 0], [0, 1, 0, -2])
    # The bulk motion (0.5 rad, below pi) is kept; only the steps go.
    np.testing.assert_allclose(out[mask], clean[mask], atol=1e-12)
    assert np.all(out[~mask] == 0)
    # Already consistent data are left alone.
    again, k2 = wf.correct_offset_wraps(out, mask)
    assert not k2.any()
    np.testing.assert_allclose(again, out)


def test_remove_volume_mean_zeroes_each_volume_mean():
    mask = np.ones((12, 5, 4), bool)
    mask[:2] = False
    field = _wave_offsets(k=(0, 1, 0, -2), bulk=0.5)
    out = wf.remove_volume_mean(field, mask)
    np.testing.assert_allclose(out[mask].mean(axis=0), 0, atol=1e-12)
    assert np.all(out[~mask] == 0)
    with pytest.raises(ValueError, match="mask shape"):
        wf.remove_volume_mean(field, mask[:-1])


def test_raw_phase_to_wavefield_pipeline():
    phase, motion, _ = _synthetic_acquisition(motion_amp=0.15)
    # No unwrap needed (small motion); no sensitivity -> stays in radians.
    field = wf.raw_phase_to_wavefield(phase, unwrap=False, halve=False)
    np.testing.assert_allclose(field, wf.wrap_to_pi(2 * motion), atol=1e-10)
    # With a scalar sensitivity, output scales by 1/k.
    field_disp = wf.raw_phase_to_wavefield(phase, unwrap=False, halve=False, meg_sensitivity=2.0)
    np.testing.assert_allclose(field_disp, field / 2.0, atol=1e-10)


def _synthetic_temporal_series(n_offset=8, amp=1.7, temporal_phase=0.6, nx=4, ny=4, nz=2):
    """Real motion field sampled across one vibration cycle.

    ``xi(t_k) = amp * cos(2*pi*k/n_offset + temporal_phase)`` for
    ``k = 0..n_offset-1`` along axis 3, so the first temporal harmonic
    must recover ``amp * exp(1j*temporal_phase)`` exactly.
    """
    k = np.arange(n_offset)
    series = amp * np.cos(2 * np.pi * k / n_offset + temporal_phase)
    # Broadcast the same series into every voxel (axes x,y,z) and one
    # direction/frequency, offset along axis 3.
    field = np.zeros((nx, ny, nz, n_offset, 1, 1))
    field[..., 0, 0] = series[None, None, None, :]
    return field, amp, temporal_phase


def test_temporal_harmonic_recovers_amplitude_and_phase():
    field, amp, tphase = _synthetic_temporal_series()
    wave = wf.temporal_harmonic(field, offset_axis=3, harmonic=1)
    # Offset axis removed.
    assert wave.shape == (4, 4, 2, 1, 1)
    expected = amp * np.exp(1j * tphase)
    np.testing.assert_allclose(wave[..., 0, 0], expected, atol=1e-10)


def test_temporal_harmonic_flip_conjugates():
    field, amp, tphase = _synthetic_temporal_series()
    n_offset = field.shape[3]
    wave = wf.temporal_harmonic(field, offset_axis=3, harmonic=1, flip=False)
    wave_flip = wf.temporal_harmonic(field, offset_axis=3, harmonic=1, flip=True)
    # Reversing a length-N real sequence maps X[1] -> exp(2j*pi/N)*conj(X[1]):
    # the magnitude (displacement amplitude) is preserved and the temporal
    # phase / propagation direction is reversed.
    np.testing.assert_allclose(np.abs(wave), np.abs(wave_flip), atol=1e-10)
    np.testing.assert_allclose(
        wave_flip, np.exp(2j * np.pi / n_offset) * np.conj(wave), atol=1e-10
    )


def test_temporal_harmonic_out_of_range_raises():
    field, _, _ = _synthetic_temporal_series(n_offset=4)
    with pytest.raises(ValueError):
        wf.temporal_harmonic(field, offset_axis=3, harmonic=4)


def test_pipeline_harmonic_extraction():
    # Build a raw acquisition whose combined motion varies sinusoidally
    # across temporal offsets, then run the full pipeline with harmonic=1.
    n_offset = 4
    amp, tphase = 0.2, 0.4
    k = np.arange(n_offset)
    motion = amp * np.cos(2 * np.pi * k / n_offset + tphase)
    nx = ny = 4
    nz = 2
    # Interleave +/- polarities: 2*n_offset encodings on axis 3.
    phase = np.zeros((nx, ny, nz, 2 * n_offset, 1, 1))
    background = 0.05
    for j in range(n_offset):
        phase[..., 2 * j, 0, 0] = motion[j] + background
        phase[..., 2 * j + 1, 0, 0] = -motion[j] + background
    wave = wf.raw_phase_to_wavefield(phase, unwrap=False, halve=True, harmonic=1)
    assert wave.shape == (nx, ny, nz, 1, 1)
    np.testing.assert_allclose(wave[..., 0, 0], amp * np.exp(1j * tphase), atol=1e-10)
