#!/usr/bin/env python3
# Co-authored on 2026-11-12 by Zhengxu An and the GPT-6.1-based Codex CLI agent. Email: anzhengxu@xao.ac.cn
"""rfizap - automatic RFI excision and pulse verification for folded PSRCHIVE archives.

Only weights are changed: data, polarisations, bins, subints and channels of
the input are kept.  For each input <name>.<ext> the output directory gets
  passed/<name>.ar    cleaned archive that passed verification
                    (identical weights to: psrsh <name>.zap.psh -e ar <input>)
  failed/<name>.ar  low-score rejected archive (--keep-failed only)
  recheck/<name>.ar  high-score rejected archive (saved by default)
  passed/<name>.zap.psh  psrsh script replaying the mask (zap chan / zap subint / zap such)
  <category>/<name>.zap.json  report: parameters, flags per test, S/N, verification
  <category>/<name>.zap.eps   diagnostic figure
Data requiring review writes .ar, .zap.json and .zap.eps into
recheck/ (score >= 5 or baseline RMS/peak 10%..20%, unless a hard fail). Lower-scoring failures write only JSON/EPS
into failed/ unless --keep-failed requests the archive. No rejected mask script
is written; --dry-run never writes an archive.
Tiers, iterated to convergence (details in README.md):
  validity  input zero weights, dead or single-polarisation profiles, band limits
  channel   radiometer ratio sigma/mu, bandpass power, IQRM, spike/periodicity,
            pulse-template consistency of the time-integrated channel profile
  subint    broadband coherence, common-mode statistics, template consistency
            of the band-integrated subint profile
  cell      2-D double running-median residuals + SumThreshold in time and frequency
            plus a conservative pre-dedispersion broadband zero-DM veto
  promote   whole channel / subint when most of its cells are bad (bandwagon)
  S/N band  drop channel groups that only add noise (not RFI; --no-snr-select)
Strictness -k scales engineering detection thresholds. Unified pulse verification
requires bidirectional support in disjoint bands and across time for multiple rows,
with reference-guided or adaptive phase support and channel/subint phase checks.
Default quality weights: pulse prominence 30%, baseline flatness 30%, residual RFI cleanliness 30%, S/N 10%.
Default baseline RMS >= 10% of pulse height requires review; > 20% fails; exactly 20% requires review.
Quality weights and baseline percentage limits are configurable in parameters.ini.
Scores are not calibrated false-alarm probabilities.
"""
import argparse
import csv
import copy
import glob
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

# PSRFITS output needs $PSRCHIVE/share/psrheader.fits; conda sets PSRCHIVE only on
# `conda activate`, so fall back to the running interpreter's prefix.
for _var, _probe in (('PSRCHIVE', 'share/psrheader.fits'), ('TEMPO2', 'share/tempo2')):
    if _var not in os.environ and (Path(sys.prefix) / _probe).exists():
        os.environ[_var] = str(Path(sys.prefix) / _probe) if _var == 'TEMPO2' else sys.prefix

# Fixed engineering defaults; no independently calibrated false-alarm rates.
# No training data or calibration file is loaded at runtime.
# Defaults are engineering choices, not a fit to the distributed manual masks.
CALIB = dict(zap_k0=1.0, pass_z=8.0)
PASS_LIMITS = dict(min_direction_z=4.0, max_phase_gap_fraction=1 / 16,
                   phase_width_fraction=0.25, frequency_groups=8,
                   min_channel_pulse_z=8.0, time_groups=8,
                   min_subint_pulse_z=8.0)
RECHECK_SCORE = 5.0
GOOD, INPUT, DEAD, BAND, CHAN, SUB, CELL, LOWSN = range(8)   # mask codes, first reason wins
CODE_NAMES = ['good', 'input_zero_weight', 'dead_or_single_pol', 'outside_band',
              'rfi_channel', 'rfi_subint', 'rfi_cell', 'low_snr_band']
NCODE = len(CODE_NAMES)
# one-sided tests look for high values only; the template tests (chi, box,
# neg, osc) are already one-sided significances (Gaussian z)
TWO_SIDED = {'rad': True, 'power': False, 'peak': False, 'fft': False,
             'chi': False, 'box': False, 'neg': False, 'osc': False}
TEMPLATE_TESTS = ('chi', 'box', 'neg', 'osc')
BOX_WIDTHS = (2, 4, 8, 16, 32)


def nanmed(x, axis=None):
    """NaN-ignoring median via one sort (much faster than np.nanmedian on the
    many short rows of a running median)."""
    x = np.asarray(x, dtype=float)
    if axis is None:
        v = x[~np.isnan(x)]
        return float(np.median(v)) if v.size else np.nan
    x = np.moveaxis(x, axis, -1)
    if x.shape[-1] == 0:
        return np.full(x.shape[:-1], np.nan)
    s = np.sort(x, -1)                                   # NaN sorts last
    n = (~np.isnan(x)).sum(-1)
    lo = np.maximum((n - 1) // 2, 0)[..., None]
    hi = np.maximum(n // 2, 0)[..., None]
    hi = np.minimum(hi, x.shape[-1] - 1)
    out = 0.5 * (np.take_along_axis(s, lo, -1) + np.take_along_axis(s, hi, -1))[..., 0]
    return np.where(n > 0, out, np.nan)


def mad_sigma(x, axis=None):
    """1.4826 x median absolute deviation, NaN ignored."""
    c = nanmed(x, axis)
    c = c if axis is None else np.expand_dims(c, axis)
    return 1.4826 * nanmed(np.abs(x - c), axis)


def odd(n):
    n = max(1, int(round(n)))
    return n if n % 2 else n + 1


def gauss_isf(logp):
    """Gaussian z whose upper-tail probability is exp(logp) (A&S 26.2.23)."""
    logp = np.minimum(np.nan_to_num(np.asarray(logp, float), nan=0.0), -1e-15)
    low = logp < np.log(0.5)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        t = np.sqrt(-2 * np.where(low, logp, np.log1p(-np.exp(logp))))
        z = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (
            1 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t ** 3)
    return np.where(low, z, -z)


def log_tail_max(logq, n):
    """log P(max of n iid > x) given log q = log P(one > x)."""
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        p = -np.expm1(n * np.log1p(-np.exp(logq)))
        return np.where(p > 1e-300, np.log(np.maximum(p, 1e-300)), np.log(n) + logq)


def log_erfc(y):
    e = np.frompyfunc(math.erfc, 1, 1)(np.where(np.isfinite(y), y, 0.0)).astype(float)
    with np.errstate(divide='ignore'):
        return np.where(e > 1e-300, np.log(np.maximum(e, 1e-300)),
                        -y * y - np.log(np.maximum(y, 1e-30) * np.sqrt(np.pi)))


def runmed(x, width, axis=-1):
    """NaN-aware running median; windows are truncated at the edges."""
    x = np.moveaxis(np.asarray(x, dtype=float), axis, -1)
    n = x.shape[-1]
    if width >= n:
        out = np.repeat(nanmed(x, -1)[..., None], n, axis=-1)
    else:
        h = width // 2
        pad = np.full(x.shape[:-1] + (h,), np.nan)
        win = np.lib.stride_tricks.sliding_window_view(
            np.concatenate([pad, x, pad], -1), 2 * h + 1, axis=-1)
        out = nanmed(win, -1)
    return np.moveaxis(out, -1, axis)


def robust_z(d, floor, center=None):
    """(d - center) / max(MAD sigma, floor); center defaults to the median."""
    median = nanmed(d)
    c = median if center is None else center
    # MAD is centred on the median even when the requested z centre is fixed.
    s = 1.4826 * nanmed(np.abs(d - median))
    s = floor if not np.isfinite(s) else max(float(s), floor)
    return (d - c) / s


def sumthreshold(z, chi1, axis, nlevel=6, rho=1.5):
    """SumThreshold (Offringa et al. 2010, AOFlagger) on high values of z.

    A run of M = 2**i samples along `axis` is flagged when its mean exceeds
    chi1 / rho**i; samples flagged at a smaller M count as exactly the current
    threshold.  NaN means no data: it contributes 0 and is never flagged."""
    z = np.moveaxis(z, axis, -1)
    nodata = ~np.isfinite(z)
    z0 = np.where(nodata, 0.0, z)
    flags = np.zeros(z.shape, bool)
    n = z.shape[-1]
    j = np.arange(n)
    for i in range(nlevel):
        m = 2 ** i
        if m > n:
            break
        chi = chi1 / rho ** i
        v = np.where(flags, chi, z0)
        c = np.concatenate([np.zeros(v.shape[:-1] + (1,)), np.cumsum(v, -1)], -1)
        hit = ((c[..., m:] - c[..., :-m]) / m > chi).astype(np.int64)
        h = np.concatenate([np.zeros(hit.shape[:-1] + (1,), np.int64), np.cumsum(hit, -1)], -1)
        lo = np.clip(j - m + 1, 0, n - m + 1)
        hi = np.clip(j + 1, 0, n - m + 1)
        flags |= (h[..., hi] - h[..., lo]) > 0
    return np.moveaxis(flags & ~nodata, -1, axis)


def iqrm(x, radius, threshold):
    """IQRM (Morello et al. 2022, MNRAS 510, 1393): high outliers of x.

    For lags +-1, 2, 3, 4, 6, 9 ... <= radius, point j votes against i when
    x[i] - x[j] exceeds median + threshold * IQR/1.349 of all lag differences.
    i is flagged if a voter of i received fewer votes than i.  NaN ignored."""
    idx = np.flatnonzero(np.isfinite(x))
    y = x[idx]
    n = len(y)
    out = np.zeros(len(x), bool)
    if n < 8 or threshold <= 0:
        return out
    radius = max(1, min(int(radius), n - 1))
    lags, lag = [], 1
    while lag <= radius:
        lags += [lag, -lag]
        lag = max(int(1.5 * lag), lag + 1)
    received = [set() for _ in range(n)]
    for k in lags:
        s = np.roll(y, k)
        if k > 0:
            s[:k] = y[0]
        else:
            s[k:] = y[-1]
        d = y - s                                   # d[i] = y[i] - y[i-k]
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        if q3 <= q1:
            continue
        for i in np.flatnonzero(d > med + threshold * (q3 - q1) / 1.349):
            received[i].add(int(np.clip(i - k, 0, n - 1)))
    nvote = np.array([len(r) for r in received])
    for i in range(n):
        if any(nvote[j] < nvote[i] for j in received[i]):
            out[idx[i]] = True
    return out


def phase_ranges(spec, nbin):
    """'0.4:0.9,0.95:0.05' -> boolean bin mask (wrapping allowed)."""
    phase = (np.arange(nbin) + 0.5) / nbin
    m = np.zeros(nbin, bool)
    for part in spec.split(','):
        lo, hi = (float(v) for v in part.split(':'))
        m |= ((phase >= lo) & (phase < hi)) if lo < hi else ((phase >= lo) | (phase < hi))
    return m


def min_window(profile, frac):
    """Lowest-mean contiguous circular window covering `frac` of the period."""
    n = len(profile)
    w = min(n, max(1, int(round(frac * n))))
    c = np.convolve(np.r_[profile, profile[:w - 1]], np.ones(w), 'valid')[:n]
    m = np.zeros(n, bool)
    m[(int(np.argmin(c)) + np.arange(w)) % n] = True
    return m


def dilate(m, k):
    out = m.copy()
    for s in range(1, k + 1):
        out |= np.roll(m, s) | np.roll(m, -s)
    return out


def minimum_background(nbin):
    """Keep a measurable baseline, including low phase resolutions."""
    return max(4, int(np.ceil(nbin / 8)))


def narrow_offpulse(profile, min_off=0.3):
    """Boxcar search (widths n/64 .. n/16) against the empirical noise of the
    baseline window (so red noise is included); on-pulse = smoothed profile
    > 3 sigma above baseline, padded by 2% of the period.  Needs a > 6 sigma
    detection, otherwise returns the lowest-mean 40% window."""
    n = len(profile)
    best = None
    for w in sorted({max(3, n // d) for d in (64, 32, 16)}):
        ext = np.r_[profile[-w:], profile, profile[:w]]
        sm = np.convolve(ext, np.ones(w) / w, 'same')[w:-w]
        bw = min_window(sm, 0.5)
        base, s = sm[bw].mean(), sm[bw].std()
        if s > 0 and (best is None or (sm.max() - base) / s > best[0]):
            best = ((sm.max() - base) / s, sm, base, s)
    if best is None or best[0] < 6:
        return min_window(profile, 0.4), False
    _, sm, base, s = best
    off = ~dilate(sm > base + 3 * s, max(2, n // 50))
    if off.mean() < min_off:
        return min_window(sm, min_off), True
    return off, True


def find_offpulse(profile, min_off=0.125):
    """Adaptive circular pulse support; no fixed bin count or 1/8 duty limit."""
    model = pulse_model(profile)
    if model is None or model['training_strength'] < 6:
        return min_window(profile, 0.4), False
    off = ~dilate(model['support'], max(1, len(profile) // 50))
    narrow_off, narrow_seen = narrow_offpulse(profile)
    if narrow_seen and (off & narrow_off).sum() >= minimum_background(len(profile)):
        off &= narrow_off
    if off.sum() < max(minimum_background(len(profile)), int(np.ceil(min_off * len(profile)))):
        return min_window(profile, max(min_off, minimum_background(len(profile)) / len(profile))), True
    return off, True


def pulse_evidence_reasons(q):
    """Require the selected route and measured time/frequency alignment."""
    reasons = []
    for feature in ('z_a_to_b', 'z_b_to_a'):
        value = q.get(feature)
        if value is None or not np.isfinite(value) or value < PASS_LIMITS['min_direction_z']:
            reasons.append(feature + '_weak')
    gap, tolerance = q.get('pulse_phase_gap'), q.get('pulse_phase_tolerance')
    if (gap is None or tolerance is None or not np.isfinite(gap) or
            not np.isfinite(tolerance) or gap > tolerance):
        reasons.append('half_pulse_windows_disagree')
    frequency = q.get('evidence', {}).get('frequency')
    if frequency is not None:
        reasons.extend('frequency_' + reason for reason in pulse_evidence_reasons(frequency))
    alignment = q.get('frequency_alignment')
    if alignment is not None:
        if not alignment['available']:
            reasons.append('frequency_alignment_unavailable')
        elif alignment['mismatches']:
            reasons.append('frequency_channels_not_aligned')
    alignment = q.get('time_alignment')
    if alignment is not None and alignment['applicable']:
        if not alignment['available']:
            reasons.append('time_alignment_unavailable')
        elif alignment['mismatches']:
            reasons.append('time_subints_not_aligned')
    return reasons


QUALITY_WEIGHTS = dict(prominence=0.30, flatness=0.30, cleanliness=0.30, snr=0.10)
BASELINE_REVIEW_RATIO = 0.10
BASELINE_FAIL_RATIO = 0.20
BASELINE_FLATNESS_SCALE = 0.70  # Preserve the four existing score mappings.
PERIODIC_BASELINE_MIN_PERIOD = 0.02


def quiet_reference(values, sampling_sigma):
    """Lower-noise ensemble, corrected for selecting its lowest quartile.

    Inspired by mvRfi's low-noise reference; never use a single extreme minimum.
    Values and sampling_sigma are in log RMS units.
    """
    finite = np.sort(np.asarray(values)[np.isfinite(values)])
    if finite.size < 4:
        return float(np.median(finite)) if finite.size else None
    core = finite[:max(2, int(np.ceil(finite.size / 2)))]
    return float(np.median(core) + 0.67448975 * sampling_sigma)


def periodic_baseline(profile, off, pulse_height, white_noise):
    """Fit harmonics on actual off-pulse coordinates, never zero-fill the pulse.

    A visible regular ripple must explain >=20% of baseline variance, have
    semi-amplitude >=10% of pulse height, and exceed six fitted-amplitude errors.
    Harmonics 2..Nyquist/2 require at least two cycles and four bins per cycle.
    """
    p = np.asarray(profile, float)
    off = np.asarray(off, bool)
    result = dict(detected=False, period_fraction=None, harmonic=None,
                  amplitude_to_peak=None, explained_variance=None, amplitude_snr=None,
                  min_period_fraction=PERIODIC_BASELINE_MIN_PERIOD,
                  min_amplitude_to_peak=0.10, min_explained_variance=0.20, min_amplitude_snr=6.0)
    if (off.sum() < max(12, minimum_background(len(p))) or pulse_height <= 0
            or not np.isfinite(p).all() or not np.isfinite(white_noise) or white_noise <= 0):
        return result
    y = p[off]
    variance = float(np.sum((y - y.mean()) ** 2))
    if variance <= 0:
        return result
    phase = (np.flatnonzero(off) + 0.5) / len(p)
    best = None
    for harmonic in range(2, min(50, len(p) // 4) + 1):
        angle = 2 * np.pi * harmonic * phase
        design = np.column_stack((np.ones(len(y)), np.cos(angle), np.sin(angle)))
        gram = design.T @ design
        if np.linalg.cond(gram) > 100:
            continue
        coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = y - design @ coefficients
        explained = max(0.0, 1 - float(residual @ residual) / variance)
        amplitude = float(np.hypot(*coefficients[1:]))
        if amplitude <= 0:
            continue
        direction = coefficients[1:] / amplitude
        noise = max(white_noise, float(np.sqrt(residual @ residual / max(1, len(y) - 3))))
        error = noise * np.sqrt(direction @ np.linalg.inv(gram)[1:, 1:] @ direction)
        snr = amplitude / error if error > 0 else 0.0
        candidate = dict(harmonic=harmonic, period_fraction=1 / harmonic,
                         amplitude_to_peak=amplitude / pulse_height,
                         explained_variance=explained, amplitude_snr=snr)
        if best is None or explained > best['explained_variance']:
            best = candidate
    if best is not None:
        result.update(best)
        result['detected'] = bool(best['period_fraction'] > PERIODIC_BASELINE_MIN_PERIOD
            and best['amplitude_to_peak'] >= .10 and best['explained_variance'] >= .20
            and best['amplitude_snr'] >= 6)
    return result


def profile_quality(profile, off):
    """Off-pulse RMS and pulse peak share raw amplitude units; no detrending."""
    p = np.asarray(profile, dtype=float)
    off = np.asarray(off, bool)
    if (not np.isfinite(p).all() or off.sum() < minimum_background(len(p))
            or not (~off).any()):
        return None
    baseline = p[off]
    level = float(np.mean(baseline))
    rms = float(np.sqrt(np.mean((baseline - level) ** 2)))
    differences = np.diff(p)[off[1:] & off[:-1]]
    white = float(mad_sigma(differences) / np.sqrt(2)) if differences.size >= 3 else 0.0
    if not np.isfinite(white) or white <= 0 or rms <= 0:
        return None
    # The height is measured only in the identified pulse window. Keeping the
    # unsmoothed peak makes the 10%/20% RMS ratios independent of smoothing width.
    height = float(np.max(p[~off]) - level)
    if height <= 0:
        return None
    ratio = rms / height
    prominence = height / white
    # Integrated on-pulse S/N includes baseline-estimation uncertainty.
    on = ~off
    integrated_snr = max(0.0, float(np.sum(p[on] - level)) /
                         (rms * np.sqrt(on.sum() * (1 + on.sum() / off.sum()))))
    return dict(pulse_height=height, baseline_rms=rms, white_noise_rms=white,
                baseline_to_peak=ratio, prominence=prominence,
                integrated_snr=integrated_snr,
                periodic_baseline=periodic_baseline(p, off, height, white))


def residual_cleanliness(cube, good, mu, sd, off):
    """Score residual background in both channel and subint projections.

    Whitening removes gain and sample-count differences. The lower-noise half
    estimates the reference, with a white-noise sampling correction and floor.
    """
    channel, subint, _ = integrate(cube, good, mu, sd)
    result = {}
    scores = []
    noff = int(off.sum())
    if noff < minimum_background(cube.shape[-1]):
        return dict(score=0.0, axes={})
    sampling = 1 / np.sqrt(2 * max(1, noff - 1))
    for name, profiles in (('channel', channel), ('subint', subint)):
        valid = np.isfinite(profiles).all(1)
        background = profiles[valid][:, off]
        if not len(background):
            continue
        rms = np.std(background, axis=1)
        rms = rms[np.isfinite(rms) & (rms > 0)]
        if not rms.size:
            continue
        reference = float(np.clip(np.exp(quiet_reference(np.log(rms), sampling)), 1.0,
                                  np.exp(3 * sampling)))
        ratio = rms / reference
        excess = ratio > max(1.4, np.exp(3 * sampling))
        tail = float(np.mean(excess))
        upper = float(np.percentile(ratio, 90))
        score = (1 - tail) / max(1.0, upper)
        scores.append(score)
        result[name] = dict(reference_rms=reference, profiles=int(rms.size),
                            excessive_fraction=tail, p90_rms_ratio=upper, score=score)
    return dict(score=float(np.mean(scores)) if scores else 0.0, axes=result)


def raw_profile(cube, good, mu, cache=None):
    """Baseline-subtracted sum with the original row/channel reduction order.

    The cache belongs to one observation; exact masks and baseline statistics
    are required, including dtype/shape. Callers must not modify the result.
    """
    def compute():
        profile = np.zeros(cube.shape[-1], dtype=np.float64)
        for t in np.flatnonzero(good.any(1)):
            g = good[t]
            profile += (cube[t, g].astype(np.float64) - mu[t, g, None]).sum(0)
        return profile
    if cache is None:
        return compute()
    return cache.get(('raw_profile', good.shape, good.dtype.str, good.tobytes(),
                      mu.shape, mu.dtype.str, mu.tobytes()), compute)


def weighted_quality(cube, good, mu, sd, off, cache=None):
    """Measure components with factory weights; configure_quality applies run settings."""
    profile = raw_profile(cube, good, mu, cache)
    if np.all(off):
        # Some callers provide only an availability mask. Derive pulse support
        # rather than treating the pulse itself as off-pulse noise.
        model = pulse_model(profile)
        if model is not None:
            off = ~dilate(model['support'], max(1, len(profile) // 50))
    measurements = profile_quality(profile, off)
    cleanliness = residual_cleanliness(cube, good, mu, sd, off)
    components = dict.fromkeys(QUALITY_WEIGHTS, 0.0)
    if measurements is not None:
        components.update(prominence=float(np.clip(measurements['prominence'] / 10, 0, 1)),
            flatness=float(np.clip(1 - measurements['baseline_to_peak'] / BASELINE_FLATNESS_SCALE, 0, 1)),
            cleanliness=cleanliness['score'],
            snr=float(np.clip(measurements['integrated_snr'] / 10, 0, 1)))
    contributions = {name: 10 * QUALITY_WEIGHTS[name] * components[name]
                     for name in QUALITY_WEIGHTS}
    return dict(version=3, weights=QUALITY_WEIGHTS.copy(), components=components,
                offpulse_bins=np.flatnonzero(off).tolist(),
                contributions=contributions, score=float(sum(contributions.values())),
                measurements=measurements, cleanliness=cleanliness,
                baseline_review_ratio=BASELINE_REVIEW_RATIO, baseline_fail_ratio=BASELINE_FAIL_RATIO)


def configure_quality(q, a):
    """Attach this run's policy to the measured quality, including auto trials.

    Reports carry their own policy so later review never uses today's INI.
    """
    assessment = q.get('weighted_quality')
    if assessment is None:
        return q
    assessment.update(version=4,
        baseline_review_ratio=a.baseline_review_percent / 100,
        baseline_fail_ratio=a.baseline_fail_percent / 100)
    weights = {name: getattr(a, 'weight_' + name) / 100 for name in QUALITY_WEIGHTS}
    if 'components' in assessment:
        contributions = {name: 10 * weight * assessment['components'][name]
                         for name, weight in weights.items()}
        assessment.update(weights=weights, contributions=contributions,
                          score=float(sum(contributions.values())))
    return q


def quality_reasons(q):
    assessment = q.get('weighted_quality')
    if assessment is None:
        return []  # Legacy reports/crossfit-only diagnostics retain evidence scoring.
    measurements = assessment.get('measurements')
    if not measurements:
        return ['quality_unavailable']
    ratio = measurements['baseline_to_peak']
    version = assessment.get('version', 3)
    legacy = version in (1, 2)
    fail_ratio = assessment.get('baseline_fail_ratio',
                                .70 if version == 1 else .60 if version == 2 else BASELINE_FAIL_RATIO)
    review_ratio = assessment.get('baseline_review_ratio', .50 if legacy else BASELINE_REVIEW_RATIO)
    if version == 1:
        if ratio >= fail_ratio:
            return ['baseline_rms_at_least_70_percent']
    elif ratio > fail_ratio:
        if version >= 4:
            return ['baseline_rms_above_fail_limit']
        return ['baseline_rms_above_60_percent' if version == 2 else 'baseline_rms_above_20_percent']
    if ratio >= review_ratio:
        if version >= 4:
            return ['baseline_rms_at_least_review_limit']
        return ['baseline_rms_at_least_50_percent' if legacy else 'baseline_rms_at_least_10_percent']
    if measurements.get('periodic_baseline', {}).get('detected'):
        return ['periodic_baseline_above_2_percent']
    return []


def judge(q, a):
    """Engineering evidence score, not a calibrated false-alarm probability."""
    base = a.pass_z if a.pass_z is not None else CALIB['pass_z']
    thr = base * a.pass_strictness
    assessment = q.get('weighted_quality')
    v = assessment['score'] if assessment is not None else q.get('z_pulse')
    score = float(v) if v is not None else float('nan')
    passed = bool(np.isfinite(score) and score >= thr and not pulse_evidence_reasons(q)
                  and not quality_reasons(q))
    return score, thr, passed


def result_verdict(score, passed, quality=None):
    """Apply baseline hard limits before the weighted-score review boundary."""
    reasons = quality_reasons(quality or {})
    if any(reason in reasons for reason in ('baseline_rms_at_least_70_percent',
            'baseline_rms_above_60_percent', 'baseline_rms_above_20_percent',
            'baseline_rms_above_fail_limit', 'quality_unavailable')):
        return 'fail'
    if any(reason in reasons for reason in ('baseline_rms_at_least_50_percent', 'baseline_rms_at_least_10_percent',
                                           'baseline_rms_at_least_review_limit', 'periodic_baseline_above_2_percent')):
        return 'need_recheck'
    if passed:
        return 'pass'
    return 'need_recheck' if score is not None and np.isfinite(score) and score >= RECHECK_SCORE else 'fail'


def verdict_label(verdict):
    return {'pass': 'passed', 'need_recheck': 'recheck', 'fail': 'failed'}.get(verdict, verdict)


def load_template(path, nbin):
    """Standard profile (total intensity, scrunched) resampled to nbin, peak 1."""
    import psrchive
    s = psrchive.Archive_load(str(path))
    s.pscrunch()
    if not s.get_dedispersed():
        s.dedisperse()
    s.fscrunch()
    s.tscrunch()
    t = np.array(s.get_Profile(0, 0, 0).get_amps(), dtype=float)
    t = resample_profile(t, nbin)
    t -= np.median(t[min_window(t, 0.125)])
    if not np.isfinite(t).all() or t.max() <= 0:
        raise ValueError(f'reference profile has no finite positive pulse: {path}')
    return t / t.max()


def align(template, profile):
    """Circular shift (bins) that best aligns template to profile."""
    n = len(profile)
    cc = np.fft.irfft(np.fft.rfft(profile) * np.conj(np.fft.rfft(template)), n)
    return int(np.argmax(cc))


def template_offpulse(template, profile, frac=0.1, min_off=0.125):
    """Reference support has priority; phase is fitted separately per observation.

    min_off is a legacy argument; reference_support enforces minimum_background.
    """
    t = np.roll(template, align(template, profile))
    on = reference_support(t, frac)
    if on is None:
        raise ValueError('reference has insufficient off-pulse baseline')
    return ~on, True, t


def whitened_profile(cube, good, mu=None, sd=None):
    """Raw baseline-subtracted sum / sqrt(count) when (mu, sd) are provided.

    sd only selects positive-noise cells in this branch; it does not whiten
    their amplitudes. Without (mu, sd),
    a robust version is returned: per subint median over channels of
    median/MAD-normalised profiles, each row clipped at 4 sigma, mean over subints."""
    nt, nc, nb = cube.shape
    if mu is None:
        rows = []
        for t in range(nt):
            x = cube[t][good[t]].astype(np.float64)
            if len(x) < 4:
                continue
            x -= np.median(x, 1, keepdims=True)
            s = 1.4826 * np.median(np.abs(x), 1)
            if (s > 0).sum() >= 4:
                r = np.median(x[s > 0] / s[s > 0, None], 0)
                rs = mad_sigma(r)
                rows.append(np.clip(r, -4 * rs, 4 * rs) if rs > 0 else r)
        return np.mean(rows, 0) if rows else np.zeros(nb)
    acc, n = np.zeros(nb), 0
    for t in range(nt):
        g = good[t] & (sd[t] > 0)
        if g.any():
            acc += (cube[t][g] - mu[t, g, None]).sum(0)     # raw sum, as psrchive fscrunch
            n += int(g.sum())
    return acc / np.sqrt(max(n, 1))


def cell_features(cube, off, chunk=8):
    """Off-pulse statistics of every (subint, channel) profile: mu, sd and
    two spike/periodicity statistics converted to approximate Gaussian-equivalent
    scores using white-noise models (extreme value of noff |N(0,1)| samples;
    extreme value of noff/2 exponential harmonic powers).  On-pulse bins are
    zero-filled for the FFT, so the pulsar itself never enters."""
    nt, nc, nb = cube.shape
    noff = int(off.sum())
    f = {k: np.empty((nt, nc)) for k in ('mu', 'sd', 'peak', 'fft')}
    for t0 in range(0, nt, chunk):
        sl = slice(t0, t0 + chunk)
        x = cube[sl][..., off].astype(np.float64)
        m = x.mean(-1)
        r = x - m[..., None]
        s = np.sqrt((r * r).mean(-1))
        full = np.zeros(x.shape[:-1] + (nb,))
        full[..., off] = r
        p = np.abs(np.fft.rfft(full, axis=-1)[..., 1:(nb + 1) // 2]) ** 2
        with np.errstate(divide='ignore', invalid='ignore'):
            f['mu'][sl], f['sd'][sl] = m, s
            f['peak'][sl] = np.abs(r).max(-1) / s
            f['fft'][sl] = p.max(-1) / (noff * s * s)
    with np.errstate(divide='ignore', invalid='ignore'):
        lq = log_erfc(f['peak'] / np.sqrt(2))
        f['peak'] = gauss_isf(log_tail_max(lq, noff))
        f['fft'] = gauss_isf(log_tail_max(-f['fft'], max(1, noff // 2)))
    return f


def logsf(z):
    """log of the Gaussian upper tail probability."""
    return log_erfc(np.asarray(z, float) / np.sqrt(2)) - np.log(2)


def prepare_profile_tests(tmpl, on, nb):
    """Template/window constants shared by chunks; arithmetic is unchanged."""
    have_t = tmpl is not None and np.ptp(tmpl) > 0
    offb = np.ones(nb, bool) if on is None else ~on
    tp = tn = tpos = None
    if have_t:
        # Fit amplitude on pulse bins and baseline off pulse; keep template
        # mismatch from moving the baseline.
        tp = np.where(offb, 0.0, tmpl) if on is not None else tmpl - tmpl.mean()
        tn = float(np.sqrt((tp * tp).sum()))
        have_t = tn > 0
        # The running maximum preserves the original mismatch envelope on wings.
        tpos = np.maximum(tmpl, 0.0)
        h = max(2, int((tpos > 0.5 * tpos.max()).sum()) // 2)
        tpos = np.lib.stride_tricks.sliding_window_view(
            np.pad(tpos, (h, h), mode='wrap'), 2 * h + 1).max(-1)
    n_on = int(on.sum()) if on is not None else 0
    offm = np.ones(nb) if on is None else (~on).astype(float)
    n_off_b = int(offm.sum())
    widths = [w for w in BOX_WIDTHS if w <= nb // 8]
    # Boxcar starts whose full circular window lies off pulse.
    cnt = np.r_[0, np.cumsum(np.r_[1 - offm, 1 - offm])]
    won = {w: (cnt[np.arange(nb) + w] - cnt[np.arange(nb)]) == 0 for w in widths}
    return have_t, offb, tp, tn, tpos, n_on, offm, n_off_b, widths, won


def profile_tests(y, tmpl, on, eps, noff, chunk=64, prepared=None):
    """Template-consistency tests of whitened profiles y (..., nbin); every bin
    is ~N(0,1) for pure radiometer noise.  Model: y = b + a*t with a free
    amplitude a per profile (scintillation, nulling, giant pulses are absorbed),
    t = template minus its mean.  The residual is down-weighted by
    sqrt(1 + (eps*a*t)^2) so that a fractional template mismatch eps is not RFI.
    Returns approximate one-sided Gaussian-equivalent engineering scores:
      chi  residual power in the on-pulse window (RFI hidden under the pulse)
      box  largest |boxcar sum| of widths 2..32 bins lying in the off-pulse
           window (humps and dips where no pulse can be)
      neg  -a/sigma_a: a significant dip where the pulse should be
      osc  largest Fourier harmonic of the off-pulse residual (several peaks and
           troughs per period)
    box and osc never look at the on-pulse bins, so a bright pulse whose shape
    differs from the template (scintle, frequency evolution, other backend)
    cannot trigger them; chi tolerates the mismatch through eps."""
    shp = y.shape[:-1]
    nb = y.shape[-1]
    y = np.asarray(y, dtype=np.float64).reshape(-1, nb)
    valid_rows = np.isfinite(y).all(-1)
    out = {k: np.full(len(y), np.nan) for k in TEMPLATE_TESTS}
    if prepared is None:
        prepared = prepare_profile_tests(tmpl, on, nb)
    have_t, offb, tp, tn, tpos, n_on, offm, n_off_b, widths, won = prepared
    for i0 in range(0, len(y), chunk):
        # Missing rows must remain missing.  nan_to_num's default infinity ->
        # float64.max creates overflows in residual squares and cumulative sums.
        # Scores are capped at 100 sigma below; a million noise sigmas is already
        # far beyond that range. Bound finite extremes only in this analysis copy.
        valid = valid_rows[i0:i0 + chunk]
        x = np.clip(np.where(valid[:, None], y[i0:i0 + chunk], 0.0), -1e6, 1e6)
        b = x[:, offb].mean(-1, keepdims=True)
        r = x - b
        if have_t:
            amp = (r @ tp) / tn                       # a / sigma_a
            out['neg'][i0:i0 + chunk] = -amp
            a = amp / tn
            r = r - a[:, None] * tp
            # null hypothesis: noise plus a template mismatch of up to eps x pulse
            r = r / np.hypot(1.0, eps * np.maximum(a, 0)[:, None] * tpos)
        if n_on >= 4:
            q = (r[:, on] ** 2).sum(-1)
            dof = max(n_on - (1 if have_t else 0), 1)
            out['chi'][i0:i0 + chunk] = (q - dof) / np.sqrt(2 * dof * (1 + dof / max(noff, 1)))
        if widths:
            ext = np.concatenate([r, r[:, :max(widths)]], -1)
            c = np.concatenate([np.zeros((len(r), 1)), np.cumsum(ext, -1)], -1)
            best = np.full(len(r), -np.inf)
            for w in widths:
                ok_w = won[w]
                if not ok_w.any():
                    continue
                m = np.abs(c[:, w:w + nb] - c[:, :nb])[:, ok_w].max(-1) / np.sqrt(w)
                best = np.maximum(best, gauss_isf(log_tail_max(log_erfc(m / np.sqrt(2)),
                                                               max(1.0, ok_w.sum() / w))))
            out['box'][i0:i0 + chunk] = gauss_isf(logsf(best) + np.log(len(widths)))
        ro = r * offm
        p = np.abs(np.fft.rfft(ro, axis=-1)[:, 1:(nb + 1) // 2]) ** 2 / max(n_off_b, 1)
        out['osc'][i0:i0 + chunk] = gauss_isf(log_tail_max(-p.max(-1), p.shape[-1]))
    for v in out.values():
        v[~valid_rows] = np.nan
    return {k: np.clip(v, -8, 100).reshape(shp) for k, v in out.items()}


def integrate(cube, good, mu, sd):
    """Noise-whitened profiles summed over subints per channel (nc, nb) and
    over channels per subint (nt, nb), each divided by sqrt(count) so that
    independent unit-variance noise stays approximately N(0,1) per bin;
    NaN rows where nothing is summed."""
    nt, nc, nb = cube.shape
    ft, tp = np.zeros((nc, nb)), np.full((nt, nb), np.nan)
    nf = np.zeros(nc)
    for t in range(nt):
        g = good[t] & (sd[t] > 0) & np.isfinite(sd[t])
        if g.any():
            y = (cube[t][g].astype(np.float64) - mu[t, g, None]) / sd[t, g, None]
            ft[g] += y
            nf[g] += 1
            tp[t] = y.sum(0) / np.sqrt(g.sum())
    ft = ft / np.sqrt(np.maximum(nf, 1))[:, None]
    ft[nf == 0] = np.nan
    return ft, tp, nf


def cell_template_features(cube, mu, sd, tmpl, on, eps, noff, chunk=4):
    nt, nc, nb = cube.shape
    f = {k: np.full((nt, nc), np.nan) for k in TEMPLATE_TESTS}
    prepared = prepare_profile_tests(tmpl, on, nb)
    for t0 in range(0, nt, chunk):
        sl = slice(t0, t0 + chunk)
        with np.errstate(divide='ignore', invalid='ignore'):
            y = (cube[sl].astype(np.float64) - mu[sl][..., None]) / sd[sl][..., None]
        z = profile_tests(y, tmpl, on, eps, noff, prepared=prepared)
        for k in TEMPLATE_TESTS:
            f[k][sl] = z[k]
    return f


def smooth_circ(p, w):
    """Circular boxcar in O(n + width), including high-resolution profiles."""
    p = np.asarray(p, dtype=float)
    w = max(1, min(len(p), int(w)))
    if w == 1:
        return p.copy()
    indices = np.arange(-w // 2 if w % 2 == 0 else -(w // 2),
                        len(p) + (w - 1) // 2) % len(p)
    extended = p[indices]
    cumulative = np.r_[0.0, np.cumsum(extended)]
    return (cumulative[w:] - cumulative[:-w]) / w


def ccf(P, T):
    """Circular cross-correlation of mean-subtracted P and T (lag = shift of T)."""
    n = len(P)
    return np.fft.irfft(np.fft.rfft(P - P.mean()) * np.conj(np.fft.rfft(T - T.mean())), n)


def unit_noise(P, off):
    """Profile with off-pulse median 0 and robust off-pulse sigma 1."""
    q = P - np.median(P[off])
    s = 1.4826 * np.median(np.abs(q[off]))
    return q / s if s > 0 else q * np.nan


def split_review(cube, code0, code, diag, width=None, quality=None, cache=None):
    """Diagnostic only: never rephase halves or change the verification decision."""
    nt, nc, nb = cube.shape
    valid = np.isfinite(diag['sd']) & (diag['sd'] > 0) & np.isfinite(diag['mu'])
    ok = (code == GOOD) & valid
    axis = (quality or {}).get('evidence_axis')
    if axis not in ('time', 'frequency'):
        axis = 'time' if np.count_nonzero(ok.any(1)) > 1 else 'frequency'
    halves = evidence_masks(ok, axis)
    method = 'alternating_live_subints' if axis == 'time' else 'contiguous_live_channels'
    off = diag['off']
    w = width or max(2, nb // 64)
    def profile(mask):
        acc = raw_profile(cube, mask, diag['mu'], cache)
        if not mask.any():
            return np.full(nb, np.nan)
        return unit_noise(acc, off)
    def serial(values):
        return [float(v) if np.isfinite(v) else None for v in values]
    summaries = []
    after_profiles = []
    for half in halves:
        # Extend the chosen partition across its original rows/columns. Keeping
        # this partition fixed shows what was removed from each scored half.
        selector = half.any(1)[:, None] if method == 'alternating_live_subints' else half.any(0)[None, :]
        before = (code0 == GOOD) & valid & selector
        p0, p1 = profile(before), profile(half)
        after_profiles.append(p1)
        summaries.append(dict(subint_indices=np.flatnonzero(half.any(1)).tolist(),
                              channel_indices=np.flatnonzero(half.any(0)).tolist(),
                              eligible_cells_before=int(before.sum()), retained_cells=int(half.sum()),
                              removed_cells=int((before & ~half).sum()),
                              profile_before=serial(p0), profile_after=serial(p1)))
    full0, full1 = profile((code0 == GOOD) & valid), profile((code == GOOD) & valid)
    def shifted_peak(profiles):
        if not all(np.isfinite(p).all() for p in profiles):
            return None
        correlation = ccf(smooth_circ(profiles[0], w), smooth_circ(profiles[1], w))
        lag = int(np.argmax(correlation))
        if lag > nb // 2:
            lag -= nb
        return lag / nb
    return dict(partition=method, evidence_subint=None, smoothing_bins=int(w), offpulse_bins=np.flatnonzero(off).tolist(),
                halves=summaries, full_profile_before=serial(full0), full_profile_after=serial(full1),
                diagnostic_best_lag_phase=shifted_peak(after_profiles),
                initial_eligible_cells=int((code0 == GOOD).sum()),
                removed_subint_indices=np.flatnonzero((code0 == GOOD).any(1) & ~(code == GOOD).any(1)).tolist(),
                removed_channel_indices=np.flatnonzero((code0 == GOOD).any(0) & ~(code == GOOD).any(0)).tolist(),
                caveat='Diagnostic lag is searched and biased; it never aligns the halves for scoring. Before-half profiles use the final scored partition; wholly removed rows/channels appear only in the full-before profile and removed-index lists. Profiles are individually normalised by robust off-pulse noise, not absolute flux.')


def resample_profile(profile, nbin):
    """Periodic, phase-centred interpolation preserves fractional pulse width."""
    p = np.asarray(profile, dtype=float)
    if len(p) == nbin:
        return p.copy()
    x = (np.arange(nbin) + 0.5) / nbin * len(p) - 0.5
    return np.interp(x, np.arange(len(p)), p, period=len(p))


def reference_support(template, frac=0.1):
    t = np.asarray(template, dtype=float)
    if len(t) < 16 or not np.isfinite(t).all():
        return None
    t = t - np.median(t[min_window(t, 0.125)])
    if t.max() <= 0:
        return None
    on = dilate(t > frac * t.max(), max(0, len(t) // 100))
    return on if on.any() and (~on).sum() >= minimum_background(len(t)) else None


def pulse_model(profile, reference=None, frac=0.1):
    """Train phase/shape on one half only; external reference support takes priority.

    Without a reference, search circular widths from one bin to the available
    period minus baseline. Geometric widths scale with resolution; disconnected
    significant components are retained inside the selected envelope.
    """
    p = np.asarray(profile, dtype=np.float64)
    n = len(p)
    if n < 16 or not np.isfinite(p).all():
        return None
    background = min_window(p, 0.125)
    base = np.median(p[background])
    noise = mad_sigma(p - np.median(p))
    if not np.isfinite(noise) or noise <= 0:
        return None
    q = (p - base) / noise
    source = 'observation'
    if reference is not None:
        t = resample_profile(reference, n)
        ref_on = reference_support(t, frac)
        if ref_on is None:
            return None
        shift = align(t, p)
        support = np.roll(ref_on, shift)
        # Reference determines occupancy/components, not the target half's phase.
        shape = smooth_circ(q, max(1, int(ref_on.sum()) // 16))
        shape = np.maximum(shape - np.median(shape[~support]), 0)
        source = 'reference'
        strength = float((q - q.mean()) @ np.roll(t - t.mean(), shift) /
                         max(np.linalg.norm(t - t.mean()), 1e-30))
    else:
        max_width = n - minimum_background(n)
        widths = sorted(set([1, max_width] + [int(w) for w in
                            np.geomspace(1, max_width, min(64, max_width))]))
        centred = q - q.mean()
        cumulative = np.r_[0.0, np.cumsum(np.r_[centred, centred])]
        best = None
        for w in widths:
            sums = cumulative[w:w + n] - cumulative[:n]
            start = int(np.argmax(sums))
            strength = float(sums[start] / np.sqrt(w * (1 - w / n)))
            if best is None or strength > best[0]:
                best = strength, start, w
        strength, start, w = best
        support = np.zeros(n, bool)
        support[(start + np.arange(w)) % n] = True
        shape = smooth_circ(q, max(1, w // 16))
        shape = np.maximum(shape - np.median(shape[~support]), 0)
        # A second genuine component may lie outside the best boxcar. Include
        # significant components across the full training profile, never target data.
        baseline_noise = mad_sigma(q[~support])
        level = max(0.1 * shape.max(), 3.0 * baseline_noise)
        component = dilate(shape > level, max(0, n // 200))
        if component.any() and (~component).sum() >= minimum_background(n):
            support = component
        baseline_noise = mad_sigma(q[~support])
        contrast = np.where(support, shape, 0.0)
        contrast -= contrast.mean()
        if baseline_noise > 0 and np.linalg.norm(contrast) > 0:
            strength = float((q - q.mean()) @ contrast /
                             (baseline_noise * np.linalg.norm(contrast)))
    template = np.where(support, shape, 0.0)
    if not (template > 0).any() or (~support).sum() < minimum_background(n):
        return None
    # Peak is a diagnostic only; agreement is measured by full-model correlation.
    return dict(template=template, support=support, width=int(support.sum()),
                phase=int(np.argmax(template)), training_strength=float(strength),
                width_source=source)


def fixed_response(profile, model):
    """Fixed-phase model response with an empirical correlated-noise scale.

    Subtract only the fitted amplitude at zero lag before estimating shifted
    residual responses. This extends the old correlation-noise idea to broad
    models without requiring empty lags beyond twice the pulse width.
    """
    p = np.asarray(profile, dtype=float)
    if not np.isfinite(p).all():
        return np.nan
    t = model['template']
    off = ~model['support']
    if off.sum() < minimum_background(len(p)):
        return np.nan
    base = np.median(p[off])
    noise = mad_sigma(p[off])
    if not np.isfinite(noise) or noise <= 0:
        return np.nan
    q = (p - base) / noise
    centred = t - t.mean()
    norm2 = float(centred @ centred)
    if norm2 <= 0:
        return np.nan
    response = float((q - q.mean()) @ centred)
    amplitude = max(0.0, response / norm2)
    residual = q - amplitude * centred
    shifted = ccf(residual, t)[1:]
    empirical = mad_sigma(shifted)
    scale = max(float(empirical), np.sqrt(norm2))
    return response / scale


def pulse_phase_tolerance(nbin, width_a, width_b):
    """Conservative agreement window, with a floor of one measurable bin."""
    return max(1.0, min(nbin * PASS_LIMITS['max_phase_gap_fraction'],
                        (width_a + width_b) * PASS_LIMITS['phase_width_fraction'])) / nbin


def crossfit_pulse(pa, pb, reference=None, frac=0.1, models=None):
    """Swap training/testing halves; never rephase a target to improve its score."""
    result = dict(z_pulse=None, z_a_to_b=None, z_b_to_a=None, pulse_phase_gap=None,
                  pulse_phase_tolerance=None, pulse_width_a=None, pulse_width_b=None, pulse_duty_a=None, pulse_duty_b=None,
                  width_source='reference' if reference is not None else 'observation')
    if pa is None or pb is None:
        return result
    if models is None:
        models = [pulse_model(p, reference, frac) for p in (pa, pb)]
    if any(m is None for m in models):
        return result
    ma, mb = models
    n = len(pa)
    za, zb = fixed_response(pb, ma), fixed_response(pa, mb)
    correlation = ccf(ma['template'], mb['template'])
    lag = int(np.argmax(correlation))
    gap = min(lag, n - lag)
    # A broad model must not make arbitrary phase differences acceptable.
    tolerance = pulse_phase_tolerance(n, ma['width'], mb['width'])
    combined = float((za + zb) / np.sqrt(2)) if np.isfinite(za) and np.isfinite(zb) else None
    result.update(z_pulse=combined, z_a_to_b=za, z_b_to_a=zb,
                  pulse_phase_gap=gap / n, pulse_phase_tolerance=tolerance,
                  pulse_width_a=ma['width'], pulse_width_b=mb['width'],
                  pulse_duty_a=ma['width'] / n, pulse_duty_b=mb['width'] / n)
    return result


def evidence_masks(ok, axis):
    """Alternate live rows; split live channels into disjoint contiguous bands."""
    dimension = 0 if axis == 'time' else 1
    live = np.flatnonzero(ok.any(1 if dimension == 0 else 0))
    selector = np.zeros(ok.shape[dimension], bool)
    selector[live[::2] if dimension == 0 else live[:len(live) // 2]] = True
    selector = selector[:, None] if dimension == 0 else selector[None, :]
    return ok & selector, ok & ~selector


def frequency_alignment(cube, ok, mu, cache=None):
    """Veto significant channel/subband phase offsets in the dedispersed cube.

    Weak channels are inconclusive, not misaligned. Search lags only to measure
    disagreement; never shift data or use a searched lag for pass support.
    """
    nc, nb = cube.shape[1:]
    profiles = np.zeros((nc, nb), dtype=float)
    validation = np.zeros((2, nc, nb), dtype=float)
    contributions = np.zeros(nc, dtype=int)
    for t in np.flatnonzero(ok.any(1)):
        g = ok[t]
        contribution = cube[t, g].astype(float) - mu[t, g, None]
        profiles[g] += contribution
        # Alternate the *live* contributions separately for every channel.
        half = contributions[g] % 2
        channels = np.flatnonzero(g)
        validation[half, channels] += contribution
        contributions[g] += 1
    live = np.flatnonzero(ok.any(0))
    return profile_phase_alignment(profiles, live, 'channel', 'subband',
        'dedispersed_channel_and_subband_phase', PASS_LIMITS['frequency_groups'],
        PASS_LIMITS['min_channel_pulse_z'], validation, cache)


def time_alignment(cube, ok, mu, cache=None):
    """Check individual subints and contiguous time groups without rephasing."""
    nt, _, nb = cube.shape
    profiles = np.zeros((nt, nb), dtype=float)
    validation = np.zeros((2, nt, nb), dtype=float)
    live = np.flatnonzero(ok.any(1))
    for t in live:
        g = ok[t]
        profiles[t] = (cube[t, g].astype(float) - mu[t, g, None]).sum(0)
        channels = np.flatnonzero(g)
        for half in (0, 1):
            selected = channels[half::2]
            validation[half, t] = (cube[t, selected].astype(float) -
                                    mu[t, selected, None]).sum(0)
    result = profile_phase_alignment(profiles, live, 'subint', 'time_group',
        'subint_and_contiguous_time_group_phase', PASS_LIMITS['time_groups'],
        PASS_LIMITS['min_subint_pulse_z'], validation, cache)
    # One live row retains frequency verification; time recurrence is undefined.
    result['applicable'] = bool(len(live) > 1)
    return result


def confirm_local_phase_offset(halves, model):
    """Confirm a veto on disjoint contributors, never by fitting noise to itself.

    Searched lags measure disagreement only. Both independently trained models
    must disagree with the reference and support each other at fixed phase.
    This confirmation cannot add positive evidence to the observation's score.
    """
    result = dict(confirmed=False, reason='independent_local_support_unavailable')
    if halves is None:
        return result
    models = [pulse_model(profile) for profile in halves]
    if any(local is None for local in models):
        return result
    # These exact two models were just trained on the same held-out halves.
    evidence = crossfit_pulse(*halves, models=models)
    # Keep this compact and JSON-safe; these measurements are diagnostics only.
    result['evidence'] = {key: float(value) if value is not None and np.isfinite(value)
                          else None for key, value in evidence.items()
                          if key in ('z_pulse', 'z_a_to_b', 'z_b_to_a',
                                     'pulse_phase_gap', 'pulse_phase_tolerance')}
    # The full-data candidate has already passed min_z. Confirmation uses the
    # existing bidirectional >=4 requirement, not >=8 on each half-sized sample.
    if pulse_evidence_reasons(evidence):
        result['reason'] = 'independent_local_support_weak'
        return result
    nb = len(halves[0])
    offsets = []
    for local in models:
        lag = int(np.argmax(ccf(local['template'], model['template'])))
        gap = min(lag, nb - lag) / nb
        tolerance = pulse_phase_tolerance(nb, local['width'], model['width'])
        offsets.append(dict(phase_gap=gap, phase_tolerance=tolerance))
    result['offsets'] = offsets
    result['confirmed'] = all(item['phase_gap'] > item['phase_tolerance'] for item in offsets)
    result['reason'] = ('independently_confirmed_offset' if result['confirmed']
                        else 'independent_local_phase_not_displaced')
    return result


def profile_phase_alignment(profiles, live, individual, grouped, method, ngroups, min_z,
                            validation_profiles=None, cache=None):
    """Measure offsets, vetoing only those confirmed by disjoint contributors."""
    nb = profiles.shape[-1]
    def model_for(profile):
        if cache is None:
            return pulse_model(profile)
        # Only model training is shared. Each trial still measures its own
        # response, reference offset and disjoint-contributor confirmation.
        return cache.get(('phase_model', profile.dtype.str, profile.shape,
                          profile.tobytes()), lambda: pulse_model(profile))

    model = model_for(profiles[live].sum(0)) if live.size else None
    result = dict(method=method,
                  available=bool(live.size >= 2 and model is not None),
                  significant_profiles=0, inconclusive_profiles=0, mismatches=[],
                  unconfirmed_offsets=[], phase_validation='disjoint_contributor_crossfit')
    result['live_channels' if individual == 'channel' else 'live_subints'] = int(live.size)
    result['tested_profiles'] = 0
    if not result['available']:
        return result
    groups = np.array_split(live, min(len(live), ngroups))
    regions = [(individual, np.array([i])) for i in live]
    regions += [(grouped, group) for group in groups if len(group) > 1]
    for kind, indices in regions:
        result['tested_profiles'] += 1
        profile = profiles[indices].sum(0)
        local = model_for(profile)
        strength = fixed_response(profile, local) if local is not None else np.nan
        if (local is None or not np.isfinite(strength) or
                local['training_strength'] < min_z or strength < min_z):
            result['inconclusive_profiles'] += 1
            continue
        result['significant_profiles'] += 1
        lag = int(np.argmax(ccf(local['template'], model['template'])))
        gap = min(lag, nb - lag) / nb
        tolerance = pulse_phase_tolerance(nb, local['width'], model['width'])
        if gap > tolerance:
            mismatch = dict(kind=kind,
                phase_gap=gap, phase_tolerance=tolerance,
                pulse_strength=local['training_strength'])
            mismatch['channel_indices' if individual == 'channel' else 'subint_indices'] = indices.tolist()
            halves = (validation_profiles[:, indices].sum(1)
                      if validation_profiles is not None else None)
            confirmation = confirm_local_phase_offset(halves, model)
            mismatch['confirmation'] = confirmation
            if confirmation['confirmed']:
                result['mismatches'].append(mismatch)
            else:
                result['unconfirmed_offsets'].append(mismatch)
                result['significant_profiles'] -= 1
                result['inconclusive_profiles'] += 1
    return result


def verify(cube, good, mu, sd, off, std_t=None, std_frac=0.1, cache=None):
    """Require recurrence, frequency support and local time/frequency alignment.

    Multi-row observations must satisfy both time and frequency evidence.
    off gates availability; each half's model fits its own pulse/background support.
    """
    empty = crossfit_pulse(None, None, std_t, std_frac)
    empty.update(evidence_axis=None, evidence_scope=None, evidence_subint=None, evidence={})
    if sd is None or mu is None or off is None:
        return empty
    ok = good & np.isfinite(sd) & (sd > 0) & np.isfinite(mu)
    if ok.sum() < 2:
        return empty

    def profile(mask):
        if not mask.any():
            return None
        # Only a reference standard requests these same halves again (wings).
        # Avoid filling the feature cache with one-use projections otherwise.
        return raw_profile(cube, mask, mu, cache if std_t is not None else None)

    def candidate(axis):
        halves = evidence_masks(ok, axis)
        q = crossfit_pulse(*(profile(h) for h in halves), std_t, std_frac)
        q.update(evidence_axis=axis, evidence_scope='observation', evidence_subint=None)
        return q

    evidence = {axis: candidate(axis) for axis in ('time', 'frequency')}
    axis = 'time' if np.count_nonzero(ok.any(1)) > 1 else 'frequency'
    selected = evidence[axis].copy()
    selected['evidence'] = evidence
    selected['frequency_alignment'] = frequency_alignment(cube, ok, mu, cache)
    selected['time_alignment'] = time_alignment(cube, ok, mu, cache)
    quality_off = off.copy()
    if std_t is not None and not pulse_evidence_reasons(selected):
        # A narrower external standard must not count real, repeatable wings
        # as residual RFI. Only exclude wings independently supported in both
        # evidence halves; arbitrary structures in just one half remain noise.
        observed = [pulse_model(profile(h)) for h in evidence_masks(ok, axis)]
        if all(model is not None and model['training_strength'] >= 6 for model in observed):
            wings = observed[0]['support'] & observed[1]['support']
            candidate_off = quality_off & ~dilate(wings, max(1, cube.shape[-1] // 50))
            if candidate_off.sum() >= minimum_background(cube.shape[-1]):
                quality_off = candidate_off
    selected['weighted_quality'] = weighted_quality(cube, ok, mu, sd, quality_off, cache)
    # JSON must never contain NaN, including nested route diagnostics.
    return json_safe(selected)


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def coherence(cube, off, mu, sd, valid):
    """Per subint: variance C of the whitened off-pulse band sum (C = 1 for
    independent radiometer noise; > 1 for RFI correlated across channels)
    and its largest excursion in units of its own sigma."""
    nt = cube.shape[0]
    C, P = np.full(nt, np.nan), np.full(nt, np.nan)
    for t in range(nt):
        g = valid[t]
        n = int(g.sum())
        if n < 8:
            continue
        y = ((cube[t][g][:, off] - mu[t, g, None]) / sd[t, g, None]).sum(0) / np.sqrt(n)
        y -= y.mean()
        C[t] = (y * y).mean()
        P[t] = np.abs(y).max() / np.sqrt(C[t]) if C[t] > 0 else np.nan
    return C, P


def snr_select(cube, good, mu, sd, tmpl, z_margin, ngroups=64):
    """S/N-optimal band selection (not RFI): drop groups of adjacent channels
    whose inclusion lowers the S/N of the frequency-scrunched profile.

    PSRCHIVE adds channels in raw units, so with 0/1 weights the S/N of a set
    is S/sqrt(V), S = sum of pulse amplitudes s_g (template fit), V = sum of
    noise variances v_g.  A group is kept when its optimistic amplitude
    s_g + z_margin*sigma(s_g) still raises S/sqrt(V); it is dropped only when
    it lowers the S/N with confidence, so faint but clean channels are kept
    unless the pulsar is bright enough to show that they only add noise.
    Uses up to 30 simultaneous inclusion updates, stopping early at a fixed point.
    This is a heuristic, not a search over all possible channel subsets.
    Returns (dropped channels, report)."""
    nt, nc, nb = cube.shape
    Tp = tmpl - tmpl.mean()
    tn2 = float((Tp * Tp).sum())
    drop = np.zeros(nc, bool)
    if tn2 <= 0:
        return drop, None
    R, V = np.zeros((nc, nb)), np.zeros(nc)
    for t in range(nt):
        g = good[t] & np.isfinite(sd[t]) & (sd[t] > 0)
        if g.any():
            R[g] += cube[t][g] - mu[t, g, None]
            V[g] += sd[t, g] ** 2
    idx = np.flatnonzero(V > 0)
    if len(idx) < 4:
        return drop, None
    size = max(1, int(np.ceil(len(idx) / ngroups)))
    groups = [idx[i:i + size] for i in range(0, len(idx), size)]
    amplitudes = []
    for gr in groups:
        profile = R[gr].sum(0)
        amplitudes.append((profile - profile.mean()) @ Tp / tn2)
    s = np.array(amplitudes)
    v = np.array([V[gr].sum() for gr in groups])
    sig = np.sqrt(v / tn2)
    keep = np.ones(len(groups), bool)
    snr0 = s.sum() / np.sqrt(v.sum() / tn2)
    for _ in range(30):
        S, W = s[keep].sum(), v[keep].sum()
        if S <= 0:
            break
        S_wo = S - np.where(keep, s, 0.0)               # the set without group g
        W_wo = W - np.where(keep, v, 0.0)
        with np.errstate(divide='ignore', invalid='ignore'):
            gain = (S_wo + s + z_margin * sig) / np.sqrt(W_wo + v) - S_wo / np.sqrt(W_wo)
        new = np.where(W_wo > 0, gain > 0, True)
        if np.array_equal(new, keep) or not new.any():
            break
        keep = new
    for gr, k in zip(groups, keep):
        if not k:
            drop[gr] = True
    snr1 = s[keep].sum() / np.sqrt(v[keep].sum() / tn2)
    return drop, dict(groups=len(groups), channels_per_group=size, dropped_groups=int((~keep).sum()),
                      snr_template_before=round(float(snr0), 2), snr_template_after=round(float(snr1), 2))


class _DetectionCache:
    """Bounded, observation-local reuse of deterministic feature calculations.

    Keys contain exact input bytes, not rounded values or hashes. Cached arrays
    are read-only to callers; feature dictionaries are copied before updating.
    """
    def __init__(self, max_bytes=16 * 1024 * 1024):
        self.max_bytes = max_bytes
        self.entries = {}
        self.nbytes = 0

    def get(self, key, compute):
        if key in self.entries:
            value = self.entries[key][0]
        else:
            value = compute()
            arrays = value.values() if isinstance(value, dict) else (value,)
            size = sum(v.nbytes if isinstance(v, np.ndarray) else sys.getsizeof(v)
                       for v in arrays) + sum(
                len(k) for k in key if isinstance(k, bytes))
            if size <= self.max_bytes:
                while self.entries and self.nbytes + size > self.max_bytes:
                    oldest = next(iter(self.entries))
                    self.nbytes -= self.entries.pop(oldest)[1]
                self.entries[key] = (value, size)
                self.nbytes += size
        return value.copy() if isinstance(value, dict) else value


def cgroup_memory_available(root=Path('/sys/fs/cgroup'), membership=Path('/proc/self/cgroup')):
    """Return readable cgroup v1/v2 memory headroom, including parent limits.

    MemAvailable describes the host and can exceed a container/job allocation.
    Probe both the process's subgroup and namespace-root layouts.
    """
    layouts = []
    try:
        for line in membership.read_text().splitlines():
            fields = line.split(':', 2)
            if len(fields) != 3:
                continue
            _, controllers, relative = fields
            parts = Path(relative.lstrip('/')).parts
            if '..' in parts:
                continue
            if not controllers:
                layouts.append((root, parts, 'memory.max', 'memory.current'))
            elif 'memory' in controllers.split(','):
                layouts.append((root / 'memory', parts, 'memory.limit_in_bytes', 'memory.usage_in_bytes'))
    except OSError:
        pass
    layouts.extend(((root, (), 'memory.max', 'memory.current'),
                    (root / 'memory', (), 'memory.limit_in_bytes', 'memory.usage_in_bytes'),
                    (root, (), 'memory.limit_in_bytes', 'memory.usage_in_bytes')))
    available = None
    visited = set()
    for base, parts, limit_name, usage_name in layouts:
        directory = base.joinpath(*parts)
        while True:
            key = (directory, limit_name)
            if key not in visited:
                visited.add(key)
                try:
                    limit = int((directory / limit_name).read_text().strip())
                    used = int((directory / usage_name).read_text().strip())
                except (OSError, ValueError):
                    pass  # Missing controller or v2's unlimited value 'max'.
                else:
                    if limit >= 0 and used >= 0:
                        remaining = max(0, limit - used)
                        available = remaining if available is None else min(available, remaining)
            if directory == base:
                break
            directory = directory.parent
    return available


def detection_cache_bytes(cube, jobs=1):
    """Fit several feature maps, capped by per-worker available memory and 128 MiB."""
    mib = 1024 * 1024
    feature_bytes = math.prod(cube.shape[:2]) * 4 * np.dtype(float).itemsize
    wanted = max(16 * mib, 4 * feature_bytes + cube.shape[-1] * 64)
    try:
        with open('/proc/meminfo') as stream:
            available = next(int(line.split()[1]) * 1024 for line in stream
                             if line.startswith('MemAvailable'))
    except (OSError, StopIteration):
        available = 4_000_000_000
    constrained = cgroup_memory_available()
    if constrained is not None:
        available = min(available, constrained)
    limit = max(16 * mib, min(128 * mib, available // (32 * max(1, jobs))))
    return min(wanted, limit)


def physical_rfi(raw, dispersed, code, freqs, dm, periods, durations):
    """Conservative zero-DM veto on folded data; never infer an unaliased period.

    raw is BEFORE dedispersion, dispersed is at the source DM. Only positively
    supported cells are flagged. Engineering limits are deliberately independent
    of both the auto search and the pulse-verification thresholds.
    """
    nt, nc, nb = raw.shape
    mask = np.zeros((nt, nc), bool)
    phases = np.full(nt, np.nan)
    summary = dict(method='pre_dedispersion_zero_dm', cells=0, drifting_rows=[],
                   temporal_caveat='Folded subintegrations cannot recover or uniquely identify an interfering period.',
                   limits=dict(cell_z=6.0, integrated_z=8.0, zero_dm_advantage=1.5,
                               min_channels=8, min_channel_fraction=0.25, min_band_fraction=0.5,
                               max_width_fraction=1 / 16, min_delay_widths=4.,
                               min_circular_spread_widths=1.5))
    freqs, periods = np.asarray(freqs), np.asarray(periods)
    if (nc < 8 or nb < 32 or not np.isfinite(dm) or dm == 0 or
            not np.isfinite(freqs).all() or (freqs <= 0).any() or
            not np.isfinite(periods).all() or (periods <= 0).any()):
        summary['skipped'] = 'insufficient channels, phase resolution or valid dispersion metadata'
        return mask, summary
    band = float(np.ptp(freqs))
    if band <= 0:
        summary['skipped'] = 'no frequency span'
        return mask, summary
    # Cold-plasma group delay in seconds (MHz frequencies). A common reference
    # delay is immaterial to alignment, including for negative bandwidths.
    delay = 4148.808 * dm * (freqs ** -2 - np.max(freqs) ** -2)
    for t in range(nt):
        valid = (code[t] == GOOD) & np.isfinite(raw[t]).all(1) & np.isfinite(dispersed[t]).all(1)
        if valid.sum() < 8:
            continue
        x, y = raw[t, valid].astype(float), dispersed[t, valid].astype(float)
        x -= np.median(x, axis=1, keepdims=True)
        y -= np.median(y, axis=1, keepdims=True)
        # Estimate the two noise scales separately: fractional dedispersion can
        # alter the sampled high-frequency noise. Never divide by zero.
        sx = 1.4826 * np.median(np.abs(x), axis=1)
        sy = 1.4826 * np.median(np.abs(y), axis=1)
        usable = (sx > 0) & (sy > 0) & np.isfinite(sx) & np.isfinite(sy)
        indices = np.flatnonzero(valid)[usable]
        if len(indices) < 8:
            continue
        x, y = x[usable] / sx[usable, None], y[usable] / sy[usable, None]
        for width in (1, 2, 4, 8, 16):
            if width > nb // 32:
                break
            xx = sum(np.roll(x, j, axis=1) for j in range(width)) / np.sqrt(width)
            yy = sum(np.roll(y, j, axis=1) for j in range(width)) / np.sqrt(width)
            stack = xx.sum(0) / np.sqrt(len(indices))
            peak = int(np.argmax(stack))
            if stack[peak] < 8 or stack[peak] < 1.5 * np.max(yy.sum(0) / np.sqrt(len(indices))):
                continue
            # Very broad profiles / baselines provide no resolvable zero-DM test.
            half_width = np.count_nonzero(stack > stack[peak] / 2)
            if half_width > nb / 16:
                continue
            support = indices[xx[:, peak] >= 6]
            if len(support) < max(8, math.ceil(0.25 * len(indices))):
                continue
            if np.ptp(freqs[support]) < 0.5 * band:
                continue
            shift = delay[support] / periods[t] * nb
            # Require resolvable dispersion AND reject modulo-period coincidences:
            # some large delays still align at the folding period's harmonics.
            concentration = abs(np.mean(np.exp(2j * np.pi * shift / nb)))
            circular_spread = nb / (2 * np.pi) * np.sqrt(-2 * np.log(max(1e-15, min(1.0, concentration))))
            resolved_width = max(width, half_width / 2)
            if np.ptp(shift) < 4 * resolved_width or circular_spread < 1.5 * resolved_width:
                continue
            mask[t, support] = True
            if not np.isfinite(phases[t]):
                phases[t] = peak
    # A phase ramp in the zero-DM events supports a non-fold-synchronous source.
    # It is corroboration ONLY: intrinsic drifting subpulses must not be vetoed
    # from their time behaviour alone. Irregular durations use actual centres.
    rows = np.flatnonzero(np.isfinite(phases))
    if len(rows) >= 3:
        centres = np.cumsum(durations) - np.asarray(durations) / 2
        phase = np.unwrap(phases[rows] * 2 * np.pi / nb) * nb / (2 * np.pi)
        times = centres[rows] - centres[rows[0]]
        if np.ptp(times) > 0:
            slope, intercept = np.polyfit(times, phase, 1)
            if abs(slope * np.ptp(times)) >= 3 and np.max(np.abs(phase - (slope * times + intercept))) <= 1.5:
                summary['drifting_rows'] = rows.tolist()
                summary['apparent_drift_bins_per_second'] = float(slope)
    summary['cells'] = int(mask.sum())
    return mask, summary


def offpulse_structured_cells(cube, good, off, sigma_threshold=5., cache=None):
    """Conservative local RFI corroboration, never a global whiteness-only zap.

    Both off-pulse correlation/low-frequency energy and an outlying RMS within
    that row are required. Entire common-mode patterns are left for review.
    The tested phase pairs are strictly off-pulse; no circular gap bridging.
    """
    pairs = off[1:] & off[:-1]
    hit = np.zeros(good.shape, bool)
    if pairs.sum() < 32 or good.shape[1] < 8:
        return hit
    for t in np.flatnonzero(good.any(1)):
        idx = np.flatnonzero(good[t])
        if len(idx) < 8:
            continue
        def features():
            x = cube[t, idx].astype(float)
            x -= np.median(x[:, off], axis=1)[:, None]
            sd = np.std(x[:, off], axis=1)
            positive = np.isfinite(sd) & (sd > 0)
            if positive.sum() < 8:
                return dict(sd=sd, positive=positive, logsd=None, rho=None)
            rho = np.mean(x[:, 1:][:, pairs]*x[:, :-1][:, pairs], axis=1) / np.maximum(sd**2, 1e-30)
            return dict(sd=sd, positive=positive,
                        logsd=np.log(np.maximum(sd, 1e-30)), rho=rho)
        f = (features() if cache is None else cache.get(
            ('structure_row', int(t), off.tobytes(), good[t].tobytes()), features))
        sd, positive, logsd, rho = (f[k] for k in ('sd', 'positive', 'logsd', 'rho'))
        if positive.sum() < 8:
            continue
        med = np.median(logsd[positive])
        scatter = max(1.4826*np.median(np.abs(logsd[positive]-med)),
                      1./math.sqrt(2*int(off.sum())))
        # A broad positive gain change, scintillation or coloured common noise
        # without a relative outlier does not satisfy this conjunction.
        local = positive & (logsd-med > max(sigma_threshold, 5.)*scatter)
        local &= rho > max(.35, 5./math.sqrt(int(pairs.sum())))
        local &= sd > 1.5*np.exp(med)
        hit[t, idx[local]] = True
    return hit

def detection_offpulse_context(cube, code, info, a):
    """Freeze a detection-only background window on the original input mask.

    Does not replace verification windows, scores, thresholds or verdicts.
    """
    good = code == GOOD
    if not good.any():
        return np.zeros(0, dtype=bool)
    profile = whitened_profile(cube, good)
    model = pulse_model(profile, info.get('template'), a.std_frac)
    if model is None or model['training_strength'] < 6:
        return np.zeros(0, dtype=bool)
    off = (phase_ranges(a.offpulse, cube.shape[-1]) if a.offpulse else
           ~dilate(model['support'], max(1, cube.shape[-1] // 100)))
    return off if off.sum() >= max(32, minimum_background(len(off))) else np.zeros(0, dtype=bool)


def detect(cube, code, info, a, cache=None):
    """Iterated channel / subint / cell RFI tests.  Returns (codes, diagnostics)."""
    nt, nc, nb = cube.shape
    elig = code == GOOD
    # Same original input for all strictness trials; never train on a trial's mask.
    context_key = ('offpulse_structure_context',)
    fixed_off = (detection_offpulse_context(cube, code, info, a) if cache is None else
                 cache.get(context_key, lambda: detection_offpulse_context(cube, code, info, a)))
    chan, sub, cell = np.zeros(nc, bool), np.zeros(nt, bool), np.zeros((nt, nc), bool)
    tests = {}

    def good_now():
        return elig & ~chan[None, :] & ~sub[:, None] & ~cell

    def mark(kind, name, hit):
        before = good_now().sum()
        {'chan': chan, 'sub': sub, 'cell': cell}[kind][...] |= hit
        n = int(before - good_now().sum())
        if n:
            tests[name] = tests.get(name, 0) + n

    physical_hit = np.zeros_like(cell)
    if not getattr(a, 'no_physical_rfi', False) and 'physical_rfi_mask' in info:
        hit = info['physical_rfi_mask'] & elig
        physical_hit = hit
        drifting = np.zeros_like(hit)
        drifting[info['physical_rfi']['drifting_rows']] = hit[info['physical_rfi']['drifting_rows']]
        mark('cell', 'cell:nonfolding_zero_dm', drifting)
        mark('cell', 'cell:zero_dm', hit & ~drifting)

    fwin = odd(a.fwin)
    twin = odd(max(3, a.twin_sec / info['tsub']))
    dur_corr = 0.5 * np.log(info['durations'] / info['tsub'])[:, None]   # sigma ~ T^-1/2
    if 'single_pol' in info:               # one polarisation: sigma/mu x sqrt(2)
        dur_corr = dur_corr - 0.5 * np.log(2.0) * info['single_pol']
    off = feats = detected = rad_ok = R0 = tmpl = None
    stale = True
    hist, cs, ss = [], {}, {}
    for it in range(a.max_iter):
        good = good_now()
        n_start = int(good.sum())
        if not n_start:
            break
        # -- pulse window, template and per-profile features ---------------
        if cache is not None and feats is None:
            # All auto trials start with the same cube and eligibility mask.
            prof = cache.get(('initial_profile',), lambda: whitened_profile(cube, good))
        else:
            prof = whitened_profile(cube, good, *((feats['mu'], feats['sd']) if feats else (None, None)))
        std_t = None
        seen = False                       # pulse seen in the data itself
        if a.offpulse:
            new_off = phase_ranges(a.offpulse, nb)
            detected = None
            if info.get('template') is not None:
                std_t = np.roll(info['template'], align(info['template'], prof))
        elif info.get('template') is not None:
            new_off, detected, std_t = template_offpulse(info['template'], prof, a.std_frac)
            _, seen = find_offpulse(prof)
        else:
            new_off, detected = find_offpulse(prof)
            seen = detected
        if feats is None or not np.array_equal(new_off, off):
            off = new_off
            if off.sum() < minimum_background(nb):
                raise ValueError('insufficient off-pulse bins for this phase resolution')
            feats = (cell_features(cube, off) if cache is None else
                     cache.get(('cell', off.tobytes()), lambda: cell_features(cube, off)))
            stale = True
        noff = int(off.sum())
        on = ~off
        # Template of the consistency tests: the data's own on-pulse profile when
        # the pulse is seen (same backend, no shape mismatch), else the standard.
        t = np.where(off, 0.0, prof - nanmed(prof[off]))
        tmpl = t / t.max() if (seen and t.max() > 0) else std_t
        if a.template_tests and stale:
            def template_features():
                return cell_template_features(cube, feats['mu'], feats['sd'], tmpl, on,
                                              a.tmpl_eps, noff)
            features = (template_features() if cache is None else cache.get(
                ('template', off.tobytes(), None if tmpl is None else tmpl.tobytes(),
                 a.tmpl_eps), template_features))
            feats.update(features)
        stale = False
        mu, sd = feats['mu'], feats['sd']
        ok = np.isfinite(sd) & (sd > 0) & np.isfinite(mu)
        with np.errstate(divide='ignore', invalid='ignore'):
            if rad_ok is None:     # raw power baseline preserved -> sigma/mu is gain free
                v = good & ok
                rad_ok = bool(v.any() and np.mean(mu[v] > 0) > 0.99 and nanmed((mu / sd)[v]) > 10)
            F = {'rad': (np.log(sd / mu) if rad_ok else np.log(sd)) + dur_corr,
                 'peak': feats['peak'], 'fft': feats['fft']}
            if rad_ok:
                F['power'] = np.log(mu)
            if a.template_tests:
                F.update({k: feats[k] for k in TEMPLATE_TESTS})
        F = {k: np.where(ok, v, np.nan) for k, v in F.items()}
        rpre = float(np.exp(nanmed(F['rad'][good]))) if rad_ok else 1.0
        # noise floors of the robust scales (white-noise sampling errors)
        floors = {'rad': 1 / np.sqrt(2 * (noff - 1)), 'power': rpre / np.sqrt(noff),
                  'peak': 1.0, 'fft': 1.0, **{k: 1.0 for k in TEMPLATE_TESTS}}
        # mvRfi-inspired quiet-ensemble noise reference. Raw-power data use
        # gain-free RMS/mean; baseline-removed data retain their smooth bandpass.
        noise_map = F['rad']
        if not rad_ok:
            bandpass = nanmed(np.where(good & ok, noise_map, np.nan), 0)
            noise_map = noise_map - runmed(bandpass, fwin)[None, :]
        for kind, axis, threshold in (('chan', 0, a.chan_sigma), ('sub', 1, a.sub_sigma)):
            if kind == 'sub' and nt < a.min_nsub:
                continue
            valid = good_now() & ok
            count = valid.sum(axis)
            values = nanmed(np.where(valid, noise_map, np.nan), axis)
            present = count > 0
            if np.count_nonzero(present) < 4:
                continue
            sampling = floors['rad'] / np.sqrt(max(1, float(np.median(count[present]))))
            reference = quiet_reference(values[present], sampling)
            limit = max(np.log(a.rad_max), threshold * sampling)
            mark(kind, f'{kind}:quiet_noise_reference', present & (values - reference > limit))
        good = good_now()
        pmin = np.log(1 + a.power_tol)
        if a.template_tests:      # tests of the time- / band-integrated profiles
            Yc, Ys, nf = integrate(cube, good & ok, mu, sd)
            tc = profile_tests(Yc, tmpl, on, a.tmpl_eps, noff)
            ts = profile_tests(Ys, tmpl, on, a.tmpl_eps, noff)
            for k in TEMPLATE_TESTS:
                tc[k][nf == 0] = np.nan
                ts[k][~np.isfinite(Ys).all(1)] = np.nan

        # Correlation alone is not RFI: require an independently high local RMS.
        if fixed_off.size:
            structure = offpulse_structured_cells(cube, good_now() & ok, fixed_off, a.cell_sigma, cache)
            mark('cell', 'cell:offpulse_structure', structure)
            good = good_now()

        # -- channel tier: persistent narrow-band RFI ------------------------
        G = np.where(good & ok, 1.0, np.nan)
        live = (good & ok).any(0)
        if not live.any():
            break
        n_t = max(1.0, float(np.median((good & ok).sum(0)[live])))
        for k, Fk in F.items():
            extra = True
            if k in TEMPLATE_TESTS:            # integrated channel profile vs pulse template
                s = tc[k]
                d = s - runmed(s, fwin)        # smooth profile evolution is not RFI
                z = robust_z(d, 1.0, 0.0)
                with np.errstate(invalid='ignore'):   # significant in absolute terms AND
                    # relative to the other channels: a weaker pulse (scintillation
                    # minimum) or a common template mismatch is not RFI
                    mark('chan', f'chan:{k}', live & (z > a.chan_sigma) & (s > a.chan_sigma))
                cs[k] = (s, z)
                continue
            s = nanmed(Fk * G, 0)
            fl = floors[k] * (1.2533 if k in ('peak', 'fft') else 1.0) / np.sqrt(n_t)
            if k == 'rad' and rad_ok:          # flat in frequency: global reference
                p25 = np.nanpercentile(s[live], 25)
                core = live & (np.abs(s - p25) < np.log(a.rad_max))
                R0 = float(nanmed(s[core]))
                z = (s - R0) / max(float(mad_sigma(s[core])), fl)
                mark('chan', 'chan:rad_limit', live & (np.abs(s - R0) > np.log(a.rad_max)))
            elif k in ('rad', 'power'):        # bandpass shaped: detrend in frequency
                d = s - runmed(s, fwin)
                z = robust_z(d, fl, 0.0)
                if k == 'power':
                    extra = d > pmin
            else:
                z = robust_z(s, fl)
            with np.errstate(invalid='ignore'):
                hit = (np.abs(z) if TWO_SIDED[k] else z) > a.chan_sigma
                mark('chan', f'chan:{k}', live & hit & extra)
            cs[k] = (s, z)
        if a.iqrm_sigma > 0 and not rad_ok:    # IQRM on log sigma (Morello+2022)
            y = cs['rad'][0]
            y = np.fmax(y, runmed(y, fwin))        # low outliers must not cast votes
            mark('chan', 'chan:iqrm', live & iqrm(y, a.iqrm_radius * live.sum(), a.iqrm_sigma))

        # -- subint tier: broadband RFI --------------------------------------
        # A subint costs a lot of signal, so besides significance (z) the RFI
        # must also cost S/N: noise variance x2 (equal-weight sum loses S/N
        # when a member's variance exceeds ~2x the others').
        if nt >= a.min_nsub:
            good = good_now() & ok
            G = np.where(good, 1.0, np.nan)
            rows = good.any(1)
            n_c = max(1.0, float(np.median(good.sum(1)[rows]))) if rows.any() else 1.0
            for k, Fk in F.items():
                if k in TEMPLATE_TESTS:        # band-integrated subint profile vs template
                    cm = ts[k]
                    d = cm - runmed(cm, twin)
                    z = robust_z(d, 1.0, 0.0)
                    ss[k] = (cm, z)
                    with np.errstate(invalid='ignore'):   # absolute AND relative (nulling)
                        mark('sub', f'sub:{k}', rows & (z > a.sub_sigma) & (cm > a.sub_sigma))
                    continue
                cm = nanmed((Fk - nanmed(Fk * G, 0)[None, :]) * G, 1)   # common mode
                d = cm - runmed(cm, twin)
                fl = floors[k] * (1.2533 if k in ('peak', 'fft') else 1.0) / np.sqrt(n_c)
                z = robust_z(d, fl, 0.0)
                ss[k] = (cm, z)
                if k not in ('rad', 'power'):  # spikes/periodicity: impact via coherence
                    continue
                lim = np.log(a.rad_max) if k == 'rad' else np.log(a.sub_power_max)
                with np.errstate(invalid='ignore'):
                    hit = ((np.abs(z) if TWO_SIDED[k] else z) > a.sub_sigma) & (np.abs(d) > lim)
                mark('sub', f'sub:{k}', rows & hit)
            C, _ = coherence(cube, off, mu, sd, good_now() & ok)
            with np.errstate(invalid='ignore', divide='ignore'):
                zc = robust_z(np.log(C), np.sqrt(2.0 / (noff - 1)))
                if a.var_ratio > 0:           # S/N rule (estimate error ~ sqrt(2/noff))
                    hit = C > a.var_ratio * nanmed(C)
                else:                         # pure significance test
                    hit = zc > a.sub_sigma
                mark('sub', 'sub:coherence', hit)
            ss['coherence'] = (C, zc)

        # -- cell tier: local RFI, 2-D double running median + SumThreshold --
        good = good_now() & ok
        G = np.where(good, 1.0, np.nan)
        for k, Fk in F.items():
            E = Fk * G
            if nt >= a.min_nsub:
                E = E - runmed(E, twin, axis=0)      # remove each channel's level / drift
            # remove each subint's common mode: whole band for the gain-free
            # statistics, a 4x wider running median for power (bandpass changes)
            E = E - runmed(E, nc if k != 'power' else 4 * fwin + 1, axis=1)
            z = robust_z(E, floors[k])
            hit = np.zeros((nt, nc), bool)
            for sign in ((1, -1) if TWO_SIDED[k] else (1,)):
                for ax in (0, 1):
                    hit |= sumthreshold(sign * z, a.cell_sigma, ax, a.st_levels, a.st_rho)
            with np.errstate(invalid='ignore'):
                if k == 'power':           # a power excess must also matter physically
                    hit &= E > pmin
                if k == 'rad' and rad_ok:
                    hit |= np.abs(Fk - R0) > np.log(a.rad_max)
                if k in TEMPLATE_TESTS:    # also above the white-noise null in absolute terms
                    hit &= Fk > a.cell_sigma / 2
            mark('cell', f'cell:{k}', hit & good)

        # -- bandwagon promotion --------------------------------------------
        for kind, ax, frac in (('chan', 0, a.chan_frac), ('sub', 1, a.sub_frac)):
            # A physical zero-DM detection only authorises its supported cells;
            # do not promote the other cells solely because of this new veto.
            base = elig & ~physical_hit & ~chan[None, :] & ~sub[:, None]
            n = base.sum(ax)
            mark(kind, f'promote:{kind}', (n > 0) & ((base & cell).sum(ax) >= frac * n))
        n_end = int(good_now().sum())
        hist.append({'iteration': it + 1, 'offpulse_bins': noff, 'good_cells_start': n_start,
                     'good_cells_end': n_end})
        if n_end == n_start:
            break
    out = code.copy()
    out[elig & chan[None, :]] = CHAN
    out[(out == GOOD) & sub[:, None]] = SUB
    out[(out == GOOD) & cell] = CELL
    sel = None
    if a.snr_select and feats is not None and tmpl is not None:
        drop, sel = snr_select(cube, out == GOOD, feats['mu'], feats['sd'], tmpl,
                               a.snr_margin, a.snr_groups)
        out[(out == GOOD) & drop[None, :]] = LOWSN
        if drop.any():
            tests['snr:band'] = int((out == LOWSN).sum())
    if feats is None:
        # No eligible cells (e.g. all input weights zero or outside requested band).
        # Preserve invalid/unknown statistics as NaN, never as None/object arrays.
        off = np.ones(nb, dtype=bool)
        feats = {k: np.full((nt, nc), np.nan) for k in ('mu', 'sd')}
        F = {'rad': np.full((nt, nc), np.nan)}
        rad_ok = False
    diag = dict(off=off, detected=detected, rad_ok=rad_ok,
                R0=float(np.exp(R0)) if (rad_ok and R0 is not None) else None,
                tests=tests, iterations=hist, chan_stats=cs, sub_stats=ss,
                mu=feats['mu'], sd=feats['sd'],
                rad_map=F['rad'], fwin=fwin, twin=twin, tmpl=tmpl,
                snr_select=sel)
    return out, diag


def live_profiles(v, chunk=16):
    """(..., nbin) -> True where the profile carries data: finite, not constant
    and not mostly one repeated value (empty or 1-2 bit quantised channels)."""
    out = np.empty(v.shape[:-1], bool)
    for t0 in range(0, v.shape[0], chunk):
        x = v[t0:t0 + chunk]
        med = np.median(x, -1, keepdims=True)
        out[t0:t0 + chunk] = (np.isfinite(x).all(-1) & (x.max(-1) > x.min(-1))
                              & ((x == med).mean(-1) < 0.5))
    return out


def load(path, a):
    """Read archive -> (pscrunched dedispersed Archive, cube, codes, info)."""
    import psrchive
    ar = psrchive.Archive_load(str(path))
    nt, npol, nc, nb = ar.get_nsubint(), ar.get_npol(), ar.get_nchan(), ar.get_nbin()
    if nt == 0 or nc == 0 or nb < 16:
        raise ValueError(f'unsupported shape nsub={nt} nchan={nc} nbin={nb} (need nbin >= 16)')
    state = ar.get_state()
    w = np.array(ar.get_weights(), dtype=float).reshape(nt, nc)
    w_in = w.copy()
    reset = None
    if a.ignore_weights:                   # treat as raw: forget earlier (clfd, mvRfi, paz) masks
        pos = w[np.isfinite(w) & (w > 0)]
        reset = float(np.median(pos)) if pos.size else 1.0
        w[:] = reset
        reset_weights(ar, reset)
    code = np.full((nt, nc), GOOD, np.int8)
    code[~np.isfinite(w) | (w <= 0)] = INPUT
    # dead: constant or non-finite profile in both summed polarisations (AA, BB) or in I;
    # single-pol: only one of AA/BB has data (valid I, but sigma/mu is sqrt(2) higher)
    pols = [0, 1] if (npol >= 2 and state in ('Coherence', 'PPQQ')) else [0]
    data = ar.get_data()
    nlive = np.zeros((nt, nc), int)
    for p in pols:
        v = data[:, p]
        nlive += live_profiles(v)
    del data, v
    single = (nlive == 1) & (len(pols) == 2)
    dead = (nlive == 0) | (single & a.zap_single_pol)
    ar.pscrunch()
    raw_cube = None
    if not getattr(a, 'no_physical_rfi', False) and not ar.get_dedispersed():
        raw_cube = np.array(ar.get_data()[:, 0], dtype=np.float32, copy=True)
    if not ar.get_dedispersed():
        ar.dedisperse()
    cube = np.ascontiguousarray(ar.get_data()[:, 0], dtype=np.float32)
    dead |= ~live_profiles(cube)
    cube[~np.isfinite(cube)] = 0
    code[(code == GOOD) & dead] = DEAD
    i0 = ar.get_Integration(0)
    freqs = np.array([i0.get_centre_frequency(c) for c in range(nc)])
    durations = np.array([ar.get_Integration(t).get_duration() for t in range(nt)], float)
    band = np.zeros(nc, bool)
    if a.keep_chan:
        band |= (np.arange(nc) < a.keep_chan[0]) | (np.arange(nc) > a.keep_chan[1])
    if a.keep_freq:
        band |= (freqs < a.keep_freq[0]) | (freqs > a.keep_freq[1])
    code[(code == GOOD) & band[None, :]] = BAND
    tsub = float(np.median(durations[durations > 0])) if (durations > 0).any() else 1.0
    chan_bw = abs(ar.get_bandwidth()) / nc
    info = dict(source=ar.get_source(), nsub=nt, nchan=nc, npol=npol, nbin=nb, state=state,
                centre_freq_mhz=ar.get_centre_frequency(), bandwidth_mhz=ar.get_bandwidth(),
                dm=ar.get_dispersion_measure(), tsub=tsub, length_s=float(durations.sum()),
                durations=np.where(durations > 0, durations, tsub), freqs=freqs,
                single_pol=single & (code == GOOD), reset_weight=reset, single_pol_cells=int((single & (code == GOOD)).sum()),
                rad_theory=1 / np.sqrt((2 if npol >= 2 else 1) * chan_bw * 1e6 * tsub / nb))
    info['input_weights'] = w_in
    std = find_std(path, ar.get_source()) if a.std == 'auto' else a.std
    info['std_file'] = str(std) if std else None
    info['template'] = load_template(std, nb) if std else None
    if info['template'] is not None:      # legacy report metadata; pulse_model fits verification support
        info['tmpl_width'] = max(2, int((info['template'] > 0.5).sum()) // 2)
    if not getattr(a, 'no_physical_rfi', False):
        # PSRCHIVE restores the correct per-channel reference delays; do not
        # approximate these with integer rolls or assume the input is raw.
        raw_ar = None
        if raw_cube is None:
            raw_ar = ar.clone()
            raw_ar.dededisperse()
            if raw_ar.get_dedispersed():
                raise RuntimeError('cannot restore pre-dedispersion frame for physical RFI checks')
            raw_cube = raw_ar.get_data()[:, 0]
        periods = np.array([ar.get_Integration(t).get_folding_period() for t in range(nt)])
        info['physical_rfi_mask'], info['physical_rfi'] = physical_rfi(
            raw_cube, cube, code, freqs, info['dm'], periods, info['durations'])
        info['physical_rfi']['raw_frame'] = 'restored_by_psrchive' if raw_ar is not None else 'original_input'
        del raw_ar, raw_cube
    return ar, cube, code, info


def find_std(path, source):
    """--std auto: the nearest *.std in the input directory or up to three
    parents (0.std preferred), whose source name matches the archive's."""
    import psrchive

    def norm(n):
        n = (n or '').upper().lstrip('JB')
        return n[:9]
    d = Path(path).resolve().parent
    for _ in range(4):
        cands = sorted(d.glob('*.std'), key=lambda p: (p.name != '0.std', p.name))
        for c in cands:
            try:
                sn = norm(psrchive.Archive_load(str(c)).get_source())[:4]
                if sn and (sn == norm(source)[:4] or sn in str(Path(path).resolve())):
                    return c
            except Exception:
                continue
        d = d.parent
    return None


def ranges(idx):
    """[0,1,2,5,7,8] -> '0-2 5 7-8' (psrsh range syntax)."""
    idx = list(map(int, idx))
    out, i = [], 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        out.append(str(idx[i]) if i == j else f'{idx[i]}-{idx[j]}')
        i = j + 1
    return ' '.join(out)


def split_mask(zap, already_zero):
    """Decompose cells to zap into whole channels, whole subints and the rest."""
    zero = zap | already_zero
    wc = np.flatnonzero(zero.all(0) & zap.any(0))
    ws = np.flatnonzero(zero.all(1) & zap.any(1))
    rest = zap.copy()
    rest[:, wc] = False
    rest[ws, :] = False
    return wc, ws, np.argwhere(rest)


def psh_text(src, wc, ws, cells):
    lines = [f'# rfizap mask for {src}',
             f'# replay: psrsh <this file> -e ar {Path(src).name}']
    if len(wc):
        lines.append('zap chan ' + ranges(wc))
    if len(ws):
        lines.append('zap subint ' + ranges(ws))
    for i in range(0, len(cells), 200):
        lines.append('zap such ' + ' '.join(f'{t},{c}' for t, c in cells[i:i + 200]))
    return '\n'.join(lines) + '\n'


def set_zero(ar, zap):
    for t in np.flatnonzero(zap.any(1)):
        integ = ar.get_Integration(int(t))
        for c in np.flatnonzero(zap[t]):
            integ.set_weight(int(c), 0.0)


def snr_of(ar, zap=None):
    """PSRCHIVE S/N (same estimator as psrstat -c snr) of the fully scrunched profile."""
    b = ar.clone()
    if zap is not None:
        set_zero(b, zap)
    b.fscrunch()
    b.tscrunch()
    p = b.get_Profile(0, 0, 0)
    return float(p.snr()), np.array(p.get_amps(), dtype=float)


def reset_weights(ar, value):
    for t in range(ar.get_nsubint()):
        integ = ar.get_Integration(t)
        for c in range(ar.get_nchan()):
            integ.set_weight(c, value)


def write_archive(src, dst, zap, shape, reset=None, input_weights=None):
    """Update weights, preserving PSRFITS bytes outside DAT_WTS/checksums.

    Other archive formats retain the PSRCHIVE writer. Verify before renaming.
    """
    import psrchive
    from rfizap_fits import is_fits, write_weights
    fits = is_fits(src)
    if fits and input_weights is not None:
        # PSRCHIVE stores weights as float32, including set_weight/reset.
        expect = np.array(input_weights, dtype=np.float32, copy=True)
        if expect.shape != zap.shape:
            raise ValueError('input weight shape does not match the zap mask')
        if reset is not None:
            expect[:] = reset
        expect[zap] = 0.0
    else:
        ar = psrchive.Archive_load(str(src))
        if reset is not None:
            reset_weights(ar, reset)
        set_zero(ar, zap)
        expect = np.array(ar.get_weights())
    tmp = dst.parent / f'.{dst.name}.tmp'
    try:
        if fits:
            write_weights(src, tmp, zap, shape, reset)
        else:
            ar.unload(str(tmp))
        chk = psrchive.Archive_load(str(tmp))
        got = (chk.get_nsubint(), chk.get_npol(), chk.get_nchan(), chk.get_nbin())
        w = np.array(chk.get_weights())
        # some formats (e.g. .st) re-quantise non-zero weights on write
        same = np.array_equal(w == 0, expect == 0) and np.allclose(w, expect, rtol=0.05)
        if got != shape or not same:
            raise RuntimeError(f'verification of {dst} failed')
        del chk
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def images(cube, good, mu, sd, nfreq=128):
    """Cleaned, noise-whitened phase-frequency and phase-time images."""
    nc = cube.shape[1]
    ft, tp, _ = integrate(cube, good, mu, sd)
    nb = cube.shape[2]
    f = max(1, nc // nfreq)
    if f > 1:     # average channel groups for display
        ftg = ft[:nc // f * f].reshape(nc // f, f, nb)
        cnt = np.isfinite(ftg).sum(1)
        ft = np.where(cnt > 0, np.nansum(ftg, 1) / np.sqrt(np.maximum(cnt, 1)), np.nan)
    return ft, tp, f


def image_limits(values):
    """Finite display limits; an empty masked image has a neutral colour range."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return -1.0, 1.0
    lo, hi = np.percentile(finite, [1, 99.5])
    if lo == hi:
        pad = max(abs(float(lo)) * 0.01, 1.0)
        return float(lo - pad), float(hi + pad)
    return float(lo), float(hi)


def plot_layout(fig, rect):
    """Reserve banner/footer space on both old and new Matplotlib releases."""
    get_engine = getattr(fig, 'get_layout_engine', None)
    if callable(get_engine):
        engine = get_engine()
        if engine is not None:
            engine.set(rect=rect)
            return
    # Matplotlib before 3.6 has no public layout-engine API. Disable its
    # constrained layout before applying the long-supported tight-layout rect.
    fig.set_constrained_layout(False)
    left, bottom, width, height = rect
    fig.tight_layout(rect=(left, bottom, left + width, bottom + height))


def save_eps(fig, destination):
    """Atomically publish LaTeX-ready EPS with embedded TrueType fonts."""
    import tempfile
    import matplotlib
    destination = Path(destination)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f'.{destination.name}.', suffix='.tmp',
                                         dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            with matplotlib.rc_context({'ps.fonttype': 42}):
                fig.savefig(stream, format='eps', dpi=150, facecolor='white',
                            transparent=False, metadata={'Creator': 'rfizap'})
        os.chmod(temporary, 0o644)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def plot(destination, title, info, code, diag, prof, snr, ft, tp, fgrp, before, a, verdict=None, score=None):
    """Two rows of transposed paired diagnostics; before/after maps share whitening and colour limits."""
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/rfizap-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    nt, nc = code.shape
    elig = ~np.isin(code, (INPUT, DEAD, BAND))
    modern_layout = callable(getattr(Figure, 'get_layout_engine', None))
    # Choose the layout before creating colorbars: old tight_layout needs
    # colorbars attached through GridSpec, unlike constrained layout.
    fig, ax = plt.subplots(2, 4, figsize=(24, 10), constrained_layout=modern_layout)
    ax = ax.T  # Keep logical before/after indexing; transpose the displayed matrix.
    try:
        R0 = diag['R0']
        if R0 is None or not np.isfinite(R0) or R0 <= 0:
            reference = diag['rad_map'][(code == GOOD) & np.isfinite(diag['rad_map'])]
            if not reference.size:
                reference = diag['rad_map'][elig & np.isfinite(diag['rad_map'])]
            R0 = float(np.exp(nanmed(reference))) if reference.size else 1.0
        rr = np.exp(diag['rad_map']) / R0
        im = ax[0, 0].imshow(np.where(elig, rr, np.nan), origin='lower', aspect='auto',
                             interpolation='nearest', vmin=0.8, vmax=2.0, cmap='magma')
        fig.colorbar(im, ax=ax[0, 0])
        ax[0, 0].set(title='off-pulse sigma/mu / R0 (before RFI excision)' if diag['rad_ok']
                     else 'off-pulse sigma / reference (before RFI excision)', xlabel='channel', ylabel='subint')
        cmap = ListedColormap(['#2c7bb6', '#d9d9d9', '#808080', '#bdbdbd', '#d7191c', '#fdae61', '#ffff33',
                               '#7b3294'])
        ax[0, 1].imshow(code, origin='lower', aspect='auto', interpolation='nearest', cmap=cmap,
                        vmin=-0.5, vmax=NCODE - 0.5)
        frac = [np.mean(code == k) for k in range(NCODE)]
        ax[0, 1].set(title='mask: ' + ', '.join(f'{CODE_NAMES[k]} {frac[k]:.1%}' for k in range(NCODE) if frac[k]),
                     xlabel='channel', ylabel='subint')
        ax[0, 1].title.set_fontsize(8)
        ft_before, tp_before = before
        for row, pair, count, ylabel, label in (
                (1, (tp_before, tp), nt, 'subint', 'subints vs phase'),
                (2, (ft_before, ft), nc, 'channel',
                 f'frequency channels vs phase ({fgrp} channels per row)')):
            # Prefer retained-data limits so RFI does not hide the cleaned pulse;
            # both columns use exactly the same scale, with extremes clipped.
            reference = pair[1] if np.isfinite(pair[1]).any() else pair[0]
            lo, hi = image_limits(reference)
            for col, (data, state) in enumerate(zip(pair, ('before RFI excision', 'after RFI excision'))):
                panel = ax[row, col]
                im = panel.imshow(data, origin='lower', aspect='auto', interpolation='nearest',
                                  cmap='viridis', extent=(0, 1, 0, count), vmin=lo, vmax=hi)
                panel.set(title=f'{label}: {state}', xlabel='phase', ylabel=ylabel)
                fig.colorbar(im, ax=panel, label='noise-normalised intensity')
                if not np.isfinite(data).any():
                    panel.text(0.5, 0.5, 'No valid retained data', transform=panel.transAxes,
                               ha='center', va='center')
        for col, (p, state, colour) in enumerate(zip(
                prof, ('before RFI excision', 'after RFI excision'), ('0.4', 'k'))):
            ph = (np.arange(len(p)) + 0.5) / len(p)
            off = np.asarray(diag['off'], bool)
            valid_background = (len(p) == len(off) and off.any()
                                and np.isfinite(p).all())
            background = p[off] if valid_background else np.array([])
            level = float(np.mean(background)) if background.size else float(np.median(p))
            q = p - level
            height = float(np.max(q[~off])) if valid_background and (~off).any() else float('nan')
            valid_height = np.isfinite(height) and height > 0
            scale = height if valid_height else max(np.abs(q).max(), 1e-30)
            noise_ratio = float(np.std(background) / height) if background.size and valid_height else None
            rms_label = f'{noise_ratio:.3g} ({noise_ratio:.1%})' if noise_ratio is not None else 'N/A'
            panel = ax[3, col]
            panel.plot(ph, q / scale, color=colour, lw=1,
                       label='total integrated profile')
            panel.fill_between(ph, 0, 1, where=diag['off'], transform=panel.get_xaxis_transform(),
                               color='#e5f2e5', label='off-pulse window')
            panel.set(title=f'integrated profile: {state}\nS/N = {snr[col]:.1f}   noise RMS = {rms_label}',
                      xlabel='phase', ylabel='normalised')
            panel.set_ylim(-1.1, 1.1)
            panel.legend(fontsize=8, framealpha=1)
        review = diag.get('split_review')
        if review is not None:
            # Preserve the requested eight main panels; overlay the two scored halves
            # in the cleaned profile panel using a common display scale.
            panel = ax[3, 1]
            halves = [np.array([np.nan if v is None else v for v in h['profile_after']])
                      for h in review['halves']]
            finite = np.concatenate([p[np.isfinite(p)] for p in halves])
            scale = max(float(np.max(np.abs(finite))), 1e-30) if finite.size else 1.0
            for label, values, colour, summary in zip(('A', 'B'), halves, ('tab:blue', 'tab:orange'), review['halves']):
                phase = (np.arange(len(values)) + 0.5) / len(values)
                panel.plot(phase, values / scale, color=colour, lw=0.7,
                           label=f"half {label}: {summary['retained_cells']} cells (shared scale)")
            panel.legend(fontsize=7, framealpha=1)
        if verdict is not None:
            colour = {'pass': '#18733c', 'need_recheck': '#b58900', 'fail': '#b52229'}[verdict]
            background = {'pass': '#e8f1ec', 'need_recheck': '#f8f3e5', 'fail': '#f8e9ea'}[verdict]
            fig.text(0.5, 0.99, verdict_label(verdict), ha='center', va='top',
                     fontsize=28, fontweight='bold', color=colour,
                     bbox=dict(facecolor=background, edgecolor='none', pad=8))
            fig.text(0.5, 0.935, title, ha='center', va='top', fontsize=9)
            plot_layout(fig, (0, 0, 1, 0.90))
            message = None
            if verdict == 'pass':
                message = 'Awesome! rfizap found a pulse for you! Reward me with a chicken drumstick!'
            elif verdict == 'fail':
                message = 'Oops! Such terrible interference! Are aliens blocking the pulsar signal?!'
            if message:
                # Reserve a separate footer so no diagnostic content is covered.
                plot_layout(fig, (0, 0.04, 1, 0.86))
                fig.text(0.5, 0.017, message, ha='center', va='center', fontsize=14,
                         color=colour, fontweight='bold')
                footer_emoji(fig, verdict == 'pass')
        else:
            fig.suptitle(title, fontsize=11)
            if not modern_layout:
                plot_layout(fig, (0, 0, 1, 0.98))
        save_eps(fig, destination)
    finally:
        plt.close(fig)


def footer_emoji(fig, chicken):
    """Draw the footer emoji without requiring installed emoji fonts."""
    from matplotlib.patches import Circle, Ellipse
    icon = fig.add_axes([0.91, 0.005, 0.03, 0.025])
    icon.set(xlim=(0, 1), ylim=(0, 1), aspect='equal')
    icon.axis('off')
    if chicken:  # chicken drumstick (🍗)
        icon.plot([.38, .8], [.4, .8], color='#b0a38b', lw=9, solid_capstyle='round')
        icon.plot([.38, .8], [.4, .8], color='#fff1d7', lw=6, solid_capstyle='round')
        for x, y in ((.76, .87), (.88, .75)):
            icon.add_patch(Circle((x, y), .1, facecolor='#fff1d7', edgecolor='#b0a38b'))
        icon.add_patch(Ellipse((.35, .36), .65, .5, angle=45,
                               facecolor='#c96b27', edgecolor='#8f451e', lw=1.5))
    else:  # woozy face (🥴)
        icon.add_patch(Circle((.5, .5), .46, facecolor='#ffcf45', edgecolor='#d19722'))
        icon.plot([.2, .32, .42], [.65, .7, .6], color='#654126', lw=2)
        icon.plot([.6, .72, .82], [.61, .55, .65], color='#654126', lw=2)
        icon.plot([.22, .4, .58, .78], [.34, .27, .38, .29], color='#654126', lw=2)


def out_name(src, outdir, ext):
    stem = src.name.rsplit('.', 1)[0] if '.' in src.name else src.name
    return outdir / f'{stem}.{ext}', outdir / stem


def verification_width(info, diag, a):
    t = info.get('template')
    if t is not None:
        support = reference_support(t, a.std_frac)
        if support is not None:
            return max(1, int(support.sum()) // 8)
    t = diag.get('tmpl')
    if t is not None and np.isfinite(t).all() and np.max(t) > 0:
        return max(1, int((t > 0.5 * np.max(t)).sum()) // 8)
    return None


# Finite exploratory search, not a learned model or an estimate of true pulse S/N.
AUTO_LEVELS = (0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0)
AUTO_LIMITS = dict(min_retained_fraction=0.1, max_baseline_drift=2.0,
                   max_offpulse_tail_fraction=0.01, max_coherence=2.0,
                   near_best_fraction=0.9)


def automatic_metrics(cube, code, diag, quality, info, a, initial_cells, cache=None):
    """Observable diagnostics only: pulse truth cannot be inferred from S/N alone."""
    good = code == GOOD
    retained = float(good.sum() / initial_cells) if initial_cells else 0.0
    result = dict(retained_fraction=retained, baseline_drift=None,
                  offpulse_tail_fraction=None, coherence=None, pulse_prominence=None,
                  merit=None, eligible=False, rejection_reasons=[])
    rejected = result['rejection_reasons']
    if retained < AUTO_LIMITS['min_retained_fraction']:
        rejected.append('insufficient_retained_data')
    off = diag['off']
    scoring_off = quality.get('weighted_quality', {}).get('offpulse_bins')
    if scoring_off is not None:
        off = np.zeros(cube.shape[-1], bool)
        off[scoring_off] = True
    profile = raw_profile(cube, good, diag['mu'], cache)
    width = min(max(2, verification_width(info, diag, a) or len(profile) // 64), len(profile))
    if good.any() and off.sum() >= minimum_background(len(profile)):
        differences = np.diff(profile)[off[1:] & off[:-1]]
        noise = (1.4826 * np.median(np.abs(differences - np.median(differences)))
                 / np.sqrt(2)) if differences.size else 0.0
        q = ((profile - np.median(profile[off])) / noise if noise > 0
             else np.full_like(profile, np.nan))
        # Estimate noise from adjacent background differences so a broad trend
        # cannot inflate its own noise estimate and masquerade as flatness.
        # Fully off-pulse boxcars exclude pulse wings from the flatness measure.
        background = np.convolve(off.astype(int), np.ones(width, int), mode='valid') == width
        smoothed = np.convolve(q, np.ones(width) / width, mode='valid')
        if np.isfinite(q).all() and background.any():
            drift = float(np.sqrt(np.mean(smoothed[background] ** 2) * width))
            tail = float(np.mean(np.abs(q[off]) > 5))
            prominence = float(max(0.0, smooth_circ(q, width)[~off].max()) * np.sqrt(width)) if (~off).any() else 0.0
            result.update(baseline_drift=drift, offpulse_tail_fraction=tail,
                          pulse_prominence=prominence)
    C, _ = coherence(cube, off, diag['mu'], diag['sd'], good)
    finite = C[np.isfinite(C)]
    if finite.size:
        result['coherence'] = float(np.median(finite))
    if result['baseline_drift'] is None:
        rejected.append('baseline_unavailable')
    elif result['baseline_drift'] > AUTO_LIMITS['max_baseline_drift']:
        rejected.append('baseline_not_flat')
    if result['offpulse_tail_fraction'] is not None and result['offpulse_tail_fraction'] > AUTO_LIMITS['max_offpulse_tail_fraction']:
        rejected.append('offpulse_outliers')
    if result['coherence'] is not None and result['coherence'] > AUTO_LIMITS['max_coherence']:
        rejected.append('correlated_background')
    _, _, passed = judge(quality, a)
    if not passed:
        rejected.append('insufficient_pulse_evidence')
    rejected.extend(pulse_evidence_reasons(quality))
    rejected.extend(quality_reasons(quality))
    if result['pulse_prominence'] is not None and result['baseline_drift'] is not None:
        result['merit'] = result['pulse_prominence'] / max(1.0, result['baseline_drift'])
    if quality.get('weighted_quality') is not None:
        result['merit'] = quality['weighted_quality']['score']
    result['eligible'] = not rejected
    return result


def choose_automatic_trial(trials):
    """Prefer retained data among acceptable trials within 10% of best merit."""
    acceptable = [t for t in trials if t['eligible']]
    if acceptable:
        best = max(t['merit'] for t in acceptable)
        close = [t for t in acceptable if t['merit'] >= AUTO_LIMITS['near_best_fraction'] * best]
        return max(close, key=lambda t: (t['retained_fraction'], -t['strictness'])), True
    # Keep the strongest available evidence for the fail diagnostic, not the
    # last (potentially empty) attempt. No failing trial is promoted to pass.
    def diagnostic_rank(t):
        score = t.get('verification_score', t['quality'].get('z_pulse'))
        return (float(score) if score is not None and np.isfinite(score) else -float('inf'),
                t['retained_fraction'], -t['strictness'])
    return max(trials, key=diagnostic_rank), False


def refine_isolated_phase_offsets(cube, code, diag, quality, info, a, cache=None):
    """Try one bounded removal of independently confirmed isolated offsets.

    Unconfirmed noise fits never authorise excision. Accept a tentative mask
    only after full time/frequency verification, without weakening the global
    pulse, score, or retained-data guards. Extended/group-only offsets remain
    reviewable; this is not a general licence to remove a displaced population.
    """
    reasons = pulse_evidence_reasons(quality)
    local_reasons = {'frequency_channels_not_aligned', 'time_subints_not_aligned'}
    if not reasons or any(reason not in local_reasons for reason in reasons):
        return code, quality, []
    good = code == GOOD
    selected = {}
    evidence = []
    for axis, kind, key, dimension in (('frequency', 'channel', 'channel_indices', 0),
                                      ('time', 'subint', 'subint_indices', 1)):
        alignment = quality.get(axis + '_alignment', {})
        hits = [hit for hit in alignment.get('mismatches', [])
                if hit['kind'] == kind and hit.get('confirmation', {}).get('confirmed')]
        indices = sorted({index for hit in hits for index in hit[key]})
        live = int(good.any(dimension).sum())
        if len(indices) > max(1, int(0.05 * live)):
            return code, quality, []
        selected[axis] = indices
        evidence.extend(hits)
    if not evidence:
        return code, quality, []
    tentative = code.copy()
    for channel in selected['frequency']:
        tentative[good[:, channel], channel] = CHAN
    for subint in selected['time']:
        tentative[subint, tentative[subint] == GOOD] = SUB
    removed = int(((tentative != GOOD) & good).sum())
    if removed > 0.10 * int(good.sum()):
        return code, quality, []
    checked = verify(cube, tentative == GOOD, diag['mu'], diag['sd'], diag['off'],
                     info.get('template'), a.std_frac, cache)
    configure_quality(checked, a)
    before = quality.get('z_pulse')
    after = checked.get('z_pulse')
    if (pulse_evidence_reasons(checked) or before is None or after is None or
            not np.isfinite(after) or after < 0.9 * before or
            checked['weighted_quality']['score'] < quality['weighted_quality']['score'] - 0.25):
        return code, quality, []
    actions = [dict(channels=selected['frequency'], subints=selected['time'],
                    removed_cells=removed, evidence=evidence,
                    pulse_score_before=before, pulse_score_after=after)]
    diag['tests']['phase:confirmed_isolated'] = removed
    return tentative, checked, actions


def detect_automatic(cube, code0, info, a):
    trials = []
    retained_results = {}
    cache = _DetectionCache(detection_cache_bytes(cube, a.jobs))
    initial_cells = int((code0 == GOOD).sum())
    def options(level):
        trial = copy.copy(a)
        # a already has scaled thresholds; recover the original values before
        # applying each independent multiplier (never scale cumulatively).
        for key, value in a.base.items():
            setattr(trial, key, value)
        trial.strictness = level
        return apply_strictness(trial)
    levels = AUTO_LEVELS
    for level in levels:
        trial = options(level)
        code, diag = detect(cube, code0, info, trial, cache=cache)
        quality = verify(cube, code == GOOD, diag['mu'], diag['sd'], diag['off'],
                         info['template'], trial.std_frac, cache)
        configure_quality(quality, trial)
        code, quality, actions = refine_isolated_phase_offsets(cube, code, diag, quality, info, trial, cache)
        diag['phase_cleanup'] = actions
        metrics = automatic_metrics(cube, code, diag, quality, info, trial, initial_cells, cache)
        score, threshold, _ = judge(quality, trial)
        trials.append(dict(strictness=level, quality=quality,
                           verification_score=score if np.isfinite(score) else None,
                           verification_feature='weighted_score' if 'weighted_quality' in quality else 'z_pulse',
                           verification_threshold=threshold, phase_cleanup=actions, **metrics))
        retained_results[level] = (code, diag)
        # A rising best merit can only shrink the eligible near-best set.
        # Keep possible final winners, releasing diagnostics that cannot win.
        acceptable = [t for t in trials if t['eligible']]
        if acceptable:
            cutoff = AUTO_LIMITS['near_best_fraction'] * max(t['merit'] for t in acceptable)
            possible = {t['strictness'] for t in acceptable if t['merit'] >= cutoff}
        else:
            possible = {choose_automatic_trial(trials)[0]['strictness']}
        retained_results = {k: v for k, v in retained_results.items() if k in possible}
        # Trials always restart from code0, so an empty intermediate mask is
        # not proof that a later independent fit will be empty too.
        del code, diag
    selected, accepted = choose_automatic_trial(trials)
    chosen = options(selected['strictness'])
    code, diag = retained_results[selected['strictness']]
    diag['automatic_quality'] = selected['quality']
    report = dict(mode='experimental_finite_search', accepted=accepted,
                  selected_strictness=chosen.strictness, limits=AUTO_LIMITS.copy(),
                  selection_reason=('within_10_percent_of_best_merit_then_most_data' if accepted
                                    else 'no_candidate_met_pulse_and_background_requirements'),
                  trials=trials,
                  caveat='Configured quality weights. Selection uses the same observation repeatedly; scores are not a calibrated false-alarm probability or independent validation.')
    return code, diag, chosen, report


def output_products(src, a):
    archive, stem = out_name(src, Path('.'), a.ext)
    return [a.outdir / category / name
            for category in ('passed', 'failed', 'recheck', 'rezap')
            for name in (archive.name, *(f'{stem.name}.zap.{suffix}'
                                        for suffix in ('json', 'psh', 'eps', 'ps', 'json.tmp')))]


def completed_output(src, a):
    """The final valid report commits an observation, even after manual relocation."""
    for path in output_products(src, a):
        if path.suffix != '.json' or not path.is_file():
            continue
        try:
            report = json.loads(path.read_text())
            if (report.get('verdict') not in ('pass', 'fail', 'need_recheck')
                    or report.get('status') not in ('ok', 'warn')
                    or Path(report.get('input', '')).name != src.name):
                continue
            archive = report.get('output')
            if archive and not (path.parent / Path(archive).name).is_file():
                continue
            return path
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return None


def write_report(path, report):
    """Publish the completion report only after all observation outputs are done."""
    temporary = path.with_name(path.name + '.tmp')
    try:
        temporary.write_text(json.dumps(json_safe(report), indent=1, ensure_ascii=False,
                                        allow_nan=False) + '\n')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def process(src, a):
    t0 = time.perf_counter()
    dst, stem = out_name(src, a.outdir / 'passed', a.ext)
    for category in ('passed', 'failed', 'recheck'):
        (a.outdir / category).mkdir(parents=True, exist_ok=True)
    alt = a.outdir / 'failed' / dst.name
    failed_stem = a.outdir / 'failed' / stem.name
    recheck_dst = a.outdir / 'recheck' / dst.name
    recheck_stem = recheck_dst.parent / stem.name
    products = output_products(src, a)
    if src.resolve() in [p.resolve() for p in products]:
        raise ValueError('an output path equals the input')
    if not a.force and completed_output(src, a):
        raise FileExistsError(f'outputs for {src.name} already completed (use --force)')
    for path in products:  # Retry incomplete outputs; --force also clears completed ones.
        path.unlink(missing_ok=True)
    ar, cube, code0, info = load(src, a)
    automatic = None
    if a.auto_strictness:
        code, diag, a, automatic = detect_automatic(cube, code0, info, a)
    else:
        code, diag = detect(cube, code0, info, a)
    profile_cache = _DetectionCache()
    nt, nc, nb = cube.shape
    zap = (code != GOOD) & (code0 != INPUT)
    quality = diag.pop('automatic_quality') if automatic is not None else verify(
        cube, code == GOOD, diag['mu'], diag['sd'], diag['off'], info['template'], a.std_frac, profile_cache)
    configure_quality(quality, a)
    if automatic is None:
        code, quality, actions = refine_isolated_phase_offsets(cube, code, diag, quality, info, a, profile_cache)
        diag['phase_cleanup'] = actions
        zap = (code != GOOD) & (code0 != INPUT)
    review = split_review(cube, code0, code, diag, verification_width(info, diag, a), quality, profile_cache)
    del profile_cache
    diag['split_review'] = review
    score, thr, passed = judge(quality, a)
    if automatic is not None:
        passed = passed and automatic['accepted']
    verdict = result_verdict(score, passed, quality)
    passed = verdict == 'pass'
    accepted = passed
    needs_recheck = verdict == 'need_recheck'
    if not accepted:
        dst = recheck_dst if needs_recheck else alt
        stem = recheck_stem if needs_recheck else failed_stem
        stem.parent.mkdir(parents=True, exist_ok=True)
    keep_ch = (code != CHAN) & (code != CELL) & ~np.isin(code, (INPUT, DEAD, BAND))
    coh, _ = coherence(cube, diag['off'], diag['mu'], diag['sd'],
                       keep_ch & (diag['sd'] > 0) & np.isfinite(diag['sd']))
    if not a.no_plot:
        ft, tp, fgrp = images(cube, code == GOOD, diag['mu'], diag['sd'])
        if np.array_equal(code == GOOD, code0 == GOOD):
            ft_before, tp_before = ft, tp
        else:
            ft_before, tp_before, _ = images(cube, code0 == GOOD, diag['mu'], diag['sd'])
    del cube
    # PSRCHIVE's estimator is undefined for a completely zero-weight archive.
    snr_in, prof_in = snr_of(ar) if (code0 != INPUT).any() else (float('nan'), np.zeros(nb))
    if not zap.any():
        snr_out, prof_out = snr_in, prof_in
    else:
        snr_out, prof_out = snr_of(ar, zap) if (code == GOOD).any() else (float('nan'), np.zeros(nb))
    del ar
    wc, ws, cells = split_mask(zap, code0 == INPUT)
    if accepted:
        Path(f'{stem}.zap.psh').write_text(psh_text(src, wc, ws, cells))
    written = not a.dry_run and (passed or needs_recheck or a.keep_failed)
    if written:
        write_archive(src, dst, zap, (info['nsub'], info['npol'], info['nchan'], info['nbin']),
                      info.get('reset_weight'), info.get('input_weights'))
    counts = {CODE_NAMES[k]: int((code == k).sum()) for k in range(NCODE)}
    elig = int((~np.isin(code, (INPUT, DEAD, BAND))).sum())
    rfi = int(np.isin(code, (CHAN, SUB, CELL)).sum())
    warn = []
    if needs_recheck:
        warn.append('high pulse score but verification requirements unmet: potentially usable pulse; manual recheck recommended')
    if a.verification == 'pulse':
        warn.append('configured engineering quality weights with pulse-window verification; scores are not calibrated false-alarm probabilities')
    if automatic is not None:
        warn.append('experimental automatic strictness: repeated selection is not independent pulse validation')
        if not automatic['accepted']:
            warn.append('automatic search found no candidate meeting pulse and background requirements')
    if not (code0 == GOOD).any():
        warn.append('no eligible input cells: check input weights, dead profiles and band limits')
    elif not (code == GOOD).any():
        warn.append('no valid cells retained after cleaning; pulse verification is unavailable')
    if elig and rfi / elig > a.warn_frac:
        warn.append(f'RFI excision removed {rfi / elig:.0%} of usable cells')
    if diag['detected'] is False:
        warn.append('pulse not detected in the integrated profile; off-pulse window is a guess')
    if np.isfinite(coh).any() and nanmed(coh[~(code == SUB).any(1)]) > AUTO_LIMITS['max_coherence']:
        warn.append(f"strong broadband correlated noise in retained subints (median C > {AUTO_LIMITS['max_coherence']:g})")
    if snr_out < 0.9 * snr_in:
        warn.append('S/N decreased by > 10%: check whether RFI inflated the input S/N')
    R0 = diag['R0']
    report = dict(
        input=str(src.resolve()),
        output=str(dst.resolve()) if written else None,
        verdict=verdict,
        status='warn' if warn else 'ok', warnings=warn,
        strictness=dict(zap=a.strictness, verify=a.pass_strictness),
        automatic_strictness=automatic,
        split_review=review,
        quality=dict(quality, score=score, threshold=thr,
                     pass_requirements=PASS_LIMITS.copy(),
                     feature='weighted_score' if 'weighted_quality' in quality else 'z_pulse',
                     verification_method=a.verification,
                     evidence_rejection_reasons=(pulse_evidence_reasons(quality) + quality_reasons(quality) +
                         ([] if np.isfinite(score) and score >= thr else ['insufficient_pulse_score']))),
        archive={k: (float(v) if isinstance(v, (np.floating, float)) else v)
                 for k, v in info.items() if k not in ('durations', 'freqs', 'single_pol', 'template',
                                                      'input_weights', 'physical_rfi_mask')},
        parameters={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()
                    if k not in ('inputs',)},
        offpulse=dict(detected_pulse=diag['detected'], nbins=int(diag['off'].sum()),
                      fraction=float(diag['off'].mean()),
                      bins=ranges(np.flatnonzero(diag['off']))),
        radiometer=dict(baseline_preserved=diag['rad_ok'], R0=R0,
                        R0_over_theory=None if R0 is None else R0 / info['rad_theory']),
        windows=dict(freq_channels=diag['fwin'], time_subints=diag['twin']),
        cells=dict(total=int(code.size), usable=elig, rfi=rfi, **counts),
        rfi_fraction_of_usable=rfi / elig if elig else None,
        zapped_fraction_total=float((code != GOOD).mean()),
        new_cells_by_test=diag['tests'], iterations=diag['iterations'],
        phase_cleanup=diag.get('phase_cleanup', []),
        snr_band_selection=diag.get('snr_select'),
        whole_channels=ranges(wc), whole_subints=ranges(ws), single_cells=int(len(cells)),
        coherence_per_subint=[None if not np.isfinite(c) else round(float(c), 4) for c in coh],
        snr=dict(input=snr_in, output=snr_out),
        paz_whole_only=(f'paz -e {a.ext}' + (f' -z "{" ".join(map(str, wc))}"' if len(wc) else '')
                        + (f' -w "{" ".join(map(str, ws))}"' if len(ws) else '') + f' {src.name}'),
        runtime_s=round(time.perf_counter() - t0, 3))
    if not a.no_plot:
        try:
            title = (f"{src.name}  {info['source']}  {info['centre_freq_mhz']:.0f} MHz  "
                     f"RFI {report['rfi_fraction_of_usable'] or 0:.1%} of usable cells  "
                     f"S/N {snr_in:.1f} -> {snr_out:.1f}  "
                     f"(score {score:.1f} / {thr:.1f})  [{report['status']}]")
            plot(f'{stem}.zap.eps', title, info, code, diag, (prof_in, prof_out),
                 (snr_in, snr_out), ft, tp, fgrp, (ft_before, tp_before), a, verdict, score)
        except Exception as exc:          # a figure must never block the archive
            report['warnings'].append(f'plot failed: {type(exc).__name__}: {exc}')
            report['status'] = 'warn'
    report['runtime_s'] = round(time.perf_counter() - t0, 3)
    write_report(Path(f'{stem}.zap.json'), report)
    return report


ZH_HELP = {
    'parameters': '调整并保存 parameters.ini 默认参数；可用 name=value 直接设置',
    'help': '显示中文帮助及下方英文帮助后退出',
    'inputs': '待处理 archive 文件或加引号的通配符；目录扫描请使用启动器',
    'outdir': '输出目录 [rfizap_out]', 'ext': '清理后 archive 的扩展名 [ar]',
    'jobs': '并行文件数；0 按 CPU 和可用内存自动选择 [0]',
    'force': '强制重算已完成输入（默认断点续跑，跳过已完成结果）',
    'dry_run': '仅写诊断报告/脚本/图片，不写 archive', 'no_plot': '不生成 EPS',
    'strictness': 'RFI 倍率档位：0.3、0.5、0.8、1、1.5、2、3、5；默认 auto；手动指定时固定倍率；新增物理零色散门限固定',
    'verification': '唯一核验方法 pulse：多子积分检查时间复现及逐子积分相位，所有观测检查分离频段及消色散后通道相位一致性',
    'auto_strictness': '逐文件试算 0.3、0.5、0.8、1、1.5、2、3、5 倍率，兼顾脉冲、平坦背景及保留量；更慢，核验门限固定',
    'pass_strictness': '核验门限倍率，独立于 RFI 倍率，默认 1',
    'pass_z': '综合评分门限 [8/10]；权重可配置，保留双向>=4和相位检查',
    'keep_failed': '额外保存低分失败 archive 到 failed/；高分复查 archive 默认保存到 recheck/',
    'keep_chan': '仅保留 FIRST 到 LAST 通道（含端点）',
    'keep_freq': '仅保留 LO 到 HI MHz 的频段',
    'offpulse': "背景相位范围，如 '0.45:0.95'；默认自动寻找",
    'std': '参考轮廓路径；auto 自动查找；none 不用参考 [none]',
    'ignore_weights': '忽略输入零权重，重新清理；可能恢复原先已剔除的坏数据',
    'std_frac': '参考脉冲窗口相对峰值门限 [0.1]',
    'zap_single_pol': '剔除 AA/BB 中只有一路有数据的轮廓；默认保留并修正噪声比',
    'check': '处理完成后启动 recheck EPS/PS 交互复核（需要图形会话）',
    'no_physical_rfi': '关闭消色散前的宽频零色散 cell 剔除及其时间相位漂移核对',
    'chan_sigma': '整通道异常门限，稳健 sigma [5]',
    'sub_sigma': '整子积分异常门限，稳健 sigma [5]',
    'cell_sigma': '局部格点及 SumThreshold 初始门限 [5]',
    'rad_max': '噪声比偏离基准的倍率容限 [1.414]',
    'var_ratio': '子积分频带叠加噪声方差相对中位数上限；0 改用显著性检验 [2]',
    'power_tol': '窄带功率相对平滑带通的超额容限，还需满足 sigma 检查 [0.5]',
    'sub_power_max': '子积分宽带功率变化倍率容限 [2]',
    'iqrm_sigma': '噪声/均值比不可用时的 IQRM 门限；0 关闭 [4]',
    'iqrm_radius': 'IQRM 搜索半径，占通道数的比例 [0.1]',
    'chan_frac': '坏格点达到此比例时整通道剔除 [0.5]',
    'sub_frac': '坏格点达到此比例时整子积分剔除 [0.5]',
    'fwin': '频率方向滑动中位数窗口，单位通道 [15]',
    'twin_sec': '时间方向滑动中位数窗口，单位秒 [600]',
    'st_levels': 'SumThreshold 尺度层数，窗口 1 到 2^(n-1) [6]',
    'st_rho': 'SumThreshold 随窗口增大而降低门限的系数 [1.414]',
    'min_nsub': '启用时间方向检测所需最少子积分数 [4]',
    'template_tests': '关闭脉冲模板一致性检测',
    'tmpl_eps': '模板检测允许的形状偏差比例 [0.2]',
    'snr_select': '关闭仅增加噪声频段的筛选，保留这些通道',
    'snr_margin': '频带筛选的信号幅度不确定性余量，按剔除倍率缩放 [2]',
    'snr_groups': '频带筛选的通道分组数 [64]',
    'max_iter': '最大清理轮数 [5]', 'warn_frac': 'RFI 剔除比例超过此值时警告 [0.5]',
}


class BilingualParser(argparse.ArgumentParser):
    def format_help(self):
        english = super().format_help()
        description = self.description
        actions = [(action, action.help) for action in self._actions]
        groups = [(group, group.title) for group in self._action_groups]
        titles = ('输入文件', '通用选项', '剔除倍率与脉冲核验', '频段与脉冲窗口', '检测门限（基于中位数/MAD）')
        try:
            self.description = ('批量清理折叠 PSRCHIVE 数据中的 RFI，并核验剩余脉冲。输入文件不修改。\n'
                                'rfizap 默认自动倍率且不使用参考，无配置交互；--std 指定参考，--check 完成后复核。\n'
                                '示例：rfizap --verification pulse -k 1 --keep-failed observation.rf\n'
                                '启动器专用：--check-deps 检查依赖；--version 显示程序名称。')
            for action, _ in actions:
                action.help = ZH_HELP.get(action.dest, action.help)
            for (group, _), title in zip(groups, titles):
                group.title = title
            chinese = super().format_help()
        finally:
            self.description = description
            for action, help_text in actions:
                action.help = help_text
            for group, title in groups:
                group.title = title
        return '中文帮助\n' + chinese + '\nEnglish help\n' + english


class FixedStrictness(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.auto_strictness = False


def parser():
    p = BilingualParser(prog="rfizap", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('inputs', nargs='+', help='archives or quoted glob patterns')
    p.add_argument('--parameters', nargs='*', help='edit persistent parameters.ini defaults; optionally supply name=value assignments')
    p.add_argument('-O', '--outdir', type=Path, default=Path('rfizap_out'), help='output directory [rfizap_out]')
    p.add_argument('-e', '--ext', default='ar', help='extension of cleaned archives [ar]')
    p.add_argument('-j', '--jobs', type=int, default=0,
                   help='parallel files; 0 = auto: CPUs - 1, limited by free memory '
                        '(about 5 x the archive size per job) [0]')
    p.add_argument('--force', action='store_true', help='reprocess completed inputs instead of resuming; overwrite existing outputs')
    p.add_argument('--dry-run', action='store_true', help='write report/psh/eps only, no archive')
    p.add_argument('--no-plot', action='store_true')
    p.add_argument('--check', action='store_true', help='review recheck EPS/PS images after processing (graphical session required)')
    p.set_defaults(auto_strictness=True)
    g = p.add_argument_group('strictness and pulse evidence (engineering defaults)')
    mode = g.add_mutually_exclusive_group()
    mode.add_argument('-k', '--strictness', action=FixedStrictness, type=float, choices=AUTO_LEVELS, default=1.0,
                   help='RFI excision strictness multiplier: >1 zaps more (legacy significance '
                        'thresholds / k, physical tolerances ^(1/k)), <1 zaps less; '
                        'zero-DM veto limits remain fixed; same levels as auto: 0.3, 0.5, 0.8, 1, 1.5, 2, 3, 5 [default: auto]')
    g.add_argument('--verification', choices=('pulse',), default='pulse',
                   help='time recurrence across live rows; one live row uses disjoint frequency bands')
    mode.add_argument('--auto-strictness', action='store_true',
                   help='experimental per-file search over 0.3..5: pulse evidence, flat background and retained data; fixed verification threshold')
    g.add_argument('--pass-strictness', type=float,
                   help='verification strictness multiplier: the pass threshold x this '
                        '[1, independent of RFI strictness]')
    g.add_argument('--pass-z', type=float, help='weighted quality score threshold [8/10]; both directions >= 4 and phase agreement required')
    from rfizap_parameters import POLICY_PARAMETERS, SPECS, bounds
    for name in POLICY_PARAMETERS:
        description = SPECS[name][-1] + '; ' + bounds(name)
        ZH_HELP[name] = description.replace('%', '%%')
        g.add_argument('--' + name.replace('_', '-'), type=float, default=SPECS[name][0],
                       help=description.replace('%', '%%'))
    g.add_argument('--keep-failed', action='store_true',
                   help='also write low-score failed archives into OUTDIR/failed/; recheck archives are saved by default')
    g = p.add_argument_group('band and pulse window')
    g.add_argument('--keep-chan', nargs=2, type=int, metavar=('FIRST', 'LAST'),
                   help='zap channels outside FIRST..LAST inclusive (like mvRfi -b, paz -Z complement)')
    g.add_argument('--keep-freq', nargs=2, type=float, metavar=('LO', 'HI'), help='zap outside LO..HI MHz')
    g.add_argument('--offpulse', help="off-pulse phase ranges, e.g. '0.45:0.95' (default: automatic)")
    g.add_argument('--std', default='none',
                   help="standard profile; on-pulse = aligned template above --std-frac. "
                        "'auto' = nearest *.std (0.std first) in the input directory or 3 parents "
                        "with a matching source; 'none' = find the pulse in the data [none]")
    g.add_argument('--ignore-weights', action='store_true',
                   help='treat the input as raw: forget its zero weights (e.g. re-clean a '
                        'clfd / mvRfi / pazi product from scratch)')
    g.add_argument('--std-frac', type=float, default=0.1, help='template on-pulse level [0.1 of peak]')
    g.add_argument('--zap-single-pol', action='store_true',
                   help='zap profiles where only one of AA/BB has data (default: keep, sigma/mu corrected)')
    g = p.add_argument_group('thresholds (robust sigma, MAD based)')
    g.add_argument('--no-physical-rfi', action='store_true',
                   help='disable pre-dedispersion broadband zero-DM cell veto and corroborating time-drift checks')
    g.add_argument('--chan-sigma', type=float, default=5.0, help='channel tier [5]')
    g.add_argument('--sub-sigma', type=float, default=5.0, help='subint tier [5]')
    g.add_argument('--cell-sigma', type=float, default=5.0, help='cell tier, SumThreshold chi_1 [5]')
    g.add_argument('--rad-max', type=float, default=2 ** 0.5,
                   help='zap if (sigma/mu)/R0 > this or < 1/this, i.e. noise variance x2 [1.414]')
    g.add_argument('--var-ratio', type=float, default=2.0,
                   help='zap subint if band-sum noise variance > this x median; 0 = significance test [2]')
    g.add_argument('--power-tol', type=float, default=0.5,
                   help='narrow-band power excess over the smooth bandpass that is zapped '
                        '(also needs the sigma test); 0.5 = +50%%, where a CW line starts to cost S/N [0.5]')
    g.add_argument('--sub-power-max', type=float, default=2.0,
                   help='broadband power change of a subint (gain-like) that is zapped [2]')
    g.add_argument('--iqrm-sigma', type=float, default=4.0,
                   help='IQRM threshold, used when sigma/mu is unusable; 0 = off [4]')
    g.add_argument('--iqrm-radius', type=float, default=0.1, help='IQRM radius, fraction of channels [0.1]')
    g.add_argument('--chan-frac', type=float, default=0.5, help='promote channel if this bad fraction [0.5]')
    g.add_argument('--sub-frac', type=float, default=0.5, help='promote subint if this bad fraction [0.5]')
    g.add_argument('--fwin', type=int, default=15, help='running median width in channels [15]')
    g.add_argument('--twin-sec', type=float, default=600.0, help='running median width in seconds [600]')
    g.add_argument('--st-levels', type=int, default=6, help='SumThreshold levels, M = 1..2^(n-1) [6]')
    g.add_argument('--st-rho', type=float, default=2 ** 0.5,
                   help='SumThreshold chi_M = chi_1/rho^log2(M); sqrt(2) keeps every M at the same '
                        'Gaussian significance, AOFlagger uses 1.5 (more aggressive) [1.414]')
    g.add_argument('--min-nsub', type=int, default=4, help='fewest subints for time-direction tests [4]')
    g.add_argument('--no-template-tests', dest='template_tests', action='store_false',
                   help='disable the pulse-template consistency tests (chi, box, neg, osc)')
    g.add_argument('--tmpl-eps', type=float, default=0.2,
                   help='tolerated fractional template mismatch of the template tests [0.2]')
    g.add_argument('--no-snr-select', dest='snr_select', action='store_false',
                   help='keep channels that only add noise (no S/N-optimal band selection)')
    g.add_argument('--snr-margin', type=float, default=2.0,
                   help='S/N band selection drops a channel group only if it lowers the S/N even '
                        'with its amplitude raised by this many sigma; / strictness [2]')
    g.add_argument('--snr-groups', type=int, default=64, help='channel groups of the S/N selection [64]')
    g.add_argument('--max-iter', type=int, default=5)
    g.add_argument('--warn-frac', type=float, default=0.5, help='warn if RFI removes more than this [0.5]')
    from rfizap_parameters import defaults
    try:
        p.set_defaults(**defaults())
    except (OSError, ValueError) as exc:
        # Help remains available even while repairing an invalid INI file.
        p.parameter_error = str(exc)
    return p


SCALED_SIGMA = ('chan_sigma', 'sub_sigma', 'cell_sigma', 'iqrm_sigma')
SCALED_RATIO = ('rad_max', 'var_ratio', 'sub_power_max')


def apply_strictness(a):
    """Scale legacy thresholds by strictness k; zero-DM veto limits stay fixed. Significance thresholds
    (sigma) are divided by k; physical tolerances r (noise variance or power
    ratios) become r^(1/k), i.e. their logarithm is divided by k; promotion
    fractions are divided by k.  The user's strictness is multiplied by the
    internal engineering scale CALIB['zap_k0']; 1 uses the default thresholds."""
    k = a.strictness * CALIB['zap_k0']
    a.base = {n: getattr(a, n) for n in SCALED_SIGMA + SCALED_RATIO +
              ('power_tol', 'chan_frac', 'sub_frac', 'snr_margin')}
    for n in SCALED_SIGMA + ('snr_margin',):
        setattr(a, n, getattr(a, n) / k)
    for n in SCALED_RATIO:
        v = getattr(a, n)
        setattr(a, n, v ** (1 / k) if v > 0 else v)
    a.power_tol = math.expm1(math.log1p(a.power_tol) / k)
    a.chan_frac = min(1.0, a.chan_frac / k)
    a.sub_frac = min(1.0, a.sub_frac / k)
    if a.pass_strictness is None:
        a.pass_strictness = 1.0
    return a


def auto_jobs(srcs):
    try:
        with open('/proc/meminfo') as stream:
            mem = next(int(l.split()[1]) * 1024 for l in stream if l.startswith('MemAvailable'))
    except (OSError, StopIteration):
        mem = 4e9
    big = max((s.stat().st_size for s in srcs), default=1)
    return max(1, min(len(srcs), (os.cpu_count() or 2) - 1, int(mem // (5 * big + 3e8))))


def run_one(src, a):
    """Measure this worker's wall time, including I/O and plotting, excluding queue time."""
    from multiprocessing import current_process
    if current_process().name != 'MainProcess':
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    started = time.perf_counter()
    try:
        report = process(src, a)
    except Exception as exc:
        report = dict(input=str(src), status='error', verdict='error',
                      warnings=[f'{type(exc).__name__}: {exc}'])
    report['runtime_s'] = time.perf_counter() - started
    return report


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == '--parameters':
        from rfizap_parameters import main as configure_parameters
        return configure_parameters(argv[1:])
    batch_started = time.perf_counter()
    p = parser()
    a = p.parse_args(argv)
    if a.parameters is not None:
        p.error('--parameters must be used on its own, before any name=value assignments')
    if hasattr(p, 'parameter_error'):
        p.error(p.parameter_error)
    from rfizap_parameters import POLICY_PARAMETERS, convert, validate_settings
    try:
        policy = {name: convert(name, str(getattr(a, name))) for name in POLICY_PARAMETERS}
        validate_settings(policy)
    except ValueError as exc:
        p.error(str(exc))
    from rfizap_interactive import validate
    for dest, value in vars(a).items():
        try:
            validate(dest, value)
        except (ValueError, TypeError) as exc:
            p.error(f'{dest}: {exc}')
    if a.rad_max <= 1 or a.max_iter < 1 or a.fwin < 3 or not 0 < a.chan_frac <= 1 or not 0 < a.sub_frac <= 1:
        p.error('need --rad-max > 1, --max-iter >= 1, --fwin >= 3, 0 < --chan/sub-frac <= 1')
    if not 0.2 <= a.strictness <= 5 or (a.pass_strictness is not None and not 0.2 <= a.pass_strictness <= 5):
        p.error('strictness must be within 0.2 .. 5')
    if a.std and a.std.lower() == 'none':
        a.std = None
    apply_strictness(a)
    srcs = []
    for pat in a.inputs:
        hits = sorted(glob.glob(pat)) or ([pat] if Path(pat).exists() else [])
        if not hits:
            p.error(f'no input matches {pat}')
        srcs += [Path(h) for h in hits if Path(h).is_file() and Path(h) not in srcs]
    stems = [out_name(s, Path('.'), a.ext)[1].name for s in srcs]
    if len(set(stems)) != len(stems):
        p.error('two inputs map to the same output name; process them into separate --outdir')
    if a.std and a.std != 'auto':
        reference_path = Path(a.std).expanduser().resolve()
        srcs = [src for src in srcs if src.resolve() != reference_path]
    if not srcs:
        p.error('no input archives after excluding the reference')
    a.outdir.mkdir(parents=True, exist_ok=True)
    for category in ('passed', 'failed', 'recheck'):
        (a.outdir / category).mkdir(exist_ok=True)
    total_inputs = len(srcs)
    if not a.force:
        pending = []
        for src in srcs:
            existing = completed_output(src, a)
            if existing:
                print(f'跳过已完成：{src.name} ({existing.parent.name})', flush=True)
            else:
                pending.append(src)
        srcs = pending
    print(f'断点续跑：输入 {total_inputs} 条，已完成跳过 {total_inputs - len(srcs)} 条，待处理 {len(srcs)} 条。', flush=True)
    if a.jobs <= 0:
        a.jobs = auto_jobs(srcs)
    print(f'rfizap: {len(srcs)} archives, {a.jobs} parallel job(s), strictness: zap '
          f'{"auto (0.3..5)" if a.auto_strictness else format(a.strictness, "g")}, verify {a.pass_strictness:g}', flush=True)
    print('计时：本条为工作进程开始处理到完成的实际耗时（含读写和绘图，不含排队）；'
          '单条平均为已完成各条实际耗时的平均；并行处理的耗时会重叠。', flush=True)
    rows = []
    counts = dict(pass_count=0, failed_count=0, recheck_count=0, errors=0)
    runtime_total = 0.0
    def completed(src, report):
        nonlocal runtime_total
        report['batch_elapsed_s'] = time.perf_counter() - batch_started
        rows.append(report)
        key = ('errors' if report['status'] == 'error' else
               'pass_count' if report.get('verdict') == 'pass' else
               'recheck_count' if report.get('verdict') == 'need_recheck' else 'failed_count')
        counts[key] += 1
        runtime_total += report['runtime_s']
        print_row(len(rows), len(srcs), src, report)
        done = len(rows)
        print(f"    进度：已完成 {done}/{len(srcs)}；"
              f"passed {counts['pass_count']} ({counts['pass_count'] / done:.1%})；"
              f"failed {counts['failed_count']} ({counts['failed_count'] / done:.1%})；"
              f"error {counts['errors']} ({counts['errors'] / done:.1%})；"
              f"need recheck {counts['recheck_count']} ({counts['recheck_count'] / done:.1%})"
              f"（比例按已处理 {done} 条计算）", flush=True)
        average = runtime_total / done
        print(f"    用时：本条 {report['runtime_s']:.1f} 秒；"
              f"截至目前单条平均 {average:.1f} 秒；"
              f"累计总用时 {report['batch_elapsed_s']:.1f} 秒"
              f"（已完成 {len(rows)} 条，含错误）", flush=True)
    interrupted = False
    batch_error = False
    executor = None
    try:
        if a.jobs > 1 and srcs:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            executor = ProcessPoolExecutor(a.jobs)
            futures = {executor.submit(run_one, src, a): src for src in srcs}
            for future in as_completed(futures):
                completed(futures[future], future.result())
        else:
            for src in srcs:
                completed(src, run_one(src, a))
    except KeyboardInterrupt:
        interrupted = True
        print('\n已中断：停止当前任务；再次使用相同输出目录运行，将自动跳过已完成文件。', flush=True)
    except Exception as exc:
        batch_error = True
        print(f'批处理停止：{type(exc).__name__}: {exc}；重新运行可继续。', file=sys.stderr)
    finally:
        if executor is not None:
            if interrupted or batch_error:
                # Python 3.10 has no public terminate_workers API. Stop running
                # workers before shutdown, so Ctrl+C does not wait for all queued work.
                for worker in list(getattr(executor, '_processes', {}).values()):
                    if worker.is_alive():
                        worker.terminate()
            executor.shutdown(wait=True, cancel_futures=True)
    summary = a.outdir / (time.strftime('rfizap_summary_%Y%m%d_%H%M%S_') + f'{time.time_ns()}.csv')
    cols = ['input', 'verdict', 'score', 'threshold', 'status', 'output', 'nsub', 'nchan',
            'rfi_fraction_of_usable', 'zapped_fraction_total', 'whole_channels_n', 'whole_subints_n',
            'single_cells', 'runtime_s', 'batch_elapsed_s', 'selected_strictness', 'prominence_points', 'flatness_points', 'cleanliness_points', 'snr_points', 'baseline_to_peak', 'snr_input', 'snr_output', 'z_pulse', 'z_a_to_b', 'z_b_to_a', 'verification_method', 'evidence_axis', 'evidence_scope', 'evidence_subint', 'warnings']
    with open(summary, 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            arc = r.get('archive', {})
            q = r.get('quality', {})
            assessment = q.get('weighted_quality', {})
            points = assessment.get('contributions', {})
            w.writerow(dict(r, prominence_points=points.get('prominence'),
                            flatness_points=points.get('flatness'), cleanliness_points=points.get('cleanliness'),
                            snr_points=points.get('snr'), baseline_to_peak=(assessment.get('measurements') or {}).get('baseline_to_peak'),
                            selected_strictness=r.get('strictness', {}).get('zap'), nsub=arc.get('nsub'), nchan=arc.get('nchan'),
                            score=q.get('score'), threshold=q.get('threshold'),
                            z_pulse=q.get('z_pulse'), z_a_to_b=q.get('z_a_to_b'), z_b_to_a=q.get('z_b_to_a'),
                            verification_method=q.get('verification_method'),
                            evidence_axis=q.get('evidence_axis'), evidence_scope=q.get('evidence_scope'),
                            evidence_subint=q.get('evidence_subint'),
                            whole_channels_n=count_ranges(r.get('whole_channels', '')),
                            whole_subints_n=count_ranges(r.get('whole_subints', '')),
                            snr_input=r.get('snr', {}).get('input'), snr_output=r.get('snr', {}).get('output'),
                            warnings='; '.join(r.get('warnings', []))))
    nerr = counts['errors']
    print(f"{counts['pass_count']} passed, {counts['failed_count']} failed verification, {counts['recheck_count']} need recheck, {nerr} errors "
          f'(strictness: zap {"auto per file" if a.auto_strictness else format(a.strictness, "g")}, verify {a.pass_strictness:g})')
    elapsed = time.perf_counter() - batch_started
    average = runtime_total / len(rows) if rows else 0.0
    print(f'用时汇总：总用时 {elapsed:.1f} 秒（实际经过时间）；单条平均用时 {average:.1f} 秒；'
          f'共 {len(rows)} 条（含错误）', flush=True)
    print(f'summary: {summary}')
    if interrupted:
        return 130
    if batch_error:
        return 1
    if a.check:
        from rficheck import review
        try:
            review(a.outdir / 'recheck', validate_directory=False)
        except KeyboardInterrupt:
            return 130
        except (OSError, RuntimeError, ValueError) as exc:
            print(f'rficheck: {exc}', file=sys.stderr)
            return 1
    return int(nerr > 0)


def count_ranges(text):
    n = 0
    for part in (text or '').split():
        lo, _, hi = part.partition('-')
        n += int(hi) - int(lo) + 1 if hi else 1
    return n


def print_row(i, n, src, r):
    if r['status'] == 'error':
        print(f'[{i}/{n}] {src.name}: ERROR {r["warnings"][0]}', flush=True)
        return
    automatic = r.get('automatic_strictness')
    if automatic:
        reasons = {
            'insufficient_retained_data': '保留数据不足',
            'baseline_unavailable': '无法评估背景',
            'baseline_not_flat': '背景不够平稳',
            'offpulse_outliers': '背景异常尖峰过多',
            'correlated_background': '背景宽带相关性过强',
            'insufficient_pulse_evidence': '必要的时间或频段支持不足',
            'z_a_to_b_weak': 'A 确定的窗口在 B 中信号不足',
            'z_b_to_a_weak': 'B 确定的窗口在 A 中信号不足',
            'half_pulse_windows_disagree': '两半独立脉冲窗口相位不一致',
            'pulse_window_not_detected': '未可靠识别脉冲窗口',
            'periodic_baseline_above_2_percent': '明显的规律基线振荡周期超过整周期2%，需复查',
            'baseline_rms_above_20_percent': '基线 RMS 超过主脉冲高度20%，强制失败',
            'baseline_rms_at_least_10_percent': '基线 RMS 达到主脉冲高度10%，需复查',
            'baseline_rms_at_least_review_limit': '基线 RMS 达到配置的复查门限，需复查',
            'baseline_rms_above_fail_limit': '基线 RMS 超过配置的失败门限，强制失败',
            'baseline_rms_above_60_percent': '基线 RMS 超过主脉冲高度60%，强制失败',
            'quality_unavailable': '无法测量主脉冲或基线',
            'baseline_rms_at_least_50_percent': '基线 RMS 达到主脉冲高度50%，需复查',
            'baseline_rms_at_least_70_percent': '基线 RMS 达到主脉冲高度70%，强制失败',
        }
        lines = [f"[{i}/{n}] {src.name}: AUTO 倍率试算（按倍率顺序列出，PASS 表示满足自动候选条件）"]
        for trial in automatic['trials']:
            feature = trial.get('verification_feature', 'z_pulse')
            score = trial.get('verification_score', trial['quality'].get(feature))
            score_text = f'{score:.1f}' if score is not None and np.isfinite(score) else '无效'
            verdict = verdict_label(result_verdict(score, trial['eligible'], trial['quality']))
            selected = '  [最终选用]' if trial['strictness'] == automatic['selected_strictness'] else ''
            line = (f"    k={trial['strictness']:g}: {verdict}  "
                    f"{feature} {score_text} / {trial['verification_threshold']:.1f}  "
                    f"保留 {trial['retained_fraction']:.1%}{selected}")
            if trial.get('rejection_reasons'):
                line += '  原因：' + '；'.join(reasons.get(reason, reason)
                                              for reason in trial['rejection_reasons'])
            lines.append(line)
        print('\n'.join(lines), flush=True)
    q = r.get('quality', {})
    final_label = '最终结果：' if automatic else ''
    print(f"[{i}/{n}] {src.name}: {final_label}{verdict_label(result_verdict(q.get('score'), r['verdict'] == 'pass', q))} (score {q.get('score', float('nan')):.1f}"
          f" / {q.get('threshold', float('nan')):.1f})  RFI {r['rfi_fraction_of_usable'] or 0:.1%} of usable, "
          f"zapped {r['zapped_fraction_total']:.1%} of all cells "
          f"({count_ranges(r['whole_channels'])} chan, {count_ranges(r['whole_subints'])} subint, "
          f"{r['single_cells']} cells)  S/N {r['snr']['input']:.1f} -> {r['snr']['output']:.1f}  "
          f"{r['runtime_s']:.1f}s  k={r['strictness']['zap']:g}", flush=True)
    assessment = q.get('weighted_quality')
    if assessment:
        weights = assessment.get('weights', QUALITY_WEIGHTS)
        percentages = ' / '.join(f'{100 * weights[name]:g}%' for name in QUALITY_WEIGHTS)
        print(f'    综合评分（{percentages}）：' + '，'.join(
            f'{name}={value:.2f}' for name, value in assessment['contributions'].items()), flush=True)
        measurement = assessment.get('measurements')
        if measurement:
            print(f"    基线 RMS / 主脉冲高度 = {measurement['baseline_to_peak']:.1%}", flush=True)
            ripple = measurement.get('periodic_baseline', {})
            if ripple.get('detected'):
                print(f"    周期性基线振荡：周期 {ripple['period_fraction']:.2%}，振幅/主脉冲 {ripple['amplitude_to_peak']:.1%}；需复查", flush=True)
    if q.get('verification_method') == 'pulse':
        def number(key):
            value = q.get(key)
            return f'{value:.3f}' if value is not None else '无效'
        print(f"    pulse check: A->B={number('z_a_to_b')}, B->A={number('z_b_to_a')}, "
              f"phase gap={number('pulse_phase_gap')}, tolerance={number('pulse_phase_tolerance')}; "
              f"support={q.get('evidence_axis')}/{q.get('evidence_scope')}, subint={q.get('evidence_subint')}", flush=True)
        if q.get('evidence_rejection_reasons'):
            print('    pulse check: unmet requirements: ' + '; '.join(q['evidence_rejection_reasons']), flush=True)
    for w in r['warnings']:
        print(f'    warning: {w}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
