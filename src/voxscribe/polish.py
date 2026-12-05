"""Volume polish for cleaned speech: leveler, loudness normalisation and peak limiter.

Everything is vectorised NumPy/SciPy (no per-sample Python loops) and works block by block,
in place when asked, so an hour-long recording needs only one extra copy at most.

The loudness measurement follows ITU-R BS.1770-4 (the same K-weighting filters and gating
that ``pyloudnorm`` uses), for mono audio.
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d

TARGET_LUFS = -14.0  # YouTube's reference loudness
MAX_BOOST_DB = 24.0
# Extra gain allowed on top of the first loudness step to make up for what the limiter
# takes back. Beyond this, speech would be audibly squashed, so it ends up a little
# quieter than the target instead.
MAX_TOPUP_DB = 6.0
CEILING_DBFS = -1.0

_BLOCK = 1 << 22  # samples handled at once by the block-wise helpers


def _float32(x: np.ndarray, inplace: bool) -> np.ndarray:
    """The array to work on: ``x`` itself when allowed (and already float32), else a copy."""
    if inplace and isinstance(x, np.ndarray) and x.dtype == np.float32 and x.flags.writeable:
        return x
    return np.array(x, dtype=np.float32, copy=True)


def _hop_sums(x: np.ndarray, hop: int) -> np.ndarray:
    """Sum of squares of every complete ``hop`` of samples, computed block by block."""
    hops = x.size // hop
    sums = np.empty(hops)
    step = max(1, _BLOCK // hop)
    for a in range(0, hops, step):
        b = min(hops, a + step)
        seg = x[a * hop : b * hop].astype(np.float64)
        sums[a:b] = np.square(seg).reshape(b - a, hop).sum(axis=1)
    return sums


# ----------------------------------------------------------------------- leveler
def level(
    x: np.ndarray, sr: int, amount: float = 0.7, max_db: float = 6.0, inplace: bool = False
) -> np.ndarray:
    """Gently even out the volume of speech (never boosts the noise floor in pauses)."""
    out = _float32(x, inplace)
    hop = int(0.1 * sr)
    win = 4 * hop
    n = out.size
    if n < win:
        return out
    # RMS envelope in dB: 400 ms windows every 100 ms.
    c = np.concatenate([[0.0], np.cumsum(_hop_sums(out, hop))])
    power = (c[4:] - c[:-4]) / win
    starts = np.arange(power.size) * hop
    env = 10 * np.log10(np.maximum(power, 1e-12))
    speech = env > max(-60.0, float(np.percentile(env, 95)) - 35.0)
    if not speech.any():
        return out
    target = float(np.median(env[speech]))
    gain_db = np.zeros_like(env)
    gain_db[speech] = np.clip(amount * (target - env[speech]), -max_db, max_db)
    gain_db = uniform_filter1d(gain_db, size=max(1, round(1.0 / 0.1)), mode="nearest")
    centers = starts + win / 2
    for a in range(0, n, _BLOCK):
        b = min(n, a + _BLOCK)
        g = np.interp(np.arange(a, b), centers, gain_db)
        out[a:b] *= (10 ** (g / 20)).astype(np.float32)
    return out


# --------------------------------------------------------------------- loudness
def _k_weighting_sos(sr: int) -> np.ndarray:
    """Biquad coefficients of the BS.1770 K-weighting filter for any sample rate.

    Designed with the bilinear transform from the analogue prototype parameters (the
    ones that reproduce the coefficients printed in the standard exactly at 48 kHz).
    """
    # Stage 1: high-frequency shelf (head model).
    f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = np.tan(np.pi * f0 / sr)
    vh = 10 ** (gain_db / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = [
        (vh + vb * k / q + k * k) / a0,
        2 * (k * k - vh) / a0,
        (vh - vb * k / q + k * k) / a0,
        1.0,
        2 * (k * k - 1) / a0,
        (1 - k / q + k * k) / a0,
    ]
    # Stage 2: RLB high-pass.
    f0, q = 38.13547087613982, 0.5003270373238773
    k = np.tan(np.pi * f0 / sr)
    a0 = 1 + k / q + k * k
    rlb = [1.0, -2.0, 1.0, 1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return np.asarray([shelf, rlb], dtype=np.float64)


def integrated_loudness(x: np.ndarray, sr: int) -> float:
    """Integrated loudness in LUFS (BS.1770-4, mono). ``-inf`` for silence."""
    x = np.asarray(x)
    n = x.size
    if n == 0:
        return float("-inf")
    sos = _k_weighting_sos(sr)
    hop = int(0.1 * sr)  # 400 ms blocks every 100 ms = 75 % overlap
    win = 4 * hop
    if n < win:  # shorter than one block: measure all of it as a single block
        z = signal.sosfilt(sos, x.astype(np.float64))
        block_power = np.array([np.mean(z * z)])
    else:
        hops = n // hop
        sums = np.empty(hops)
        zi = np.zeros((sos.shape[0], 2))
        step = max(1, _BLOCK // hop)
        for a in range(0, hops, step):  # the filter state carries across blocks
            b = min(hops, a + step)
            seg = x[a * hop : b * hop].astype(np.float64)
            z, zi = signal.sosfilt(sos, seg, zi=zi)
            sums[a:b] = np.square(z).reshape(b - a, hop).sum(axis=1)
        c = np.concatenate([[0.0], np.cumsum(sums)])
        block_power = (c[4:] - c[:-4]) / win
    with np.errstate(divide="ignore"):
        loud = -0.691 + 10 * np.log10(block_power)
    keep = loud >= -70.0  # absolute gate
    if not keep.any():
        return float("-inf")
    rel = -0.691 + 10 * np.log10(block_power[keep].mean()) - 10.0  # relative gate
    keep &= loud > rel
    if not keep.any():
        return float("-inf")
    return float(-0.691 + 10 * np.log10(block_power[keep].mean()))


def normalize_loudness(
    x: np.ndarray,
    sr: int,
    target: float = TARGET_LUFS,
    max_boost_db: float = MAX_BOOST_DB,
    inplace: bool = False,
) -> np.ndarray:
    """Apply one gain so the integrated loudness hits ``target`` (boost capped at +24 dB)."""
    out = _float32(x, inplace)
    lufs = integrated_loudness(out, sr)
    if np.isfinite(lufs):
        out *= np.float32(10 ** (min(target - lufs, max_boost_db) / 20))
    return out


# ------------------------------------------------------------------------ limiter
def _true_peak(x: np.ndarray) -> np.ndarray:
    """Per-sample true-peak estimate from a 4x oversampled signal."""
    n = x.size
    peak = np.empty(n, dtype=np.float32)
    pad = 256  # context so the interpolation filter is accurate at block edges
    for a in range(0, n, _BLOCK // 4):
        b = min(n, a + _BLOCK // 4)
        lo, hi = max(0, a - pad), min(n, b + pad)
        up = np.abs(signal.resample_poly(x[lo:hi].astype(np.float64), 4, 1))
        up = up[(a - lo) * 4 : (b - lo) * 4].reshape(-1, 4).max(axis=1)
        peak[a:b] = np.maximum(up, np.abs(x[a:b]))
    return peak


def limit(
    x: np.ndarray, sr: int, ceiling_dbfs: float = CEILING_DBFS, inplace: bool = False
) -> np.ndarray:
    """Peak limiter: keeps the true peak at or below ``ceiling_dbfs``.

    Works block by block. Each block sees enough untouched audio on both sides that the
    result is the same as processing the whole recording at once.
    """
    out = _float32(x, inplace)
    n = out.size
    if n == 0:
        return out
    ceiling = 10 ** (ceiling_dbfs / 20)
    w = max(1, int(0.02 * sr))
    ctx = 2 * w + 512  # covers both filters plus the oversampling filter's reach
    prev_tail = out[:0].copy()  # untouched samples just before the current block
    for a in range(0, n, _BLOCK):
        b = min(n, a + _BLOCK)
        lo, hi = max(0, a - ctx), min(n, b + ctx)
        region = np.concatenate([prev_tail, out[a:hi]])  # all of it still unprocessed
        prev_tail = out[max(0, b - ctx) : b].copy()
        peak = _true_peak(region)
        if float(peak.max()) <= ceiling:
            continue  # nothing to limit here
        g = np.minimum(1.0, ceiling / np.maximum(peak, 1e-9)).astype(np.float32)
        g = minimum_filter1d(g, 2 * w + 1)  # look-ahead and hold ...
        g = uniform_filter1d(g, w + 1)  # ... then a smooth release; stays <= required gain
        out[a:b] *= g[a - lo : b - lo]
    np.clip(out, -ceiling, ceiling, out=out)
    return out


# ------------------------------------------------------------------------- chain
def even_out(
    x: np.ndarray,
    sr: int,
    target: float = TARGET_LUFS,
    max_boost_db: float = MAX_BOOST_DB,
    inplace: bool = False,
) -> np.ndarray:
    """Leveler, then loudness normalisation to ``target`` with the peak limiter.

    Limiting lowers the loudness of speech with strong peaks, so the level is measured
    again after limiting and topped up until it is within 0.2 LU of the target. Each top-up
    is scaled by how much loudness the previous one actually added (a secant step), which
    converges in a few passes even when the limiter takes back most of the gain. Top-ups
    are capped at ``MAX_TOPUP_DB`` so very peaky audio is never squashed to reach the target.
    """
    out = level(x, sr, inplace=inplace)
    lufs = integrated_loudness(out, sr)
    boost = 0.0  # total gain applied, kept under max_boost_db
    cap = max_boost_db  # becomes "first step + MAX_TOPUP_DB" after the first step
    slope = 1.0  # loudness gained per dB of gain (1.0 when nothing is limited)
    for i in range(8):
        if not np.isfinite(lufs) or abs(target - lufs) <= 0.2:
            break
        step = min((target - lufs) / slope, cap - boost)
        if abs(step) < 0.01:
            break  # a cap was reached
        boost += step
        if i == 0:
            cap = min(max_boost_db, boost + MAX_TOPUP_DB)
        out *= np.float32(10 ** (step / 20))
        limit(out, sr, inplace=True)
        new = integrated_loudness(out, sr)
        slope = float(np.clip((new - lufs) / step, 0.1, 1.0))
        lufs = new
    return limit(out, sr, inplace=True)  # always enforce the ceiling, even with no gain change
