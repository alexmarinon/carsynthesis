"""RPM tracker.

Pass 1 follows the strongest repeat period of the sound with no interpretation, recording every jump.
Pass 2 decides once per clip how many times each followed stretch repeats per engine cycle (its label), so that
engine speed is continuous across jumps and fits what car.yaml says about the engine and the clip.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy import interpolate, ndimage, signal, sparse

VERSION = "17"

SR_A = 12000
HOP_S = 0.01
HOP = int(round(HOP_S * SR_A))
BINS_PER_OCT = 72
STEP = np.log(2.0) / BINS_PER_OCT
PERIODS_PER_WINDOW = 8
MIN_WIN, MAX_WIN = 256, 4096
P_MIN, P_MAX = 8.0, 1020.0
PERIODS = P_MIN * np.exp(STEP * np.arange(int(np.log(P_MAX / P_MIN) / STEP) + 1))
FRAMES_PER_WINDOW = 16
CHIRP_RATES = (0.0, 4.0, -4.0, 9.0, 15.0)      # d ln(rpm) / dt tried per window, 1/s
MAX_WARP = 0.8
SUB_DIVISORS = (2, 3, 5, 7)
BLOCK = 1024

SAL_FLOOR = 0.06              # median salience of the followed period over SAL_SPAN frames below which a frame is
SAL_FULL = 0.10               # not reported (broadband noise stays under it, engines over it); full confidence
SAL_SPAN = 25
SILENCE_DB = -35.0
FIRED_DB = 6.0                # idle and cold start: the engine runs where the level stays within this of its idle
FIRED_HOLD_S = 1.0            # level for this long, dips shorter than FIRED_GAP_S aside
FIRED_GAP_S = 0.3
VOICE_Z = 2.0
VOICE_SWITCH = 5.0

RISE_PER_S = 3.0             # as a fraction of redline per second
FALL_PER_S = 3.0             # d ln(period) / dt
MAX_RISE_LOG_PER_S = 15.0
JUMP_COST = 0.3
STEP_COST = 0.02

MIN_SEG = 5
FIT_FRAMES = 8
EXTRAP_FRAMES = 3
MAX_SLOPE = 12.0
LINK_SIGMA = 0.05
LINK_CAP = 2.0
LINK_Z_WEIGHT = 1            # 1: a link counts for less when either segment is barely more periodic than noise
ANCHOR_SIGMA = 0.08
LINK_RISE = 8.0
LINK_FALL = 4.0
TIGHT_GAP_S = 0.12
RANGE_SIGMA = 0.10
RATIO_LOOK = 5
RATIO_REACH = 6
RATIO_MIN_SAL = 0.03
RATIO_REL = 0.4
RATIO_MIN_LOG = 0.2
RATIO_SIGMA = 0.03

LABELS_PER_CYL = 4            # labels run from 1 (once per cycle) to this many times the cylinder count
AMBIGUOUS_COST = 1.0
MANY_SWITCHES = 4
RARE_ORDER = 0.1              # label_prior at or below which an order that is no harmonic of the firing rate is
                              # one the engine rarely produces
IDLE_PULL = 0.5               # idle: cost per octave between the reading and the stated idle. Small against the cost
                              # of leaving the idle band or of a rarer order; it decides between readings they rate alike
IDLE_SPAN = (0.5, 2.5)        # an engine at idle, cold or fast idle included, runs within these multiples of its
                              # warm idle; a reading outside them is not an idle whatever the tracker prefers
GUIDE_AT_S = 0.05             # guide: within this time of an anchor the reading is held to the curve within about
GUIDE_SIGMA = 0.05            # this many octaves. Elsewhere the curve is only an interpolation: it is held within
GUIDE_LOOSE = 0.5             # this many octaves, at a cost per frame of at most
GUIDE_FAR = 0.05              # this, so that between anchors the continuity of the RPM decides
GUIDE_STEP = 0.03             # between frames the RPM moves by about this many octaves; a step in it costs at most
GUIDE_JUMP = 6.0              # this much, so a slip of the period follower does not drag the reading along
GUIDE_REACH = 0.2             # a reading further from the curve than this many octaves, plus this many per second
GUIDE_DRIFT = 1.0             # away from the nearest anchor (at most one octave more), is dropped and stays dropped
GUIDE_FILL_S = 0.1            # a frame this near an anchor in which the period could not be followed, lying between
GUIDE_FILL_CONF = 0.4         # frames in which it could, takes the RPM of the curve itself; every frame this near an
                              # anchor has at least this confidence
ANCHOR_REACH_S = 0.2          # an anchor counts where the engine is tracked within this time of it; the track answers
                              # it with its nearest value there,
ANCHOR_MISS = 0.08            # and misses it when that is further off than this many octaves
FIRE_SPIKE_S = 0.1            # cold start: tracked frames this soon after the fire that end in a step of over
FIRE_STEP = 0.25              # this much in ln(rpm) are the run-up, read at a wrong order, and are dropped
LEVEL_CUT_S = 1.0             # report it when the level rule drops more than this of frames tracked at idle RPM

DRAFT_SR = 6000               # draft of a guide: every frame is scored at RPMs DRAFT_BINS to the octave and at these
DRAFT_HOP_S = 0.02            # chirp rates, d ln(rpm) / dt in 1/s
DRAFT_BINS = 60
DRAFT_RATES = np.array([-6.0, -4.0, -2.5, -1.2, 0.0, 1.2, 2.5, 4.5, 7.0, 10.0, 14.0])
DRAFT_WINDOWS = ((0.44, 1500.0), (0.24, 3000.0), (0.15, np.inf))   # seconds of sound, up to this RPM: long where the
DRAFT_BLEND = 0.25            # lines lie close together; one gives way to the next over this much in ln(rpm)
DRAFT_WHITEN_HZ = 120.0       # lines are measured against the mean of the spectrum over this width
DRAFT_TOP_HZ = 2200.0
DRAFT_FIRE = (3.0, 2.8, 2.3)  # weights of the lines of an RPM: the first, the second and the higher firing lines;
DRAFT_HALFWAY = (-1.0, 2.0)   # the cycle lines halfway between firing lines, with the cylinders in one row (strong
DRAFT_CYCLE = 4.8             # ones speak for half the RPM there) and in two; the other cycle lines;
DRAFT_GAPS = (-1.4, -5.1)     # the gaps beside firing lines and beside cycle lines. Fitted to clips of known RPM
DRAFT_STILL = -0.5            # per ln(rpm / idle) where the RPM of a rev or sweep stands still: there it mostly idles
DRAFT_SLIP = 1.0              # cost of moving by a bin more or less than the chirp rate says, times the bins squared,
DRAFT_TURN = 2.0              # and of a change of the chirp rate by 1/s
DRAFT_PIN = (0.03, 8.0, 0.2)  # anchors: ln(rpm) the draft may be off at one, plus this per second away, for this long
DRAFT_POINT_S = 0.1           # a point of the draft this often; left out where a line over at most DRAFT_LINE_S
DRAFT_LINE_S = 0.5            # passes within DRAFT_STRAIGHT in ln(rpm)
DRAFT_STRAIGHT = 0.015


# ---------------------------------------------------------------------------------------------- period salience

def front_end(y: np.ndarray, sr: int) -> list:
    """Two views of the recording at SR_A: the low band itself, and the loudness envelope of the high band."""
    y = np.asarray(y, np.float64)
    nyq = sr / 2
    low = signal.sosfiltfilt(signal.butter(4, [20.0 / nyq, 1000.0 / nyq], "band", output="sos"), y)
    high = signal.sosfiltfilt(signal.butter(4, [1000.0 / nyq, min(8000.0, 0.9 * nyq) / nyq], "band", output="sos"), y)
    env = np.abs(signal.hilbert(high))
    g = np.gcd(sr, SR_A)
    chans = [signal.resample_poly(c, SR_A // g, sr // g) for c in (low, env)]
    hp = signal.butter(2, 20.0 / (SR_A / 2), "high", output="sos")
    return [signal.sosfiltfilt(hp, c).astype(np.float32) for c in chans]


def _frames(x: np.ndarray, win: int, centres: np.ndarray, rate, sr: int = SR_A) -> np.ndarray:
    """Windows of `win` samples around `centres`. With a chirp rate each window is read on a warped clock on which
    an engine speeding up at that rate keeps a constant period."""
    tau = (np.arange(win) - win / 2) / sr
    rate = np.broadcast_to(np.asarray(rate, np.float64), centres.shape)
    if not np.any(rate):
        idx = centres[:, None] + np.arange(win)[None, :] - win // 2
        return x[np.clip(idx, 0, len(x) - 1)] * ((idx >= 0) & (idx < len(x)))
    a = rate[:, None]
    safe = np.where(a == 0, 1.0, a)
    t = np.where(a == 0, tau[None, :], np.log1p(np.clip(safe * tau[None, :], -0.95, None)) / safe)
    pos = centres[:, None] + t * sr
    i = np.floor(pos).astype(np.int64)
    f = (pos - i).astype(np.float32)
    ok = (i >= 0) & (i < len(x) - 1)
    i = np.clip(i, 0, len(x) - 2)
    return (x[i] * (1 - f) + x[i + 1] * f) * ok


def acf(x: np.ndarray, win: int, centres: np.ndarray, rate=0.0, whiten_bins: int = 0) -> np.ndarray:
    """Normalised autocorrelation of each window, from the magnitude (not power) spectrum so that one loud
    resonance does not decide the result; corrected for the taper."""
    w = np.hanning(win).astype(np.float32)
    nfft = sfft.next_fast_len(win + win // 2 + 2, real=True)
    lags = win // 2 + 2
    mag = np.abs(sfft.rfft(_frames(x, win, centres, rate) * w, nfft))
    if whiten_bins:
        env = ndimage.uniform_filter1d(mag, max(3, int(whiten_bins * nfft / (2 * win))), axis=1)
        mag = mag / (env + 1e-3 * env.mean(1, keepdims=True) + 1e-12)
    r = sfft.irfft(mag, nfft)[:, :lags]
    bias = sfft.irfft(np.abs(sfft.rfft(w, nfft)) ** 2, nfft)[:lags]
    r = r / np.maximum(bias / bias[0], 0.1)
    return r / np.maximum(r[:, :1], 1e-12)


def _comb(r: np.ndarray, period: np.ndarray, max_lag: float, per_row: bool = False) -> np.ndarray:
    """Mean autocorrelation at the multiples of each period that fit below max_lag. r: [frames, lags].
    per_row: period[i] belongs to r[i]; otherwise every period is scored on every row."""
    k_max = np.maximum(1, np.floor(max_lag / period)).astype(int)
    kk = np.arange(1, k_max.max() + 1)
    lags = period[:, None] * kk[None, :]
    weight = (kk[None, :] <= k_max[:, None]) / k_max[:, None]
    i = np.clip(np.floor(lags).astype(int), 0, r.shape[-1] - 2)
    f = lags - i
    if per_row:
        rows = np.arange(len(period))[:, None]
        return ((r[rows, i] * (1 - f) + r[rows, i + 1] * f) * weight).sum(-1)
    return ((r[:, i] * (1 - f) + r[:, i + 1] * f) * weight).sum(-1)


def _window_for(periods: np.ndarray) -> np.ndarray:
    return np.clip(2 ** np.ceil(np.log2(PERIODS_PER_WINDOW * periods)).astype(int), MIN_WIN, MAX_WIN)


def _widen(r: np.ndarray) -> np.ndarray:
    """Max-filter over a lag span proportional to the lag, so the period grid cannot step over a narrow peak."""
    out = r.copy()
    lo = 4
    while lo < r.shape[1]:
        hi = min(2 * lo, r.shape[1])
        width = 2 * int(STEP * hi / 2) + 1
        if width > 1:
            a = max(0, lo - width)
            out[:, lo:hi] = ndimage.maximum_filter1d(r[:, a:hi + width], width, axis=1)[:, lo - a:lo - a + hi - lo]
        lo = hi
    return out


def period_salience(chans: list, n: int) -> np.ndarray:
    """How strongly the sound repeats with each period of PERIODS, per frame.

    A period scores the mean autocorrelation at its multiples, less the best score of a whole fraction of it: the
    shortest period that fits wins, not its multiples. Each window is tried on several warped clocks and the best
    kept, so the repeat is still seen while the engine speed is changing quickly."""
    win_for = _window_for(PERIODS)
    out = np.zeros((n, len(PERIODS)), np.float32)
    for win in np.unique(win_for):
        sel = win_for == win
        p = PERIODS[sel]
        step = max(1, win // (FRAMES_PER_WINDOW * HOP))
        frames = np.arange(0, n + step - 1, step)
        best = np.full((len(frames), len(p)), -np.inf, np.float32)
        for a in range(0, len(frames), BLOCK):
            blk = frames[a:a + BLOCK]
            for rate in CHIRP_RATES:
                if abs(rate) * win / SR_A / 2 > MAX_WARP:
                    continue
                r = _widen(sum(acf(x, win, blk * HOP, rate) for x in chans) / len(chans))
                sub = np.max([_comb(r, p / d, win // 2) for d in SUB_DIVISORS], axis=0)
                best[a:a + BLOCK] = np.maximum(best[a:a + BLOCK], _comb(r, p, win // 2) - np.maximum(sub, 0))
        pos = np.arange(n) / step
        i = np.minimum(pos.astype(int), max(len(frames) - 2, 0))
        f = (pos - i)[:, None] if len(frames) > 1 else 0.0
        out[:, sel] = best[i] * (1 - f) + best[np.minimum(i + 1, len(frames) - 1)] * f
    return out


def quiet_frames(x: np.ndarray, n: int) -> np.ndarray:
    rms = np.sqrt(np.convolve(x.astype(np.float64) ** 2, np.ones(2 * HOP) / (2 * HOP), "same")[::HOP][:n] + 1e-20)
    return rms < 10 ** (SILENCE_DB / 20) * np.percentile(rms, 95)


def running_span(x: np.ndarray, rpm: np.ndarray, ref: np.ndarray) -> tuple:
    """(first, end) frames between which the engine of an idle or cold-start clip runs. A fan, a hum or the starter
    repeats as steadily as an idling engine does, so they are told apart by level: the engine runs from the first
    to the last stretch of FIRED_HOLD_S that stays within FIRED_DB of the level of the `ref` frames."""
    n, hold = len(rpm), int(FIRED_HOLD_S / HOP_S)
    if ref.sum() < hold:
        return 0, n
    rms = np.sqrt(np.convolve(x.astype(np.float64) ** 2, np.ones(2 * HOP) / (2 * HOP), "same")[::HOP][:n] + 1e-20)
    db = ndimage.median_filter(20 * np.log10(rms), int(FIRED_GAP_S / HOP_S) | 1, mode="reflect")
    up = db >= np.median(db[ref]) - FIRED_DB

    def first(u):
        start = 0
        for i in range(n):
            if not u[i]:
                start = i + 1
            elif i + 1 - start >= hold:
                return start
        return None

    a = first(up)
    return (0, n) if a is None else (a, n - first(up[::-1]))


def refine(chans: list, period: np.ndarray, rate: np.ndarray):
    """Sharpen each tracked period on the whitened autocorrelation, and score how much better the sound repeats
    at it than at unrelated nearby periods (z-score)."""
    n = len(period)
    fine = np.linspace(-1.2, 1.2, 25) * STEP
    probe = np.array([0.87, 0.91, 0.94, 1.06, 1.09, 1.13])
    out, z = period.copy(), np.zeros(n)
    win_for = _window_for(period)
    for win in np.unique(win_for):
        every = np.flatnonzero(win_for == win)
        for b in range(0, len(every), BLOCK):
            sel = every[b:b + BLOCK]
            a = np.clip(rate[sel], -MAX_WARP * 2 * SR_A / win, MAX_WARP * 2 * SR_A / win)
            r = sum(acf(x, win, sel * HOP, a, 8 * PERIODS_PER_WINDOW) for x in chans) / len(chans)
            c = np.stack([_comb(r, period[sel] * np.exp(d), win // 2, True) for d in fine], 1)
            k = np.clip(np.argmax(c, 1), 1, len(fine) - 2)
            rows = np.arange(len(sel))
            lo, mid, hi = c[rows, k - 1], c[rows, k], c[rows, k + 1]
            shift = np.clip(0.5 * (lo - hi) / np.minimum(lo - 2 * mid + hi, -1e-9), -0.5, 0.5)
            out[sel] = period[sel] * np.exp(fine[k] + shift * (fine[1] - fine[0]))
            ref = np.stack([_comb(r, out[sel] * q, win // 2, True) for q in probe], 1)
            z[sel] = (mid - ref.mean(1)) / (ref.std(1) + 1e-3)
    return out, z


def two_state(evidence: np.ndarray, switch_cost: float) -> np.ndarray:
    """On/off decision with hysteresis: the cheapest two-state path through per-frame log-odds."""
    n = len(evidence)
    acc = np.array([0.0, evidence[0]])
    back = np.zeros((n, 2), int)
    for t in range(1, n):
        stay, swap = acc, acc[::-1] - switch_cost
        back[t] = np.where(stay >= swap, [0, 1], [1, 0])
        acc = np.maximum(stay, swap) + np.array([0.0, evidence[t]])
    state = np.empty(n, int)
    state[-1] = int(np.argmax(acc))
    for t in range(n - 1, 0, -1):
        state[t - 1] = back[t, state[t]]
    return state.astype(bool)


# ------------------------------------------------------------------------------------------- pass 1: the period

def follow(sal: np.ndarray, shrink: np.ndarray, grow: float):
    """Best path through sal[frame, period]. The period may shrink by up to shrink[bin] bins and grow by up to
    `grow` bins per frame; any other move is a jump, costs JUMP_COST and is flagged.
    Returns (bin per frame, jumped[frame] = arrived by a jump)."""
    n, s = sal.shape
    m_dn, m_up = int(np.ceil(shrink.max())), int(np.ceil(grow))
    shifts = np.arange(-m_up, m_dn + 1)
    src = np.arange(s)[None, :] + shifts[:, None]
    allowed = (shifts[:, None] <= shrink[np.clip(src, 0, s - 1)]) & (shifts[:, None] >= -grow) & (src >= 0) & (src < s)
    trans = np.where(allowed, -STEP_COST * STEP * np.abs(shifts)[:, None], -np.inf).astype(np.float32)
    src = np.clip(src, 0, s - 1)
    cols = np.arange(s)
    acc = sal[0].astype(np.float32).copy()
    back = np.zeros((n, s), np.int16)
    jumped = np.zeros((n, s), bool)
    for t in range(1, n):
        cand = acc[src] + trans
        j = np.argmax(cand, 0)
        best = cand[j, cols]
        top = int(np.argmax(acc))
        via_jump = acc[top] - JUMP_COST
        take = via_jump > best
        back[t] = np.where(take, top, src[j, cols])
        jumped[t] = take
        acc = np.where(take, via_jump, best) + sal[t]
    path = np.empty(n, int)
    flag = np.zeros(n, bool)
    path[-1] = int(np.argmax(acc))
    for t in range(n - 1, 0, -1):
        flag[t] = jumped[t, path[t]]
        path[t - 1] = back[t, path[t]]
    return path, flag


def split_segments(voiced: np.ndarray, flag: np.ndarray) -> list:
    """Runs of voiced frames with no jump inside, as (start, stop)."""
    n = len(voiced)
    cut = flag.copy()
    cut[0] = True
    cut[1:] |= voiced[1:] & ~voiced[:-1]
    out = []
    for a in np.flatnonzero(cut & voiced):
        b = a + 1
        while b < n and voiced[b] and not cut[b]:
            b += 1
        if b - a >= MIN_SEG:
            out.append((int(a), int(b)))
    return out


def ridge_ratio(sal: np.ndarray, path: np.ndarray, t: int, lo: int, hi: int):
    """ln(period after / period before) for the jump arriving at frame t, read from frames in [lo, hi) in which the
    ridge left and the ridge joined are both visible at once. None if they are not, or are one and the same."""
    s = sal.shape[1]
    b0, b1 = int(path[t - 1]), int(path[t])
    est = []
    for f in range(max(lo, t - RATIO_LOOK), min(hi, t + RATIO_LOOK)):
        on = int(path[f])
        c = (b1 + on - b0) if f < t else (b0 + on - b1)
        a, b = max(0, c - RATIO_REACH), min(s, c + RATIO_REACH + 1)
        if b - a < 3:
            continue
        j = a + int(np.argmax(sal[f, a:b]))
        if j in (a, b - 1) or sal[f, j] < max(RATIO_MIN_SAL, RATIO_REL * sal[f, on]):
            continue
        y0, y1, y2 = sal[f, j - 1], sal[f, j], sal[f, j + 1]
        pos = j + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-12)
        est.append((pos - on) * STEP if f < t else (on - pos) * STEP)
    if len(est) < 2 or abs(np.median(est)) < RATIO_MIN_LOG:
        return None
    return float(np.median(est))


# ------------------------------------------------------------------------------------- pass 2: the interpretation

def valid_labels(n_cyl: int) -> np.ndarray:
    return np.arange(1, (LABELS_PER_CYL * n_cyl if n_cyl > 0 else 16) + 1, dtype=float)


def label_prior(m: float, n_cyl: int) -> float:
    """How usual it is for the strongest repeat to occur m times per engine cycle."""
    if n_cyl <= 0:
        return 0.3
    if m == n_cyl:
        return 1.0
    if m == 2 * n_cyl or (n_cyl % 2 == 0 and m == n_cyl / 2):
        return 0.5
    if m == 1 or n_cyl % int(m) == 0:
        return 0.3
    if m > 2 * n_cyl:
        return 0.1 if m % n_cyl == 0 else 0.03
    return 0.1


def prior_cost(rpm: np.ndarray, times: np.ndarray, hints: dict) -> float:
    """How badly a candidate RPM track disagrees with what is known about the car and the clip (0 = fits)."""
    idle, red = float(hints["idle_rpm"]), float(hints["redline_rpm"])
    kind = hints.get("kind", "")
    lr = np.log2(rpm)
    lo, med, hi = np.percentile(lr, [5, 50, 95])

    def outside(x, a, b, sigma):
        d = max(a - x, x - b, 0.0)
        return 0.5 * (d / sigma) ** 2

    cost = outside(lo, np.log2(0.75 * idle), 99.0, 0.10) + outside(hi, -99.0, np.log2(1.08 * red), 0.10)
    if kind == "idle" and not (hints.get("rpm_min") or hints.get("rpm_max")):
        cost += outside(med, np.log2(0.85 * idle), np.log2(1.25 * idle), 0.12) + IDLE_PULL * abs(med - np.log2(idle))
    elif kind in ("rev", "sweep") and not hints.get("rpm_min"):
        cost += outside(lo, np.log2(0.8 * idle), np.log2(1.5 * idle), 0.15)
    elif kind == "cold_start":
        tail = np.median(lr[int(0.7 * len(lr)):])
        cost += outside(tail, np.log2(0.85 * idle), np.log2(2.0 * idle), 0.15)
    elif kind == "limiter" and not hints.get("rpm_max"):
        cost += outside(hi, np.log2(0.85 * red), np.log2(1.08 * red), 0.12)
    if hints.get("rpm_min"):
        cost += outside(lo, np.log2(float(hints["rpm_min"])) - 0.07, 99.0, 0.04)
    if hints.get("rpm_max"):
        cost += outside(hi, -99.0, np.log2(float(hints["rpm_max"])) + 0.07, 0.04)
    for t_a, r_a in hints.get("anchors") or []:
        i = int(np.argmin(np.abs(times - float(t_a))))
        if abs(times[i] - float(t_a)) <= ANCHOR_REACH_S:
            cost += 0.5 * ((lr[i] - np.log2(float(r_a))) / 0.08) ** 2
    return float(cost)


def _edge(lp: np.ndarray, at_end: bool):
    """Value and slope (per frame) of the log period at one end of a segment."""
    k = min(FIT_FRAMES, len(lp))
    part = lp[-k:] if at_end else lp[:k]
    x = np.arange(k) - (k - 1 if at_end else 0)
    if k < 4:
        return float(np.median(part)), 0.0
    slope = float(np.clip(np.polyfit(x, part, 1)[0], -MAX_SLOPE * HOP_S, MAX_SLOPE * HOP_S))
    return float(np.median(part - slope * x)), slope


def link_cost(seg_a: tuple, seg_b: tuple, lp: np.ndarray, ln_lab: np.ndarray, measured=None) -> np.ndarray:
    """cost[a, b] of labelling two consecutive segments a and b. If the two ridges were seen side by side, their
    period ratio is the label ratio. Otherwise the engine speed implied on both sides of the gap must be reachable
    within it."""
    d_lab = ln_lab[None, :] - ln_lab[:, None]
    if measured is not None:
        return np.minimum(0.5 * ((measured + d_lab) / RATIO_SIGMA) ** 2, LINK_CAP)
    (a0, b0), (a1, b1) = seg_a, seg_b
    gap = a1 - (b0 - 1)
    reach = min(gap / 2.0, EXTRAP_FRAMES)
    v0, s0 = _edge(lp[a0:b0], True)
    v1, s1 = _edge(lp[a1:b1], False)
    d_period = (v1 - s1 * reach) - (v0 + s0 * reach)
    rest = (gap - 2 * reach) * HOP_S
    d_rpm = -d_period - d_lab
    over = np.maximum(d_rpm - LINK_RISE * rest, 0.0) + np.maximum(-d_rpm - LINK_FALL * rest, 0.0)
    return np.minimum(0.5 * (over / LINK_SIGMA) ** 2, LINK_CAP)


def chain_best(unary: np.ndarray, links: list, anchor: int, label: int):
    """Cheapest labelling of a chain of segments with segment `anchor` fixed to `label`."""
    k, m = unary.shape
    u = unary.copy()
    u[anchor] = np.inf
    u[anchor, label] = unary[anchor, label]
    acc = u[0].copy()
    back = np.zeros((k, m), int)
    cols = np.arange(m)
    for s in range(1, k):
        tot = acc[:, None] + links[s - 1]
        back[s] = np.argmin(tot, 0)
        acc = tot[back[s], cols] + u[s]
    lab = np.empty(k, int)
    lab[-1] = int(np.argmin(acc))
    cost = float(acc[lab[-1]])
    for s in range(k - 1, 0, -1):
        lab[s - 1] = back[s, lab[s]]
    return lab, cost


def interpret(segs: list, period: np.ndarray, z: np.ndarray, times: np.ndarray, hints: dict, ratios: dict,
              rpm_of_period: float):
    """Label every segment with its repeats per engine cycle. Returns (label per segment, details)."""
    n_cyl = int(hints.get("cylinders") or 0)
    labels = valid_labels(n_cyl)
    idle, redline = float(hints["idle_rpm"]), float(hints["redline_rpm"])
    lo = np.log2(max(0.75 * idle, 0.95 * float(hints.get("rpm_min") or 0)))
    hi = np.log2(min(1.08 * redline, 1.05 * float(hints.get("rpm_max") or 1e9)))
    lp, ln_lab = np.log(period), np.log(labels)
    total = sum(b - a for a, b in segs)
    log_prior = np.log([label_prior(m, n_cyl) for m in labels])
    unary = np.zeros((len(segs), len(labels)))
    for i, (a, b) in enumerate(segs):
        lr = np.log2(rpm_of_period / period[a:b])[:, None] - np.log2(labels)[None, :]
        out = np.maximum(lo - lr, 0) + np.maximum(lr - hi, 0)
        unary[i] = (b - a) / total * (np.minimum(0.5 * (out / RANGE_SIGMA) ** 2, 8.0).mean(0) - log_prior)
        for t_a, r_a in hints.get("anchors") or []:
            k = int(round(float(t_a) / HOP_S))
            if a <= k < b:
                unary[i] += 0.5 * ((lr[k - a] - np.log2(float(r_a))) / ANCHOR_SIGMA) ** 2
    strength = np.array([np.clip((np.median(z[a:b]) - VOICE_Z) / 2.0, 0.1, 1.0) if LINK_Z_WEIGHT else 1.0
                         for a, b in segs])
    links = [link_cost(segs[i], segs[i + 1], lp, ln_lab, ratios.get(i)) * min(strength[i], strength[i + 1])
             for i in range(len(segs) - 1)]

    # islands: chains of segments joined by gaps short enough for continuity to decide the label ratio
    isl_of = np.zeros(len(segs), int)
    for i in range(1, len(segs)):
        isl_of[i] = isl_of[i - 1] + ((segs[i][0] - segs[i - 1][1] + 1) * HOP_S > TIGHT_GAP_S)
    islands = []
    for k in range(isl_of[-1] + 1):
        idx = np.flatnonzero(isl_of == k)
        sizes = [segs[i][1] - segs[i][0] for i in idx]
        anchor = int(np.argmax(sizes))
        seen, cands = set(), []
        for m in range(len(labels)):
            lab, cost = chain_best(unary[idx], links[idx[0]:idx[-1]], anchor, m)
            if np.isfinite(cost) and tuple(lab) not in seen:
                seen.add(tuple(lab))
                cands.append((cost, lab))
        cands.sort(key=lambda c: c[0])
        islands.append({"idx": idx, "cands": cands, "frames": int(sum(sizes)), "anchor": int(idx[anchor])})

    def clip_cost(choice):
        lab = np.empty(len(segs), int)
        cost = 0.0
        for isl, c in zip(islands, choice):
            lab[isl["idx"]] = isl["cands"][c][1]
            cost += isl["cands"][c][0]
        for i in range(1, len(segs)):
            if isl_of[i] != isl_of[i - 1]:
                cost += links[i - 1][lab[i - 1], lab[i]]
        rpm = np.concatenate([rpm_of_period / (period[a:b] * labels[lab[i]]) for i, (a, b) in enumerate(segs)])
        t = np.concatenate([times[a:b] for a, b in segs])
        return cost + prior_cost(rpm, t, hints), lab

    choice = [0] * len(islands)
    best, lab = clip_cost(choice)
    order = np.argsort([-isl["frames"] for isl in islands], kind="stable")
    for _ in range(6):
        changed = False
        for k in order:
            for c in range(len(islands[k]["cands"])):
                if c == choice[k]:
                    continue
                trial = list(choice)
                trial[k] = c
                cost, tl = clip_cost(trial)
                if cost < best - 1e-9:
                    best, lab, choice, changed = cost, tl, trial, True
        if not changed:
            break

    # the nearest competing readings: the largest island labelled differently
    k = int(order[0])
    ref = islands[k]["anchor"]
    alts = []
    for c in range(len(islands[k]["cands"])):
        if c != choice[k]:
            trial = list(choice)
            trial[k] = c
            cost, tl = clip_cost(trial)
            alts.append((float(cost - best), float(labels[lab[ref]] / labels[tl[ref]])))
    alts.sort()
    return labels[lab], {"cost": float(best), "segments": len(segs), "islands": len(islands),
                         "label_switches": int(np.sum(lab[1:] != lab[:-1])),
                         "alternatives": [{"extra_cost": round(c, 2), "rpm_factor": round(r, 3)} for c, r in alts[:3]]}


ASSUMED = {"rev": "comes down to idle ({idle:.0f} rpm)", "sweep": "comes down to idle ({idle:.0f} rpm)",
           "limiter": "reaches the redline ({redline:.0f} rpm)", "idle": "idles near the stated idle ({idle:.0f} rpm)"}


def _assumes(hints: dict) -> bool:
    """The clip's kind says where its RPM range lies, and no stated range overrides it."""
    kind = hints.get("kind")
    if kind == "idle":
        return not (hints.get("rpm_min") or hints.get("rpm_max"))
    return kind in ASSUMED and not hints.get("rpm_max" if kind == "limiter" else "rpm_min")


def _warnings(info: dict, hints: dict) -> list:
    out = []
    pinned = bool(hints.get("rpm_min") or hints.get("rpm_max") or info.get("anchors_used") or info.get("guided"))
    alts = info.get("alternatives") or []
    if alts and alts[0]["extra_cost"] < AMBIGUOUS_COST and hints.get("kind") == "idle" and not pinned:
        out.append(f"Two readings of this idle are about equally likely: the one shown and x{alts[0]['rpm_factor']:g} of "
                   f"it. Only the stated idle ({float(hints['idle_rpm']):.0f} rpm) decides between them, and one that is "
                   "10-20 % off can flip the reading. Set rpm_hint: {min, max} about 15 % either side of the RPM this "
                   "recording idles at.")
    elif alts and alts[0]["extra_cost"] < AMBIGUOUS_COST:
        fix = ("The stated rpm_hint fits both readings; add anchors." if hints.get("rpm_min") or hints.get("rpm_max")
               else "Pin it with rpm_hint or anchors.")
        out.append(f"The engine order is ambiguous: the whole track could also be x{alts[0]['rpm_factor']:g} of what "
                   f"is shown. {fix}")
    elif hints.get("kind") in ("hold", "pull", "coast", "driving") and not pinned and info.get("segments"):
        out.append("A steady clip cannot tell engine orders apart by itself; the RPM shown rests on the cylinder "
                   "count alone. Give rpm_hint if you know the RPM.")
    if info.get("label_switches", 0) >= MANY_SWITCHES:
        out.append(f"The dominant engine order changes {info['label_switches']} times in this clip; check that the "
                   "RPM line has no steps in the spectrogram.")
    if info.get("assumed_factor"):
        what = ASSUMED[hints["kind"]].format(idle=float(hints["idle_rpm"]), redline=float(hints["redline_rpm"]))
        out.append(f"The RPM scale of this clip rests on the label '{hints['kind']}': it was read as a clip that {what}. "
                   f"If it does not, the true RPM is x{info['assumed_factor']:g} of what is shown; give rpm_hint.")
    if info.get("rare_order"):
        m, n_cyl = info["rare_order"], int(hints.get("cylinders") or 0)
        out.append(f"Most of this clip is read at {m:g} repeats per engine cycle, which a {n_cyl}-cylinder engine "
                   f"rarely produces; the RPM shown may be off by a ratio such as x{m / n_cyl:.3g}. An anchor or "
                   "rpm_hint that is 10-25 % off does this: check them against the overlay, and the cylinder count.")
    if info.get("slow_idle") and not info.get("guided"):
        out.append("At idle this engine repeats more slowly than the tracker can follow (over 85 ms between firings); "
                   "idle and low RPM may be tracked at a whole-number ratio. Check the overlay and pin with rpm_hint.")
    if info.get("invalid_samples"):
        out.append("The recording contains invalid samples (NaN or infinity); they were treated as silence.")
    return out


def guide_curve(times: np.ndarray, anchors: list) -> np.ndarray:
    """log2 RPM at `times` on the curve through the anchors: smooth and without overshoot between them, and level
    beyond the first and the last (where only an idle or hold is tracked)."""
    pts = {}
    for t, r in sorted(anchors):
        pts.setdefault(float(t), []).append(np.log2(float(r)))
    t = np.array(list(pts))
    v = np.array([np.mean(pts[k]) for k in pts])
    if len(t) < 2:
        return np.full(len(times), v[0])
    return interpolate.PchipInterpolator(t, v)(np.clip(times, t[0], t[-1]))


def guide_labels(period: np.ndarray, guide: np.ndarray, away: np.ndarray, labels: np.ndarray, rpm_of_period: float):
    """Repeats per engine cycle for every frame of one stretch the period was followed through: near an anchor the
    reading nearest the guide, between anchors the one that keeps the RPM continuous. Returns (labels, slack)."""
    lr = np.log2(rpm_of_period / period)[:, None] - np.log2(labels)[None, :]
    slack = np.minimum(GUIDE_DRIFT * away, 1.0)
    off = lr - guide[:, None]
    emit = np.where((away <= GUIDE_AT_S)[:, None], np.minimum(0.5 * (off / GUIDE_SIGMA) ** 2, 8.0),
                    np.minimum(0.5 * (off / GUIDE_LOOSE) ** 2, GUIDE_FAR))
    cost, back = emit[0].copy(), np.zeros(emit.shape, int)
    cols = np.arange(len(labels))
    for i in range(1, len(period)):
        total = cost[:, None] + np.minimum(0.5 * ((lr[i][None, :] - lr[i - 1][:, None]) / GUIDE_STEP) ** 2, GUIDE_JUMP)
        back[i] = np.argmin(total, axis=0)
        cost = total[back[i], cols] + emit[i]
    path = np.empty(len(period), int)
    path[-1] = int(np.argmin(cost))
    for i in range(len(period) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return labels[path], slack


def _check_hints(hints: dict) -> None:
    for key in ("idle_rpm", "redline_rpm"):
        if not (np.isfinite(float(hints[key])) and float(hints[key]) > 0):
            raise ValueError(f"{key} must be a positive RPM, got {hints[key]!r}")
    for key in ("rpm_min", "rpm_max"):
        v = hints.get(key)
        if v is not None and not (np.isfinite(float(v)) and float(v) > 0):
            raise ValueError(f"{key} must be a positive RPM, got {v!r}")
    for a in hints.get("anchors") or []:
        if len(a) != 2 or not (np.isfinite(float(a[0])) and np.isfinite(float(a[1])) and float(a[1]) > 0):
            raise ValueError(f"anchor {list(a)!r} must be [time_s, rpm] with a positive RPM")
    if hints.get("guide") and not hints.get("anchors"):
        raise ValueError("guide needs anchors: they are the RPM curve the track follows")


def track(y: np.ndarray, sr: int, hints: dict) -> dict:
    """RPM against time. hints: cylinders, idle_rpm, redline_rpm, kind and optionally cycle_revs, rpm_min, rpm_max,
    anchors [[time_s, rpm], ...], guide. Returns times, rpm (NaN where the engine is not tracked), confidence, info.

    With guide the anchors are the RPM curve: a smooth line through them in log RPM. The repeat period is followed
    as always, and every frame takes a whole number of repeats per engine cycle: near an anchor the one that
    brings it nearest to the curve, between anchors the one that keeps the RPM continuous. The curve decides the
    engine order, the signal the exact RPM. Before the first anchor and after the last the curve says nothing and
    nothing is tracked, except in an idle or hold: such a clip sits at its RPM, so the curve counts wherever it is
    level (beyond its ends, and between two anchors that agree). A frame near an anchor in which the period could
    not be followed, between frames in which it could, takes the RPM of the curve; `filled` marks those frames."""
    _check_hints(hints)
    y = np.asarray(y, np.float64)
    if y.ndim != 1:
        raise ValueError(f"track() takes mono audio, got an array of shape {y.shape}")
    n_cyl = int(hints.get("cylinders") or 0)
    idle, redline = float(hints["idle_rpm"]), float(hints["redline_rpm"])
    rpm_of_period = 60.0 * float(hints.get("cycle_revs") or 2) * SR_A      # rpm = rpm_of_period / (period * label)
    anchors = [[float(t), float(r)] for t, r in hints.get("anchors") or []]
    info = {"segments": 0, "anchors_used": [], "anchors_unused": anchors,
            "slow_idle": hints.get("kind") in ("idle", "cold_start", "rev", "sweep")
            and rpm_of_period / (PERIODS[-1] * max(n_cyl, 1)) > 0.9 * idle}
    if not np.isfinite(y).all():
        y, info["invalid_samples"] = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), True
    n = 1 + int(len(y) / sr / HOP_S)
    times = np.arange(n) * HOP_S
    rpm = np.full(n, np.nan)
    conf = np.zeros(n)
    filled = np.zeros(n, bool)

    def result():
        info["warnings"] = _warnings(info, hints)
        return {"times": times, "rpm": rpm, "confidence": conf, "filled": filled, "info": info}

    if len(y) < 0.1 * sr:
        return result()
    chans = front_end(y, sr)
    n = 1 + (len(chans[0]) - 1) // HOP
    times = np.arange(n) * HOP_S
    rpm = np.full(n, np.nan)
    conf = np.zeros(n)
    filled = np.zeros(n, bool)
    if n < 2 * MIN_SEG or not np.any(chans[0]):
        return result()
    sal = period_salience(chans, n)
    off = quiet_frames(chans[0], n)
    sal[off] = 0.0

    labels = valid_labels(n_cyl)
    rpm_low = np.maximum(rpm_of_period / (PERIODS * labels.max()), 0.3 * idle)
    shrink = np.clip(np.log1p(RISE_PER_S * redline * HOP_S / rpm_low) / STEP, 2.0, MAX_RISE_LOG_PER_S * HOP_S / STEP)
    path, flag = follow(sal, shrink, FALL_PER_S * HOP_S / STEP)
    raw = PERIODS[path]
    rate = -np.gradient(ndimage.uniform_filter1d(np.log(raw), 5)) / HOP_S
    rate[ndimage.maximum_filter1d(flag.astype(np.uint8), 7) > 0] = 0.0
    period, z = refine(chans, raw.copy(), rate)
    voiced = ~off & two_state(np.clip(z - VOICE_Z, -3, 3), VOICE_SWITCH)

    segs = split_segments(voiced, flag)
    if not segs:
        return result()
    ratios = {}
    for i in range(len(segs) - 1):
        (a0, b0), (a1, b1) = segs[i], segs[i + 1]
        if a1 == b0 and flag[a1]:
            r = ridge_ratio(sal, path, a1, a0, b1)
            if r is not None:
                ratios[i] = r
    guide = None
    if hints.get("guide"):
        guide = guide_curve(times, anchors)
        pts = sorted(anchors)
        at = np.array([t for t, _ in pts])
        away = np.min(np.abs(times[:, None] - at[None, :]), axis=1)
        beyond = (times < at[0] - GUIDE_FILL_S) | (times > at[-1] + GUIDE_FILL_S)
        if hints.get("kind") in ("idle", "hold"):
            # a clip that sits at an RPM by its label is on its curve wherever the curve is level: before the first
            # anchor, after the last, and between two anchors that agree. Between two that differ it has moved.
            level = np.ones(n, bool)
            for (t0, r0), (t1, r1) in zip(pts, pts[1:]):
                if abs(np.log2(r1 / r0)) > GUIDE_SIGMA:
                    level[(times > t0) & (times < t1)] = False
            away[level] = 0.0
            beyond[:] = False
        frame_labels, reach = np.ones(n), np.full(n, GUIDE_REACH)
        for a, b in segs:
            frame_labels[a:b], slack = guide_labels(period[a:b], guide[a:b], away[a:b], labels, rpm_of_period)
            reach[a:b] += slack
        seg_labels = np.array([float(np.median(frame_labels[a:b])) for a, b in segs])
        info.update({"segments": len(segs), "guided": True})
    else:
        seg_labels, found = interpret(segs, period, z, times, hints, ratios, rpm_of_period)
        info.update(found)
    if guide is None and _assumes(hints):
        free, _ = interpret(segs, period, z, times, {**hints, "kind": ""}, ratios, rpm_of_period)
        size = np.array([b - a for a, b in segs])
        order = np.argsort(seg_labels / free)
        factor = float((seg_labels / free)[order][np.searchsorted(np.cumsum(size[order]), size.sum() / 2.0)])
        if hints.get("kind") == "idle":
            unlabelled = np.median(np.concatenate([rpm_of_period / (period[a:b] * m) for (a, b), m in zip(segs, free)]))
            if not IDLE_SPAN[0] * idle <= unlabelled <= IDLE_SPAN[1] * idle:
                factor = 1.0
        info["assumed_factor"] = round(factor, 3) if abs(np.log(factor)) > 0.01 else 0.0
    size = np.array([b - a for a, b in segs], float)
    rare = np.array([guide is None and n_cyl > 0 and m % n_cyl != 0 and label_prior(m, n_cyl) <= RARE_ORDER for m in seg_labels])
    if size[rare].sum() > 0.5 * size.sum():
        info["rare_order"] = float(max(set(seg_labels[rare]), key=lambda m: size[rare & (seg_labels == m)].sum()))
    strength = ndimage.median_filter(sal[np.arange(n), path], SAL_SPAN, mode="nearest")
    for (a, b), m in zip(segs, seg_labels):
        rpm[a:b] = rpm_of_period / (period[a:b] * (m if guide is None else frame_labels[a:b]))
        conf[a:b] = np.maximum(1.0 - np.exp(-np.maximum(z[a:b] - VOICE_Z, 0.0) / 4.0),
                               np.clip((strength[a:b] - SAL_FLOOR) / (SAL_FULL - SAL_FLOOR), 0.0, 1.0))
    faint = strength < SAL_FLOOR
    if guide is not None:
        rejected = np.isfinite(rpm) & ~faint & ~(np.abs(np.log2(rpm, where=np.isfinite(rpm), out=np.full(n, np.inf)) - guide) <= reach)
        faint |= beyond | rejected
    rpm[faint], conf[faint] = np.nan, 0.0
    kind, ok = hints.get("kind"), np.isfinite(rpm)
    if kind in ("idle", "cold_start") and ok.any():
        if kind == "cold_start":
            settled = float(np.median(rpm[ok][int(0.7 * ok.sum()):]))
            ref = ok & (rpm > 0.85 * min(idle, settled)) & (rpm < max(2.0 * idle, 1.15 * settled))
        else:
            ref = ok & (rpm > 0.7 * idle) & (rpm < 1.45 * idle)
            ref = ref if ref.sum() >= FIRED_HOLD_S / HOP_S else ok
        a, b = running_span(chans[0], rpm, ref)
        cut = [float(ref[:a].sum()) * HOP_S, float(ref[b:].sum()) * HOP_S]
        if kind == "cold_start":
            cut[0] = 0.0                   # before the fire nothing of the running engine can have been cut
        info["level_cut"] = [round(c, 2) if c > LEVEL_CUT_S else 0.0 for c in cut]
        rpm[:a], conf[:a] = np.nan, 0.0
        rpm[b:], conf[b:] = np.nan, 0.0
        i = np.flatnonzero(np.isfinite(rpm))
        if kind == "cold_start" and len(i) > 1:
            first = i[:1 + int(round(FIRE_SPIKE_S / HOP_S))]
            d, gap = np.diff(np.log(rpm[first])), (np.diff(first) - 1) * HOP_S
            step = np.flatnonzero((d > FIRE_STEP + LINK_RISE * gap) | (d < -FIRE_STEP - LINK_FALL * gap))
            if len(step):
                rpm[i[0]:first[step[-1]] + 1], conf[i[0]:first[step[-1]] + 1] = np.nan, 0.0
    seen = np.flatnonzero(np.isfinite(rpm))
    if guide is not None and len(seen):
        near = ~off & ~beyond & (away <= GUIDE_FILL_S)
        near[:seen[0]] = near[seen[-1] + 1:] = False               # only between frames the period was followed in
        filled = near & ~np.isfinite(rpm) & ~rejected
        rpm[filled] = 2.0 ** guide[filled]
        conf[near & np.isfinite(rpm)] = np.maximum(conf[near & np.isfinite(rpm)], GUIDE_FILL_CONF)
        seen = np.flatnonzero(np.isfinite(rpm))
    on_curve = guide is not None and hints.get("kind") in ("idle", "hold")     # every anchor shapes the level curve
    used = [bool(len(seen)) and (on_curve or float(np.min(np.abs(times[seen] - t))) <= ANCHOR_REACH_S) for t, _ in anchors]
    info["anchors_used"] = [a for a, u in zip(anchors, used) if u]
    info["anchors_unused"] = [a for a, u in zip(anchors, used) if not u]
    info["anchors_missed"] = []
    for t, r in info["anchors_used"]:
        near = rpm[seen[np.abs(times[seen] - t) <= ANCHOR_REACH_S]]
        if not len(near):
            continue
        got = float(near[np.argmin(np.abs(np.log(near / r)))])
        if abs(np.log2(got / r)) > ANCHOR_MISS:
            info["anchors_missed"].append([t, r, round(got, 1)])
    return result()


# ------------------------------------------------------------------------------------------------ draft of a guide

def _line_weights(rpm: np.ndarray, nfft: int, hints: dict) -> sparse.csr_matrix:
    """[rpm, spectrum bin]: what a line in each bin says for each RPM. The lines of an engine lie at multiples of the
    engine cycle, the firing lines among them; halfway between two cycle lines there is nothing."""
    n, cycle_revs = max(int(hints.get("cylinders") or 0), 1), float(hints.get("cycle_revs") or 2)
    fire, cycle = n * np.arange(1, 7), np.array([m for m in range(1, 2 * n) if m % n], int)
    half, two_rows = 2 * cycle % (2 * n) == n, not str(hints.get("layout") or "").startswith(("i", "rotary"))
    beside = lambda m: np.concatenate([m - 0.5, m + 0.5])
    parts = [(fire[:1], DRAFT_FIRE[0]), (fire[1:2], DRAFT_FIRE[1]), (fire[2:], DRAFT_FIRE[2]),
             (cycle[half], DRAFT_HALFWAY[two_rows]), (cycle[~half], DRAFT_CYCLE),
             (beside(fire), DRAFT_GAPS[0]), (beside(cycle), DRAFT_GAPS[1])]
    rows, cols, vals = [], [], []
    for m, weight in parts:
        hz = rpm[:, None] / (60.0 * cycle_revs) * m[None, :]
        r, c = np.nonzero(hz < DRAFT_TOP_HZ)
        rows.append(r)
        cols.append(np.rint(hz[r, c] * nfft / DRAFT_SR).astype(int))
        vals.append(weight / np.bincount(r, minlength=len(rpm))[r])
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(rpm), nfft // 2 + 1), dtype=np.float32)


def _draft_scores(y: np.ndarray, sr: int, rpm: np.ndarray, hints: dict) -> np.ndarray:
    """[frame, chirp rate, rpm]: how well the spectrum, read on a clock warped by the chirp rate, fits each RPM."""
    band = signal.butter(3, [22.0, min(2400.0, 0.45 * sr)], "band", fs=sr, output="sos")
    g = np.gcd(sr, DRAFT_SR)
    x = signal.resample_poly(signal.sosfiltfilt(band, y), DRAFT_SR // g, sr // g).astype(np.float32)
    centres = np.arange(int(len(y) / sr / DRAFT_HOP_S)) * int(round(DRAFT_HOP_S * DRAFT_SR))
    out = np.zeros((len(centres), len(DRAFT_RATES), len(rpm)), np.float32)
    low = 0.0
    for seconds, high in DRAFT_WINDOWS:
        share = np.ones(len(rpm))
        for edge, side in ((low, 1.0), (high, -1.0)):
            if 0 < edge < np.inf:
                share *= np.clip(side * np.log(rpm / edge) / DRAFT_BLEND + 0.5, 0.0, 1.0)
        low, on = high, np.flatnonzero(share)
        if not len(on):
            continue
        win = int(seconds * DRAFT_SR)
        nfft = 2 ** int(np.ceil(np.log2(2.5 * win)))
        weights = sparse.diags(share[on].astype(np.float32)) @ _line_weights(rpm[on], nfft, hints)
        taper, width = np.hanning(win).astype(np.float32), int(DRAFT_WHITEN_HZ * nfft / DRAFT_SR)
        for a in range(0, len(centres), BLOCK):
            for j, rate in enumerate(DRAFT_RATES):
                frames = _frames(x, win, centres[a:a + BLOCK], rate, DRAFT_SR).astype(np.float32)
                mag = np.abs(sfft.rfft(frames * taper, nfft))
                mag = np.sqrt(mag / (ndimage.uniform_filter1d(mag, width, axis=1) + 1e-9))
                out[a:a + BLOCK, j, on] += (weights @ mag.T).T
    return out


def _draft_path(score: np.ndarray) -> np.ndarray:
    """RPM bin per frame on the best path over RPM and chirp rate, on which the RPM moves as the chirp rate says."""
    n, n_rate, n_rpm = score.shape
    slip = np.arange(-2, 3)
    moved = DRAFT_RATES * DRAFT_HOP_S * DRAFT_BINS / np.log(2.0)
    came = np.rint(np.arange(n_rpm) - moved[:, None, None] + slip[None, :, None]).astype(int)      # a frame earlier
    cost = np.where((came >= 0) & (came < n_rpm), DRAFT_SLIP * slip[None, :, None] ** 2, 1e9)
    came = np.clip(came, 0, n_rpm - 1)
    turn = DRAFT_TURN * np.abs(DRAFT_RATES[:, None] - DRAFT_RATES[None, :])[:, :, None]
    rates, bins = np.arange(n_rate)[:, None], np.arange(n_rpm)[None, :]
    acc, back = score[0].astype(np.float64), np.zeros((n, n_rate, n_rpm), np.int32)
    for i in range(1, n):
        total = acc[:, None, :] - turn                                        # [rate before, rate, rpm]
        before = np.argmax(total, axis=0)
        reach = total[before, rates, bins][rates[:, :, None], came] - cost
        k = np.argmax(reach, axis=1)
        at = came[rates, k, bins]
        back[i] = before[rates, at] * n_rpm + at
        acc = reach[rates, k, bins] + score[i]
    path = np.empty(n, int)
    path[-1] = int(np.argmax(acc))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i].reshape(-1)[path[i]]
    return path % n_rpm


def draft_guide(y: np.ndarray, sr: int, hints: dict) -> tuple:
    """(times, rpm): a first guess at the RPM curve of a clip the tracker cannot hold, for a person to correct and
    give back as anchors with guide. Takes the hints of track(), stays in the range they allow and passes the anchors.

    Where the tracker follows the loudest repeat, this looks at all lines of the spectrum at once: an RPM is good when
    there are lines at the harmonics of its engine cycle, most of all the firing lines, and none between them."""
    _check_hints(hints)
    y = np.nan_to_num(np.asarray(y, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    idle, anchors = float(hints["idle_rpm"]), hints.get("anchors") or []
    lo = max(0.75 * idle, 0.95 * float(hints.get("rpm_min") or 0))
    hi = min(1.08 * float(hints["redline_rpm"]), 1.05 * float(hints.get("rpm_max") or np.inf))
    lo, hi = min([lo] + [0.95 * r for _, r in anchors]), max([hi, 1.1 * lo] + [1.05 * r for _, r in anchors])
    rpm = lo * 2.0 ** (np.arange(int(np.log2(hi / lo) * DRAFT_BINS) + 1) / DRAFT_BINS)
    n = int(len(y) / sr / DRAFT_HOP_S)
    times = np.arange(n) * DRAFT_HOP_S
    if n < 2 or not np.any(y):
        return times, np.full(n, np.nan)
    score = _draft_scores(y, sr, rpm, hints)
    if hints.get("kind") in ("rev", "sweep"):
        score[:, DRAFT_RATES == 0] += (DRAFT_STILL * np.maximum(np.log(rpm / idle) - 0.4, 0.0)).astype(np.float32)
    slack, per_s, span = DRAFT_PIN
    for t, r in anchors:
        away = np.maximum(np.abs(times - t) - DRAFT_HOP_S / 2, 0.0)
        for i in np.flatnonzero(away <= span):
            off = np.abs(np.log(rpm / r)) - slack - per_s * away[i]
            score[i] -= (1e3 * np.clip(off / 0.05, 0.0, 3.0)).astype(np.float32)
    return times, rpm[_draft_path(score)]


def guide_points(times: np.ndarray, rpm: np.ndarray) -> list:
    """[[time_s, rpm], ...]: a curve as anchors, a point every DRAFT_POINT_S, fewer where it runs straight."""
    ok = np.isfinite(rpm)
    if not ok.any():
        return []
    t = np.append(np.arange(times[ok][0], times[ok][-1], DRAFT_POINT_S), times[ok][-1])
    v = np.interp(t, times[ok], ndimage.uniform_filter1d(np.log(rpm[ok]), 3, mode="nearest"))
    keep, a = [0], 0
    while a < len(t) - 1:
        b = a + 1
        while b + 1 < len(t) and t[b + 1] - t[a] <= DRAFT_LINE_S + 1e-9 and np.all(
                np.abs(np.interp(t[a:b + 2], t[[a, b + 1]], v[[a, b + 1]]) - v[a:b + 2]) <= DRAFT_STRAIGHT):
            b += 1
        keep.append(b)
        a = b
    return [[round(float(t[k]), 2), int(5 * round(float(np.exp(v[k])) / 5))] for k in keep]
