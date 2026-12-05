"""Synthetic engine recordings with exact ground-truth RPM.

Event-based model: every exhaust blowdown is a crank-angle-scaled pulse plus a
band-limited click, fed through fixed resonators per microphone position.
Used only to benchmark and regression-test the pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

SR = 48000


@dataclass(frozen=True)
class EngineModel:
    name: str
    firing_deg: tuple
    bank: tuple
    idle_rpm: float = 850.0
    redline_rpm: float = 7000.0
    bank_delay_ms: tuple = (0.0, 0.0)
    bank_gain: tuple = (1.0, 1.0)
    cyl_spread: float = 0.07
    cycle_jitter: float = 0.06
    exhaust_res: tuple = ((95, 3.0, 9.0), (190, 4.0, 6.0), (330, 5.0, 5.0), (640, 4.0, 3.0), (1400, 3.0, 2.0))
    block_res: tuple = ((420, 5.0, 8.0), (980, 6.0, 7.0), (2100, 5.0, 6.0), (3400, 4.0, 4.0))
    accessory_orders: tuple = ((7.31, 0.012), (14.62, 0.006), (23.0, 0.004))
    seed: int = 0

    @property
    def cylinders(self) -> int:
        return len(self.firing_deg)


def _even(n):
    return tuple(720.0 * i / n for i in range(n))


ENGINES = {
    "i3": EngineModel("i3", _even(3), (0, 0, 0), idle_rpm=900, redline_rpm=6500, seed=3),
    "i4": EngineModel("i4", _even(4), (0, 0, 0, 0), idle_rpm=850, redline_rpm=7000, seed=4),
    "i5": EngineModel("i5", _even(5), (0,) * 5, idle_rpm=800, redline_rpm=7000, seed=5),
    "i6": EngineModel("i6", _even(6), (0,) * 6, idle_rpm=750, redline_rpm=7500, seed=6),
    "v6": EngineModel("v6", _even(6), (0, 1, 0, 1, 0, 1), idle_rpm=700, redline_rpm=6800,
                      bank_delay_ms=(0.0, 0.6), bank_gain=(1.0, 0.8), seed=16),
    "boxer4": EngineModel("boxer4", _even(4), (0, 1, 1, 0), idle_rpm=800, redline_rpm=6800,
                          bank_delay_ms=(0.0, 2.2), bank_gain=(1.0, 0.6), seed=24),
    "v8_cross": EngineModel("v8_cross", _even(8), (0, 1, 1, 0, 1, 0, 0, 1), idle_rpm=700, redline_rpm=6500,
                            bank_delay_ms=(0.0, 1.1), bank_gain=(1.0, 0.45), seed=8),
    "v8_flat": EngineModel("v8_flat", _even(8), (0, 1, 0, 1, 0, 1, 0, 1), idle_rpm=950, redline_rpm=8500,
                           bank_delay_ms=(0.0, 0.4), bank_gain=(1.0, 0.85), seed=18),
    "v10": EngineModel("v10", (0, 90, 144, 234, 288, 378, 432, 522, 576, 666), (0, 1) * 5, idle_rpm=900,
                       redline_rpm=8500, bank_delay_ms=(0.0, 0.5), bank_gain=(1.0, 0.8), seed=10),
    "v12": EngineModel("v12", _even(12), (0, 1) * 6, idle_rpm=800, redline_rpm=8000,
                       bank_delay_ms=(0.0, 0.3), bank_gain=(1.0, 0.9), seed=12),
}

POSITIONS = ("exhaust", "engine_bay", "interior")


@dataclass
class Profile:
    """Sample-rate control curves."""
    rpm: np.ndarray
    load: np.ndarray
    state: np.ndarray  # 0 silent, 1 cranking, 2 running
    kind: str = ""

    @property
    def duration(self) -> float:
        return len(self.rpm) / SR


def _smooth(x, tau_s, sr=SR):
    if tau_s <= 0:
        return x
    a = np.exp(-1.0 / (tau_s * sr))
    return signal.lfilter([1 - a], [1, -a], x, zi=[x[0] * a])[0]


def _wander(n, rng, depth, rate_hz=0.6):
    w = rng.standard_normal(n // 480 + 8)
    b, a = signal.butter(2, min(0.99, rate_hz / 50.0))
    w = signal.lfilter(b, a, w)
    w = w / (np.std(w) + 1e-12)
    return np.interp(np.arange(n) / 480.0, np.arange(len(w)), w) * depth


def _follow(target, tau_up, tau_down, sr=SR, ctrl=1000):
    step = sr // ctrl
    t = target[::step]
    out = np.empty_like(t)
    y = t[0]
    au, ad = np.exp(-1.0 / (tau_up * ctrl)), np.exp(-1.0 / (tau_down * ctrl))
    for i, x in enumerate(t):
        a = au if x > y else ad
        y = a * y + (1 - a) * x
        out[i] = y
    return np.interp(np.arange(len(target)) / step, np.arange(len(out)), out)


def profile_idle(eng: EngineModel, dur=12.0, seed=0) -> Profile:
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    rpm = eng.idle_rpm * (1 + _wander(n, rng, 0.012))
    return Profile(rpm, np.full(n, 0.06), np.full(n, 2, np.int8), "idle")


def profile_blips(eng: EngineModel, peaks=(0.35, 0.55, 0.75, 0.95, 0.6), seed=0,
                  rise=0.28, fall=0.85, gap=1.4, lead=1.5) -> Profile:
    rng = np.random.default_rng(seed)
    segs = [np.zeros(int(lead * SR))]
    for p in peaks:
        on = int((0.5 + 0.5 * rng.random()) * SR * (0.35 + 0.9 * p))
        segs.append(np.full(on, p))
        segs.append(np.zeros(int(gap * SR * (0.8 + 0.6 * rng.random()))))
    u = np.concatenate(segs)
    n = len(u)
    span = eng.redline_rpm - eng.idle_rpm
    rpm = _follow(eng.idle_rpm + u * span, rise, fall)
    rpm = rpm * (1 + _wander(n, rng, 0.006))
    load = np.clip(_smooth(u, 0.03) * 1.05 + 0.05, 0.03, 1.0)
    return Profile(rpm, load, np.full(n, 2, np.int8), "rev")


def profile_sweep(eng: EngineModel, up_s=14.0, down_s=9.0, top=0.97, seed=0, lead=1.5) -> Profile:
    rng = np.random.default_rng(seed)
    top_rpm = eng.idle_rpm + top * (eng.redline_rpm - eng.idle_rpm)
    a = np.full(int(lead * SR), eng.idle_rpm)
    up = np.geomspace(eng.idle_rpm, top_rpm, int(up_s * SR))
    hold = np.full(int(0.4 * SR), top_rpm)
    down = np.geomspace(top_rpm, eng.idle_rpm, int(down_s * SR))
    rpm = np.concatenate([a, up, hold, down, a])
    n = len(rpm)
    load = np.concatenate([np.full(len(a), 0.06), np.full(len(up) + len(hold), 0.75),
                           np.full(len(down), 0.02), np.full(len(a), 0.06)])
    rpm = _smooth(rpm, 0.05) * (1 + _wander(n, rng, 0.004))
    return Profile(rpm, _smooth(load, 0.05), np.full(n, 2, np.int8), "sweep")


def profile_holds(eng: EngineModel, levels=(0.2, 0.4, 0.6, 0.8), hold_s=3.5, seed=0, lead=1.5) -> Profile:
    rng = np.random.default_rng(seed)
    span = eng.redline_rpm - eng.idle_rpm
    tgt = [np.full(int(lead * SR), 0.0)]
    for lv in levels:
        tgt.append(np.full(int(hold_s * SR), lv))
    tgt.append(np.full(int(lead * SR), 0.0))
    u = np.concatenate(tgt)
    n = len(u)
    rpm = _follow(eng.idle_rpm + u * span, 0.35, 0.8) * (1 + _wander(n, rng, 0.008))
    load = np.clip(0.06 + 0.35 * _smooth(u, 0.05), 0, 1)
    return Profile(rpm, load, np.full(n, 2, np.int8), "hold")


def profile_cold_start(eng: EngineModel, seed=0) -> Profile:
    rng = np.random.default_rng(seed)
    sil = int(1.2 * SR)
    crank = int((0.9 + 0.6 * rng.random()) * SR)
    run = int(11.0 * SR)
    n = sil + crank + run
    rpm = np.empty(n)
    rpm[:sil] = 0.0
    rpm[sil:sil + crank] = 210 * (1 + 0.12 * np.sin(2 * np.pi * 7.0 * np.arange(crank) / SR))
    t = np.arange(run) / SR
    fast_idle = eng.idle_rpm * 1.45
    flare = (fast_idle * 1.5 - 300) * (1 - np.exp(-t / 0.18)) + 300
    settle = fast_idle + (fast_idle * 0.5) * np.exp(-np.clip(t - 0.5, 0, None) / 0.9)
    r = np.where(t < 0.5, flare, settle)
    r = _smooth(r, 0.04) * (1 + _wander(run, rng, 0.012))
    rpm[sil + crank:] = r
    state = np.concatenate([np.zeros(sil, np.int8), np.ones(crank, np.int8), np.full(run, 2, np.int8)])
    load = np.concatenate([np.zeros(sil), np.full(crank, 0.02), 0.12 + 0.3 * np.exp(-t / 0.4)])
    return Profile(rpm, load, state, "cold_start")


def profile_limiter(eng: EngineModel, seed=0) -> Profile:
    rng = np.random.default_rng(seed)
    lead = np.full(int(1.2 * SR), eng.idle_rpm)
    up = np.geomspace(eng.idle_rpm, eng.redline_rpm, int(1.6 * SR))
    nb = int(2.2 * SR)
    t = np.arange(nb) / SR
    bounce = eng.redline_rpm * (1 - 0.035 * (0.5 + 0.5 * signal.sawtooth(2 * np.pi * 11.0 * t, 0.25)))
    down = np.geomspace(eng.redline_rpm * 0.97, eng.idle_rpm, int(2.5 * SR))
    rpm = np.concatenate([lead, up, bounce, down, lead])
    n = len(rpm)
    cut = (signal.sawtooth(2 * np.pi * 11.0 * t, 0.25) > 0.3).astype(float)
    load = np.concatenate([np.full(len(lead), 0.06), np.full(len(up), 0.95), 0.95 * (1 - cut) + 0.02,
                           np.full(len(down), 0.02), np.full(len(lead), 0.06)])
    rpm = _smooth(rpm, 0.01) * (1 + _wander(n, rng, 0.003))
    return Profile(rpm, _smooth(load, 0.004), np.full(n, 2, np.int8), "limiter")


def profile_steady(rpm: float, load: float, dur=6.0, seed=0, wander=0.004) -> Profile:
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    return Profile(rpm * (1 + _wander(n, rng, wander)), np.full(n, load), np.full(n, 2, np.int8), "steady")


def _peaks(x, res, sr=SR):
    for f0, q, gdb in res:
        if f0 >= sr * 0.45:
            continue
        a = 10 ** (gdb / 40.0)
        w0 = 2 * np.pi * f0 / sr
        alpha = np.sin(w0) / (2 * q)
        b = [1 + alpha * a, -2 * np.cos(w0), 1 - alpha * a]
        aa = [1 + alpha / a, -2 * np.cos(w0), 1 - alpha / a]
        x = signal.lfilter(np.array(b) / aa[0], np.array(aa) / aa[0], x)
    return x


def _butter(x, fc, btype, order=2, sr=SR):
    sos = signal.butter(order, np.asarray(fc) / (sr / 2), btype=btype, output="sos")
    return signal.sosfilt(sos, x)


_KH = 16
_KK = np.arange(-_KH + 1, _KH + 1)


def _add_clicks(buf, pos, amp):
    n0 = np.floor(pos).astype(np.int64)
    frac = pos - n0
    x = _KK[None, :] - frac[:, None]
    h = np.sinc(0.92 * x) * 0.92 * (0.5 + 0.5 * np.cos(np.pi * np.clip(x / _KH, -1, 1)))
    idx = n0[:, None] + _KK[None, :]
    ok = (idx >= 0) & (idx < len(buf))
    np.add.at(buf, idx[ok], (amp[:, None] * h)[ok])


def _add_pulses(buf, pos, width, amp, gamma=0.55):
    n = len(buf)
    for p, w, a in zip(pos, width, amp):
        w = max(float(w), 8.0)
        i0 = int(np.ceil(p))
        i1 = min(n, int(p + w))
        if i0 >= n or i1 <= i0 or i0 < 0:
            continue
        x = (np.arange(i0, i1) - p) / w
        buf[i0:i1] += a * np.sin(np.pi * x ** gamma) ** 2


def _event_times(phi_rev, deg, state):
    """Times (in samples) at which crank angle crosses deg + 720*m."""
    first, last = phi_rev[0], phi_rev[-1]
    m0 = np.ceil((first - deg / 360.0) / 2.0)
    m1 = np.floor((last - deg / 360.0) / 2.0)
    if m1 < m0:
        return np.empty(0)
    ev_phi = deg / 360.0 + 2.0 * np.arange(m0, m1 + 1)
    pos = np.interp(ev_phi, phi_rev, np.arange(len(phi_rev)))
    keep = state[np.clip(pos.astype(int), 0, len(state) - 1)] > 0
    return pos[keep]


@dataclass
class Rendered:
    audio: np.ndarray
    sr: int
    rpm: np.ndarray
    load: np.ndarray
    state: np.ndarray
    meta: dict = field(default_factory=dict)


def render(eng: EngineModel, prof: Profile, position: str = "exhaust", seed: int = 0,
           rough: bool = False, gain: float = 0.3) -> Rendered:
    """Render one mono recording. The same engine seed gives the same cylinder imbalance."""
    assert position in POSITIONS, position
    erng = np.random.default_rng(1000 + eng.seed)
    rng = np.random.default_rng(seed)
    n = len(prof.rpm)
    rpm = np.maximum(prof.rpm, 0.0)
    phi = np.cumsum(rpm / 60.0) / SR + erng.random() * 2.0
    cyl_gain = 1.0 + eng.cyl_spread * erng.standard_normal(eng.cylinders)
    cyl_width = 1.0 + 0.5 * eng.cyl_spread * erng.standard_normal(eng.cylinders)
    firing = np.zeros(n)

    bank_soft = [np.zeros(n), np.zeros(n)]
    bank_click = [np.zeros(n), np.zeros(n)]
    mech = np.zeros(n)
    intake = np.zeros(n)
    for c, (deg, b) in enumerate(zip(eng.firing_deg, eng.bank)):
        pos = _event_times(phi, deg, prof.state)
        if len(pos) == 0:
            continue
        ip = np.clip(pos.astype(int), 0, n - 1)
        r_ev = np.maximum(rpm[ip], 60.0)
        ld = prof.load[ip]
        fired = (prof.state[ip] == 2).astype(float)
        jit = 1.0 + eng.cycle_jitter * rng.standard_normal(len(pos)) * (1.0 + 1.5 * (ld < 0.05))
        a = cyl_gain[c] * jit * (0.10 + 0.90 * ld ** 0.8) * (0.12 + 0.88 * fired)
        width = cyl_width[c] * (125.0 / 360.0) * (60.0 / r_ev) * SR
        dpos = pos + eng.bank_delay_ms[b] * 1e-3 * SR
        _add_pulses(bank_soft[b], dpos, width, a * eng.bank_gain[b])
        _add_clicks(bank_click[b], dpos, a * eng.bank_gain[b] * (0.6 + 2.4 * ld) * 6.0)
        _add_clicks(mech, pos + 0.0004 * SR, cyl_gain[c] * jit * (0.25 + 0.75 * ld) * fired + 0.05)
        vpos = _event_times(phi, (deg + 235.0) % 720.0, prof.state)
        _add_clicks(mech, vpos, np.full(len(vpos), 0.22 * (1 + 0.2 * erng.standard_normal())))
        ipos = _event_times(phi, (deg + 380.0) % 720.0, prof.state)
        iip = np.clip(ipos.astype(int), 0, n - 1)
        _add_pulses(intake, ipos, 1.3 * (150.0 / 360.0) * (60.0 / np.maximum(rpm[iip], 60.0)) * SR,
                    -(0.15 + 0.85 * prof.load[iip]) * cyl_gain[c])
        np.add.at(firing, ip, 1.0)

    running = (prof.state == 2).astype(float)
    turning = (prof.state > 0).astype(float)
    flow = (rpm / eng.redline_rpm) * (0.15 + 0.85 * prof.load) * running

    ex = np.zeros(n)
    for b in (0, 1):
        soft = bank_soft[b]
        soft = soft - _smooth(soft, 0.05)
        ex += _butter(soft, 2400.0 if b == 0 else 2000.0, "low") + 0.5 * _butter(bank_click[b], [180.0, 5200.0], "band")
    ex = _peaks(ex, eng.exhaust_res)
    env = _smooth(np.abs(ex), 0.004)
    turb = _butter(rng.standard_normal(n), [450.0, 6500.0], "band")
    ex_noise = turb * (0.035 * flow ** 1.3 + 0.9 * env * (0.10 + 0.10 * prof.load))
    exhaust = ex + ex_noise

    block = _peaks(_butter(mech, [250.0, 7000.0], "band"), eng.block_res)
    tick = _butter(rng.standard_normal(n), [2500.0, 9000.0], "band") * _smooth(np.abs(block), 0.002) * 0.6
    theta = 2 * np.pi * phi
    acc = np.zeros(n)
    for order, amp in eng.accessory_orders:
        acc += amp * np.sin(order * theta + erng.random() * 6.28) * turning * (0.4 + 0.6 * rpm / eng.redline_rpm)
    fan = (0.010 * np.sin(2 * np.pi * 118.0 * np.arange(n) / SR)
           + 0.004 * _butter(rng.standard_normal(n), [200.0, 3000.0], "band"))
    starter = np.zeros(n)
    cr = prof.state == 1
    if cr.any():
        starter = 0.05 * np.sin(2 * np.pi * np.cumsum(np.where(cr, 900.0 + 3.0 * rpm, 0.0)) / SR) * cr
        starter += 0.03 * _butter(rng.standard_normal(n), [800.0, 4000.0], "band") * cr
    intake_s = _peaks(_butter(intake - _smooth(intake, 0.05), 900.0, "low"), ((140, 3.0, 8.0), (410, 4.0, 5.0)))
    bay = 0.9 * block + tick + acc + fan + starter + 0.55 * intake_s + 0.16 * _butter(exhaust, 500.0, "low")

    if position == "exhaust":
        y = exhaust + 0.02 * _butter(block, 3000.0, "low") + 0.002 * rng.standard_normal(n)
    elif position == "engine_bay":
        y = 0.75 * bay + 0.001 * rng.standard_normal(n)
    else:
        boom = _peaks(_butter(exhaust, 260.0, "low", order=3), ((46, 5.0, 9.0), (112, 6.0, 7.0)))
        fw = _butter(bay, 900.0, "low", order=2)
        hvac = _butter(rng.standard_normal(n), [60.0, 1200.0], "band") * 0.006
        y = 0.55 * boom + 0.5 * fw + hvac

    y = _butter(y, 28.0, "high")
    y = gain * y
    if rough:
        y = y + 0.006 * np.sin(2 * np.pi * 50.0 * np.arange(n) / SR)
        y = y + _butter(rng.standard_normal(n), 300.0, "low") * 0.02 * (1 + _wander(n, rng, 0.8, 0.3)).clip(0)
        lvl = np.sqrt(_smooth(y ** 2, 0.25)) + 1e-4
        y = y * (0.12 / lvl) ** 0.5
        y = np.tanh(1.6 * y) / 1.6
    return Rendered(y.astype(np.float32), SR, rpm.astype(np.float32), prof.load.astype(np.float32),
                    prof.state.copy(), {"engine": eng.name, "position": position, "kind": prof.kind,
                                        "seed": seed, "rough": rough, "gain": gain})


PROFILES = {
    "idle": profile_idle,
    "rev": profile_blips,
    "sweep": profile_sweep,
    "hold": profile_holds,
    "cold_start": profile_cold_start,
    "limiter": profile_limiter,
}


def render_case(engine: str, kind: str, position: str, seed: int = 0, rough: bool = False, **kw) -> Rendered:
    eng = ENGINES[engine]
    prof = PROFILES[kind](eng, seed=seed, **kw)
    return render(eng, prof, position, seed=seed, rough=rough)


def render_steady(engine: str, rpm: float, load: float, position: str, dur=6.0, seed=99, wander=0.004) -> Rendered:
    eng = ENGINES[engine]
    return render(eng, profile_steady(rpm, load, dur, seed, wander), position, seed=seed)
