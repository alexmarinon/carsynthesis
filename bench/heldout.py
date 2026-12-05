"""Held-out benchmark cases: engines, resonances and seeds the prototypes never saw."""
from carsynth.testing import synth_engine as se

import common

_RES_A = ((70, 3.0, 10.0), (150, 4.0, 5.0), (260, 5.0, 7.0), (520, 4.0, 4.0), (1100, 3.0, 3.0))
_RES_B = ((120, 4.0, 7.0), (240, 3.0, 8.0), (410, 6.0, 4.0), (800, 4.0, 5.0), (1900, 3.0, 2.0))
_BLK_A = ((300, 4.0, 6.0), (760, 5.0, 8.0), (1600, 6.0, 5.0), (4200, 4.0, 5.0))
_ACC_A = ((5.13, 0.02), (11.2, 0.01), (31.0, 0.003))

NEW = {
    "i4_hi": (se.EngineModel("i4_hi", se._even(4), (0, 0, 0, 0), idle_rpm=1150, redline_rpm=9000, exhaust_res=_RES_B,
                             block_res=_BLK_A, accessory_orders=_ACC_A, cyl_spread=0.04, seed=41), "i4"),
    "i4_lazy": (se.EngineModel("i4_lazy", se._even(4), (0, 0, 0, 0), idle_rpm=720, redline_rpm=5200, exhaust_res=_RES_A,
                               cyl_spread=0.12, cycle_jitter=0.10, seed=42), "i4"),
    "v8_cross_b": (se.EngineModel("v8_cross_b", se._even(8), (0, 1, 1, 0, 1, 0, 0, 1), idle_rpm=620, redline_rpm=6000,
                                  bank_delay_ms=(0.0, 0.7), bank_gain=(1.0, 0.7), exhaust_res=_RES_A, block_res=_BLK_A,
                                  seed=81), "v8_cross"),
    "v8_cross_c": (se.EngineModel("v8_cross_c", se._even(8), (0, 1, 1, 0, 1, 0, 0, 1), idle_rpm=800, redline_rpm=7000,
                                  bank_delay_ms=(0.0, 1.8), bank_gain=(1.0, 0.25), exhaust_res=_RES_B,
                                  accessory_orders=_ACC_A, seed=82), "v8_cross"),
    "i6_b": (se.EngineModel("i6_b", se._even(6), (0,) * 6, idle_rpm=650, redline_rpm=6800, exhaust_res=_RES_B,
                            block_res=_BLK_A, seed=61), "i6"),
    "v6_odd": (se.EngineModel("v6_odd", (0, 90, 240, 330, 480, 570), (0, 1, 0, 1, 0, 1), idle_rpm=750, redline_rpm=6200,
                              bank_delay_ms=(0.0, 0.9), bank_gain=(1.0, 0.7), exhaust_res=_RES_A, seed=62), "v6"),
    "v12_b": (se.EngineModel("v12_b", se._even(12), (0, 1) * 6, idle_rpm=950, redline_rpm=8800,
                             bank_delay_ms=(0.0, 0.5), bank_gain=(1.0, 0.8), exhaust_res=_RES_B, accessory_orders=_ACC_A,
                             seed=121), "v12"),
    "i3_b": (se.EngineModel("i3_b", se._even(3), (0, 0, 0), idle_rpm=1000, redline_rpm=6200, exhaust_res=_RES_A,
                            block_res=_BLK_A, seed=31), "i3"),
    "boxer4_b": (se.EngineModel("boxer4_b", se._even(4), (0, 1, 1, 0), idle_rpm=750, redline_rpm=7200,
                                bank_delay_ms=(0.0, 3.1), bank_gain=(1.0, 0.75), exhaust_res=_RES_B, seed=43), "boxer4"),
    "i5_b": (se.EngineModel("i5_b", se._even(5), (0,) * 5, idle_rpm=900, redline_rpm=7600, exhaust_res=_RES_A,
                            accessory_orders=_ACC_A, seed=51), "i5"),
}
for _name, (_model, _layout) in NEW.items():
    se.ENGINES[_name] = _model
    common.LAYOUT_ALIAS[_name] = _layout

TRACKER_CASES = [
    ("i4_hi", "idle", "exhaust", 7, False), ("i4_hi", "rev", "exhaust", 7, False), ("i4_hi", "sweep", "engine_bay", 7, False),
    ("i4_hi", "limiter", "interior", 7, False), ("i4_lazy", "rev", "interior", 7, False), ("i4_lazy", "cold_start", "engine_bay", 7, False),
    ("i4_lazy", "hold", "exhaust", 7, True), ("v8_cross_b", "idle", "interior", 7, False), ("v8_cross_b", "rev", "exhaust", 7, False),
    ("v8_cross_b", "sweep", "engine_bay", 7, False), ("v8_cross_c", "rev", "exhaust", 7, False), ("v8_cross_c", "idle", "exhaust", 7, False),
    ("v8_cross_c", "cold_start", "exhaust", 7, False), ("v8_cross_c", "sweep", "interior", 7, True), ("i6_b", "rev", "exhaust", 7, False),
    ("i6_b", "idle", "engine_bay", 7, False), ("i6_b", "limiter", "exhaust", 7, False), ("v6_odd", "rev", "exhaust", 7, False),
    ("v6_odd", "idle", "exhaust", 7, False), ("v6_odd", "sweep", "exhaust", 7, False), ("v12_b", "rev", "exhaust", 7, False),
    ("v12_b", "sweep", "interior", 7, False), ("v12_b", "idle", "engine_bay", 7, True), ("i3_b", "rev", "engine_bay", 7, False),
    ("i3_b", "cold_start", "interior", 7, False), ("i3_b", "sweep", "exhaust", 7, False), ("boxer4_b", "rev", "exhaust", 7, False),
    ("boxer4_b", "idle", "interior", 7, False), ("boxer4_b", "hold", "engine_bay", 7, False), ("i5_b", "rev", "exhaust", 7, False),
    ("i5_b", "idle", "exhaust", 7, False), ("i5_b", "limiter", "engine_bay", 7, True),
]

LOOP_SESSIONS = [
    {"engine": "i4_hi", "position": "exhaust", "tier": "poor", "seed": 7},
    {"engine": "v8_cross_b", "position": "exhaust", "tier": "rich", "seed": 7},
    {"engine": "v6_odd", "position": "engine_bay", "tier": "poor", "seed": 7},
    {"engine": "v12_b", "position": "interior", "tier": "poor", "seed": 7},
    {"engine": "i3_b", "position": "exhaust", "tier": "poor", "seed": 7},
    {"engine": "boxer4_b", "position": "interior", "tier": "rich", "seed": 7},
]
