"""4.1 工程推理任务族：手写模板 + 代码计算金标准中间量序列。

三族长链任务（梁弯矩 / 电路 / 两层板热传导），每步是一个可核验中间量
（名称 + 单位 + 数值），终答 = 链末步。金标准全部由下方公式函数计算，
不手填数字。任务按工况切三隔离池：verifier（改进信号，只能用源工况）、
monitor（过程监控，源工况）、heldout（未见工况，参数域外推，终评才开封）。

只用标准库。参数抽样用固定种子的 Random，保证可复跑。
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class StepSpec:
    """一步推导：fn(params, prev) -> float。prev 是已算步名->值的字典。"""

    name: str
    unit: str
    fn: Callable[[dict, dict], float]


# --- 族 1：简支梁均布载荷弯矩链 -------------------------------------------
# 参数: w_N_per_m 均布载荷, L_m 跨度, b_m 截面宽, h_m 截面高
BEAM_STEPS = [
    StepSpec("R_A", "N", lambda p, _: p["w_N_per_m"] * p["L_m"] / 2.0),
    StepSpec("R_B", "N", lambda p, _: p["w_N_per_m"] * p["L_m"] / 2.0),
    StepSpec("M_max", "N*m", lambda p, _: p["w_N_per_m"] * p["L_m"] ** 2 / 8.0),
    StepSpec("I", "m^4", lambda p, _: p["b_m"] * p["h_m"] ** 3 / 12.0),
    StepSpec("sigma_max", "MPa", lambda p, s: s["M_max"] * (p["h_m"] / 2.0) / s["I"] / 1e6),
]

# --- 族 2：分压 + 负载电路链 ----------------------------------------------
# 参数: Vs_V 电源, R1_ohm 串联电阻, R2_ohm 并联上臂, RL_ohm 负载
CIRCUIT_STEPS = [
    StepSpec("R_par", "ohm", lambda p, _: p["R2_ohm"] * p["RL_ohm"] / (p["R2_ohm"] + p["RL_ohm"])),
    StepSpec("R_total", "ohm", lambda p, s: p["R1_ohm"] + s["R_par"]),
    StepSpec("I_total", "A", lambda p, s: p["Vs_V"] / s["R_total"]),
    StepSpec("V_par", "V", lambda p, s: s["I_total"] * s["R_par"]),
    StepSpec("I_load", "A", lambda p, s: s["V_par"] / p["RL_ohm"]),
    StepSpec("P_load", "W", lambda p, s: s["V_par"] * s["I_load"]),
]

# --- 族 3：两层平板稳态热传导链 -------------------------------------------
# 参数: k1_W_per_mK/k2_W_per_mK 导热系数, d1_m/d2_m 层厚, A_m2 面积,
#       T_hot_C 热面温度, T_cold_C 冷面温度
HEAT_STEPS = [
    StepSpec("Rth_1", "K/W", lambda p, _: p["d1_m"] / (p["k1_W_per_mK"] * p["A_m2"])),
    StepSpec("Rth_2", "K/W", lambda p, _: p["d2_m"] / (p["k2_W_per_mK"] * p["A_m2"])),
    StepSpec("Rth_total", "K/W", lambda p, s: s["Rth_1"] + s["Rth_2"]),
    StepSpec("Q", "W", lambda p, s: (p["T_hot_C"] - p["T_cold_C"]) / s["Rth_total"]),
    StepSpec("T_interface", "degC", lambda p, s: p["T_cold_C"] + s["Q"] * s["Rth_2"]),
    StepSpec("q_flux", "W/m^2", lambda p, s: s["Q"] / p["A_m2"]),
]

STEP_SPECS: dict[str, list[StepSpec]] = {
    "beam_uniform": BEAM_STEPS,
    "circuit_divider": CIRCUIT_STEPS,
    "heat_slab": HEAT_STEPS,
}

INSTRUCTIONS = {
    "beam_uniform": (
        "Simply supported beam, span L={L_m:.4g} m, uniform load w={w_N_per_m:.4g} N/m, "
        "rectangular section b={b_m:.4g} m, h={h_m:.4g} m. Compute step by step: support "
        "reactions R_A and R_B, midspan moment M_max, section moment of inertia I, and "
        "maximum bending stress sigma_max. Give every intermediate value with its unit."
    ),
    "circuit_divider": (
        "DC circuit: source Vs={Vs_V:.4g} V in series with R1={R1_ohm:.4g} ohm, feeding a "
        "parallel pair R2={R2_ohm:.4g} ohm and load RL={RL_ohm:.4g} ohm. Compute step by step: "
        "parallel resistance R_par, total resistance R_total, total current I_total, voltage "
        "across the parallel pair V_par, load current I_load, and power dissipated in the load "
        "P_load. Give every intermediate value with its unit."
    ),
    "heat_slab": (
        "Two-layer slab in steady conduction: layer1 k={k1_W_per_mK:.4g} W/mK, d={d1_m:.4g} m; "
        "layer2 k={k2_W_per_mK:.4g} W/mK, d={d2_m:.4g} m; area A={A_m2:.4g} m^2; hot face "
        "T_hot={T_hot_C:.4g} degC, cold face T_cold={T_cold_C:.4g} degC. Compute step by step: "
        "thermal resistances Rth_1 and Rth_2, total resistance Rth_total, heat rate Q, interface "
        "temperature T_interface, and heat flux q_flux. Give every intermediate value with its unit."
    ),
}

# 源工况参数域（verifier/monitor 池）与未见工况参数域（heldout 池，外推构造：
# heldout 的关键参数整体落在源域之外，不是源域内插值）。
SOURCE_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "beam_uniform": {
        "w_N_per_m": (4000.0, 12000.0),
        "L_m": (3.0, 6.0),
        "b_m": (0.15, 0.30),
        "h_m": (0.25, 0.50),
    },
    "circuit_divider": {
        "Vs_V": (9.0, 24.0),
        "R1_ohm": (47.0, 220.0),
        "R2_ohm": (100.0, 470.0),
        "RL_ohm": (100.0, 1000.0),
    },
    "heat_slab": {
        "k1_W_per_mK": (0.04, 0.40),
        "k2_W_per_mK": (0.5, 50.0),
        "d1_m": (0.05, 0.20),
        "d2_m": (0.02, 0.10),
        "A_m2": (1.0, 4.0),
        "T_hot_C": (80.0, 200.0),
        "T_cold_C": (0.0, 25.0),
    },
}

# 未见工况域：每个族至少两个关键参数整段外推到源域之外（上方高侧）。
HELDOUT_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "beam_uniform": {
        "w_N_per_m": (14000.0, 20000.0),   # 高于源域上限 12000
        "L_m": (7.0, 9.0),                  # 高于源域上限 6.0
        "b_m": (0.15, 0.30),
        "h_m": (0.50, 0.65),                # 高于源域上限 0.50
    },
    "circuit_divider": {
        "Vs_V": (30.0, 48.0),               # 高于源域上限 24
        "R1_ohm": (47.0, 220.0),
        "R2_ohm": (100.0, 470.0),
        "RL_ohm": (1200.0, 2200.0),         # 高于源域上限 1000
    },
    "heat_slab": {
        "k1_W_per_mK": (0.04, 0.40),
        "k2_W_per_mK": (0.5, 50.0),
        "d1_m": (0.05, 0.20),
        "d2_m": (0.02, 0.10),
        "A_m2": (5.0, 8.0),                 # 高于源域上限 4.0
        "T_hot_C": (240.0, 320.0),          # 高于源域上限 200
        "T_cold_C": (0.0, 25.0),
    },
}

# 每族每池任务数：合计 3 族 * (5+4+5) = 42 个任务（落在 20-50 区间内）。
TASKS_PER_SPLIT = {"verifier": 5, "monitor": 4, "heldout": 5}
SEED_BASE = 20261216


def compute_gold_steps(family: str, params: dict) -> list[dict]:
    """按公式链从工况参数算金标准中间量序列（不读任何外部数据）。"""
    out: list[dict] = []
    prev: dict[str, float] = {}
    for spec in STEP_SPECS[family]:
        value = float(spec.fn(params, prev))
        prev[spec.name] = value
        out.append({"name": spec.name, "unit": spec.unit, "value": value})
    return out


def _draw_params(rng: random.Random, ranges: dict[str, tuple[float, float]]) -> dict:
    return {k: rng.uniform(lo, hi) for k, (lo, hi) in ranges.items()}


def build_task(family: str, split: str, idx: int, params: dict) -> dict:
    gold = compute_gold_steps(family, params)
    return {
        "task_id": f"{family}-{split}-{idx:02d}",
        "family": family,
        "split": split,
        "params": dict(params),
        "instruction": INSTRUCTIONS[family].format(**params),
        "steps_gold": gold,
        "final": {"name": gold[-1]["name"], "unit": gold[-1]["unit"], "value": gold[-1]["value"]},
        # 允许误差的来源在 verifier.THRESHOLD_REGISTRY 登记（EngTrace 口径），此处只引用键名。
        "allowed_rel_err_key": "rel_tol",
    }


def build_all_tasks() -> dict[str, list[dict]]:
    """确定性生成三隔离池；同族同池任务用不同种子抽参数，池间参数域按上表分开。"""
    splits: dict[str, list[dict]] = {"verifier": [], "monitor": [], "heldout": []}
    for fi, family in enumerate(sorted(STEP_SPECS)):
        for si, split in enumerate(("verifier", "monitor", "heldout")):
            ranges = HELDOUT_RANGES[family] if split == "heldout" else SOURCE_RANGES[family]
            for idx in range(TASKS_PER_SPLIT[split]):
                # 种子只由 (族, 池, 序号) 决定：可复跑；不同池抽到不同参数点。
                seed = SEED_BASE + fi * 10000 + si * 1000 + idx
                rng = random.Random(seed)
                params = _draw_params(rng, ranges)
                splits[split].append(build_task(family, split, idx, params))
    return splits


def stable_seed(text: str) -> int:
    """由字符串派生稳定种子（求解器逐任务随机源，不依赖全局 RNG 状态）。"""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
