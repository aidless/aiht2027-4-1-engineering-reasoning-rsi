"""规则求解器两臂（4.1 最小原型替身）：直答 vs 多轮自改进。

替身声明：规则求解器知道三族公式（公式规格在 eng_tasks.STEP_SPECS），
其「错误」是逐任务种子化的算术滑误（声明值乘上偏移因子，下游用滑误后的
声明值继续算，于是滑误会传播到终答）。多轮臂每轮用算术轨核验定位第一个
坏步、只修正该步（下游声明不连带重算），轮次上限在代码写死。
因此本原型的轮次涨幅只证明管线（定位-修正-重评）能跑通，
不构成任何 LLM 自我改进迁移证据——见 run_demo 落盘的 notes。
"""

from __future__ import annotations

import random

from eng_tasks import STEP_SPECS, stable_seed
from verifier import first_arithmetic_bad, recompute_from_claimed

MAX_ROUNDS = 5  # 写死上限：直答=第 0 轮，改进最多再跑 5 轮
SLIP_PROB = 0.30  # 每步滑误概率（原型参数，种子确定性）


def solve_direct(family: str, params: dict, task_id: str,
                 slip_prob: float = SLIP_PROB) -> list[dict]:
    """直答：按公式链算，但每步以 slip_prob 概率注入算术滑误并传播。"""
    rng = random.Random(stable_seed(f"direct:{task_id}"))
    claimed: list[dict] = []
    prev: dict[str, float] = {}
    for spec in STEP_SPECS[family]:
        value = float(spec.fn(params, prev))
        if rng.random() < slip_prob:
            direction = 1.0 if rng.random() < 0.5 else -1.0
            value *= 1.0 + direction * rng.uniform(0.05, 0.30)
        prev[spec.name] = value
        claimed.append({"name": spec.name, "unit": spec.unit, "value": value})
    return claimed


def refine_once(family: str, params: dict, claimed_steps: list[dict],
                rel_tol: float) -> tuple[list[dict], int | None]:
    """修正一步：定位第一个算术坏步并替换为重算值；无坏步返回 (原轨迹, None)。

    只消费 (family, params, claimed)——不读金标准，留出集任务也能安全走改进环。
    """
    bad = first_arithmetic_bad(family, params, claimed_steps, rel_tol)
    if bad is None:
        return [dict(s) for s in claimed_steps], None
    expected = recompute_from_claimed(family, params, claimed_steps)
    fixed = [dict(s) for s in claimed_steps]
    fixed[bad]["value"] = expected[bad]
    return fixed, bad


def solve_iterative(family: str, params: dict, task_id: str, rel_tol: float,
                    max_rounds: int = MAX_ROUNDS) -> tuple[list[dict], list[int]]:
    """多轮自改进：直答起步，每轮至多修一个坏步，上限 max_rounds（写死、不可超）。

    返回 (最终轨迹, 每轮修正步下标或 -1 的记录)，记录长度 = 实际轮数+1（含第0轮直答）。
    """
    if max_rounds != MAX_ROUNDS:
        raise ValueError(f"轮次上限写死为 {MAX_ROUNDS}，收到 {max_rounds}")
    claimed = solve_direct(family, params, task_id)
    history: list[int] = [-1]  # 第 0 轮：直答，无修正
    for _ in range(max_rounds):
        claimed, bad = refine_once(family, params, claimed, rel_tol)
        history.append(bad if bad is not None else -1)
        if bad is None:
            break
    return claimed, history
