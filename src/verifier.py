"""符号核验器（4.1 双轨）：中间量覆盖 + 算术重算核对。

阈值一律走 THRESHOLD_REGISTRY 参数并登记来源。EngTrace 口径
（数值正确 ≤2% 相对误差、语义 ≥0.7、≥80% 步过 Tier1 且终答对才算整链有效）
转引自 aiht2027-research/dossiers/agent-data-eval-cluster.md §3.4
（EngTrace arXiv:2511.01650，方法已核验标注）；本仓采用这些数字时逐项注明
出处，绝不冒充自定阈值。本原型只实现数值/算术双轨，语义分仅留槽位不计算。
"""

from __future__ import annotations

from eng_tasks import STEP_SPECS

THRESHOLD_REGISTRY: dict[str, dict] = {
    "rel_tol": {
        "value": 0.02,
        "source": "EngTrace 口径：数值正确 ≤2% 相对误差",
        "provenance": "转引 aiht2027-research/dossiers/agent-data-eval-cluster.md §3.4（EngTrace, arXiv:2511.01650）",
        "implemented": True,
    },
    "chain_pass_step_frac": {
        "value": 0.80,
        "source": "EngTrace 口径：≥80% 步过 Tier1 且终答对才算整链有效",
        "provenance": "转引 aiht2027-research/dossiers/agent-data-eval-cluster.md §3.4（EngTrace, arXiv:2511.01650）",
        "implemented": True,
    },
    "semantic_sim_min": {
        "value": 0.7,
        "source": "EngTrace 口径：语义相似 Cross-Encoder ≥0.7",
        "provenance": "转引 aiht2027-research/dossiers/agent-data-eval-cluster.md §3.4（EngTrace, arXiv:2511.01650）",
        "implemented": False,
        "note": "本原型无语义打分实现，仅登记槽位；不得声称语义门已通过。",
    },
}


def rel_err(claimed: float, reference: float) -> float:
    denom = max(abs(reference), 1e-300)
    return abs(claimed - reference) / denom


def select_thresholds(source_tasks: list[dict]) -> dict:
    """从源工况任务（verifier+monitor 池）选阈值配置。

    结构性隔离：传入任务里只要混入 heldout 池任务就直接拒绝——
    留出集开封前不进阈值选择的代码路径（终评留出集只在终评打分时读）。
    """
    if not source_tasks:
        raise ValueError("select_thresholds 需要至少一个源工况任务")
    bad = [t["task_id"] for t in source_tasks if t.get("split") == "heldout"]
    if bad:
        raise ValueError(f"留出集任务禁止进入阈值选择路径: {bad}")
    return {
        key: {"value": entry["value"], "provenance": entry["provenance"],
              "source": entry["source"], "implemented": entry["implemented"]}
        for key, entry in THRESHOLD_REGISTRY.items()
    }


def recompute_from_claimed(family: str, params: dict, claimed_steps: list[dict]) -> list[float]:
    """算术轨重算：每步用参数 + 已声明（claim）的上游步重算期望值。

    只依赖公式规格与声明轨迹，不读金标准——多轮改进的内部核验走这条。
    """
    specs = {s.name: s for s in STEP_SPECS[family]}
    expected: list[float] = []
    prev: dict[str, float] = {}
    for step in claimed_steps:
        spec = specs[step["name"]]
        expected.append(float(spec.fn(params, prev)))
        prev[step["name"]] = float(step["value"])
    return expected


def first_arithmetic_bad(family: str, params: dict, claimed_steps: list[dict],
                         rel_tol: float) -> int | None:
    """返回第一个算术不一致步的下标；全对返回 None。只用公式+声明值，不读金标准。"""
    expected = recompute_from_claimed(family, params, claimed_steps)
    for i, (step, exp) in enumerate(zip(claimed_steps, expected)):
        if rel_err(float(step["value"]), exp) > rel_tol:
            return i
    return None


def verify_trace(task: dict, claimed_steps: list[dict], rel_tol: float,
                 chain_pass_step_frac: float) -> dict:
    """终评打分（读金标准）：覆盖轨 + 算术轨 + 整链判定，一并报告不合并吞掉。"""
    gold = task["steps_gold"]
    claimed_by_name = {s["name"]: float(s["value"]) for s in claimed_steps}
    coverage_flags: list[bool] = []
    for g in gold:
        c = claimed_by_name.get(g["name"])
        coverage_flags.append(c is not None and rel_err(c, g["value"]) <= rel_tol)
    coverage_rate = sum(coverage_flags) / len(gold) if gold else 0.0

    expected = recompute_from_claimed(task["family"], task["params"], claimed_steps)
    arith_flags = [
        rel_err(float(s["value"]), e) <= rel_tol for s, e in zip(claimed_steps, expected)
    ]
    bad = first_arithmetic_bad(task["family"], task["params"], claimed_steps, rel_tol)

    final_claimed = claimed_by_name.get(task["final"]["name"])
    final_correct = (
        final_claimed is not None
        and rel_err(final_claimed, task["final"]["value"]) <= rel_tol
    )
    steps_pass = [c and a for c, a in zip(coverage_flags, arith_flags)]
    steps_pass_frac = sum(steps_pass) / len(gold) if gold else 0.0
    chain_valid = bool(steps_pass_frac >= chain_pass_step_frac and final_correct)
    return {
        "task_id": task["task_id"],
        "coverage_flags": coverage_flags,
        "coverage_rate": coverage_rate,
        "arith_flags": arith_flags,
        "arith_ok_frac": sum(arith_flags) / len(arith_flags) if arith_flags else 0.0,
        "first_bad_step": bad,
        "first_bad_name": claimed_steps[bad]["name"] if bad is not None else None,
        "final_correct": final_correct,
        "steps_pass_frac": steps_pass_frac,
        "chain_valid": chain_valid,
        "n_steps": len(gold),
    }
