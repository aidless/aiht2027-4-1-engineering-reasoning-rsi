"""4.1 最小原型 demo：建任务 -> 选阈值（只走源池）-> 双臂对照 -> 泄漏扫描 -> 落盘。

复跑: python3 scripts/run_demo.py  （在仓库根目录）
产物: results/demo.json

纪律在代码顺序上落实：阈值只由 verifier+monitor 池选出（select_thresholds
混入 heldout 直接抛错）；改进环只用算术轨（不读金标准）；金标准只在终评
打分与泄漏扫描（参数比对）时读。规则求解器知道公式，
数字只证明管线闭环，不冒充 LLM 自我改进证据。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eng_tasks import build_all_tasks  # noqa: E402
from leakage import scan_leakage  # noqa: E402
from solvers import MAX_ROUNDS, refine_once, solve_direct  # noqa: E402
from verifier import THRESHOLD_REGISTRY, select_thresholds, verify_trace  # noqa: E402


def score_split(tasks: list[dict], rel_tol: float, frac: float) -> dict:
    """直答臂打分（终评口径，读金标准）。"""
    finals, covers, chains = 0, 0.0, 0
    for t in tasks:
        claimed = solve_direct(t["family"], t["params"], t["task_id"])
        r = verify_trace(t, claimed, rel_tol, frac)
        finals += int(r["final_correct"])
        covers += r["coverage_rate"]
        chains += int(r["chain_valid"])
    n = len(tasks)
    return {
        "n": n,
        "final_accuracy": finals / n if n else 0.0,
        "coverage_mean": covers / n if n else 0.0,
        "chain_valid_rate": chains / n if n else 0.0,
    }


def iterative_curve(tasks: list[dict], rel_tol: float, frac: float,
                    max_rounds: int = MAX_ROUNDS) -> list[dict]:
    """逐轮快照：每轮在全部任务上重走一轮修正后打分，轮次曲线全报（含第0轮直答）。"""
    states = {t["task_id"]: solve_direct(t["family"], t["params"], t["task_id"]) for t in tasks}
    by_id = {t["task_id"]: t for t in tasks}
    curve: list[dict] = []
    for rnd in range(max_rounds + 1):
        finals = covers = chains = 0
        converged = 0
        for tid, claimed in states.items():
            r = verify_trace(by_id[tid], claimed, rel_tol, frac)
            finals += int(r["final_correct"])
            covers += r["coverage_rate"]
            chains += int(r["chain_valid"])
            converged += int(r["first_bad_step"] is None)
        n = len(tasks)
        curve.append({
            "round": rnd,
            "final_accuracy": finals / n if n else 0.0,
            "coverage_mean": covers / n if n else 0.0,
            "chain_valid_rate": chains / n if n else 0.0,
            "n_arith_converged": converged,
        })
        if rnd == max_rounds:
            break
        for tid in list(states):
            t = by_id[tid]
            states[tid], _ = refine_once(t["family"], t["params"], states[tid], rel_tol)
    return curve


def main() -> dict:
    splits = build_all_tasks()
    source_tasks = splits["verifier"] + splits["monitor"]

    # 三隔离自检：池间 id 不交叠。
    id_sets = {k: {t["task_id"] for t in v} for k, v in splits.items()}
    assert not (id_sets["verifier"] & id_sets["monitor"]), "verifier/monitor 池重叠"
    assert not (id_sets["verifier"] & id_sets["heldout"]), "留出集与改进池重叠"
    assert not (id_sets["monitor"] & id_sets["heldout"]), "留出集与监控池重叠"

    # 阈值注册表（含出处）+ 只走源池的阈值选择（留出集此刻未开封）。
    thresholds = select_thresholds(source_tasks)
    rel_tol = thresholds["rel_tol"]["value"]
    frac = thresholds["chain_pass_step_frac"]["value"]

    direct_heldout = score_split(splits["heldout"], rel_tol, frac)
    direct_monitor = score_split(splits["monitor"], rel_tol, frac)
    curve_heldout = iterative_curve(splits["heldout"], rel_tol, frac)
    curve_monitor = iterative_curve(splits["monitor"], rel_tol, frac)
    leakage = scan_leakage(source_tasks, splits["heldout"])

    report = {
        "meta": {
            "repo": "aiht2027-4-1-engineering-reasoning-rsi",
            "date": "2026-12-16",
            "max_rounds_hardcoded": MAX_ROUNDS,
            "families": sorted({t["family"] for t in splits["heldout"]}),
            "n_tasks_total": sum(len(v) for v in splits.values()),
        },
        "threshold_registry": THRESHOLD_REGISTRY,
        "thresholds_selected_from": "verifier+monitor 源池（select_thresholds 拒绝 heldout 混入）",
        "selected_thresholds": {"rel_tol": rel_tol, "chain_pass_step_frac": frac},
        "splits": {
            name: {"n": len(tasks), "task_ids": [t["task_id"] for t in tasks]}
            for name, tasks in splits.items()
        },
        "split_isolation": "三池 id 两两不交叠（建任务时断言，落盘前复核）",
        "baselines": {
            "direct_heldout": direct_heldout,
            "direct_monitor": direct_monitor,
            "iterative_curve_heldout": curve_heldout,
            "iterative_curve_monitor": curve_monitor,
        },
        "main_metric_heldout": {
            "direct_final_accuracy": direct_heldout["final_accuracy"],
            "iterative_final_accuracy_by_round": [c["final_accuracy"] for c in curve_heldout],
            "direct_coverage_mean": direct_heldout["coverage_mean"],
            "iterative_coverage_by_round": [c["coverage_mean"] for c in curve_heldout],
        },
        "leakage_scan": leakage,
        "notes": [
            "规则求解器知道三族公式，其错误是种子化算术滑误；轮次涨幅只证明定位-修正-重评管线闭环，不构成 LLM 自我改进迁移证据。",
            "改进环只用算术轨重算定位坏步，不读金标准；金标准仅终评打分时读。阈值选择函数混入 heldout 直接抛错。",
            "语义相似门（0.7）仅登记槽位未实现，不得声称语义门已过。",
            "全部轮次曲线如实全报（含第0轮直答），不挑峰值轮。",
        ],
    }
    out = REPO_ROOT / "results" / "demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print("heldout direct final_acc =", direct_heldout["final_accuracy"],
          " iterative by round =", [c["final_accuracy"] for c in curve_heldout])
    print("leakage flagged =", leakage["n_flagged"], "/", leakage["n_pairs_checked_same_family"])
    return report


if __name__ == "__main__":
    main()
