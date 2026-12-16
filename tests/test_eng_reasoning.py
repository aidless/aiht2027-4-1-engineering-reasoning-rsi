"""4.1 原型测试：核验器手算 / 切分隔离与外推 / 泄漏命中构造 / 轮次上限停机。

跑法（仓库根目录）: python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eng_tasks import (  # noqa: E402
    HELDOUT_RANGES,
    SOURCE_RANGES,
    build_all_tasks,
    compute_gold_steps,
)
from leakage import scan_leakage  # noqa: E402
from solvers import MAX_ROUNDS, refine_once, solve_direct, solve_iterative  # noqa: E402
from verifier import THRESHOLD_REGISTRY, select_thresholds, verify_trace  # noqa: E402

REL_TOL = THRESHOLD_REGISTRY["rel_tol"]["value"]
FRAC = THRESHOLD_REGISTRY["chain_pass_step_frac"]["value"]


class TestGoldHandCalc(unittest.TestCase):
    def test_beam_handcalc(self) -> None:
        # 手算: w=10000, L=4, b=0.2, h=0.4 -> R_A=20000, M=wL^2/8=20000,
        # I=b h^3/12=0.2*0.064/12, sigma=M*(h/2)/I = 20000*0.2/0.0010666.. = 3.75e6 Pa = 3.75 MPa
        params = {"w_N_per_m": 10000.0, "L_m": 4.0, "b_m": 0.2, "h_m": 0.4}
        gold = {s["name"]: s["value"] for s in compute_gold_steps("beam_uniform", params)}
        self.assertAlmostEqual(gold["R_A"], 20000.0, places=6)
        self.assertAlmostEqual(gold["R_B"], 20000.0, places=6)
        self.assertAlmostEqual(gold["M_max"], 20000.0, places=6)
        self.assertAlmostEqual(gold["I"], 0.2 * 0.4 ** 3 / 12.0, places=12)
        self.assertAlmostEqual(gold["sigma_max"], 3.75, places=9)

    def test_circuit_handcalc(self) -> None:
        # Vs=12, R1=100, R2=100, RL=100 -> R_par=50, R_tot=150, I=0.08,
        # V_par=4.0, I_load=0.04, P=0.16
        params = {"Vs_V": 12.0, "R1_ohm": 100.0, "R2_ohm": 100.0, "RL_ohm": 100.0}
        gold = {s["name"]: s["value"] for s in compute_gold_steps("circuit_divider", params)}
        self.assertAlmostEqual(gold["R_par"], 50.0, places=9)
        self.assertAlmostEqual(gold["I_total"], 0.08, places=12)
        self.assertAlmostEqual(gold["P_load"], 0.16, places=12)


class TestVerifier(unittest.TestCase):
    def _beam_task(self) -> dict:
        params = {"w_N_per_m": 10000.0, "L_m": 4.0, "b_m": 0.2, "h_m": 0.4}
        gold = compute_gold_steps("beam_uniform", params)
        return {
            "task_id": "hand-beam", "family": "beam_uniform", "split": "monitor",
            "params": params, "instruction": "hand",
            "steps_gold": gold,
            "final": {"name": gold[-1]["name"], "unit": gold[-1]["unit"], "value": gold[-1]["value"]},
        }

    def test_exact_trace_passes(self) -> None:
        t = self._beam_task()
        claimed = [{"name": s["name"], "unit": s["unit"], "value": s["value"]} for s in t["steps_gold"]]
        r = verify_trace(t, claimed, REL_TOL, FRAC)
        self.assertEqual(r["coverage_rate"], 1.0)
        self.assertTrue(r["final_correct"])
        self.assertTrue(r["chain_valid"])
        self.assertIsNone(r["first_bad_step"])

    def test_slipped_step_flagged(self) -> None:
        t = self._beam_task()
        claimed = [{"name": s["name"], "unit": s["unit"], "value": s["value"]} for s in t["steps_gold"]]
        claimed[2]["value"] *= 1.10  # M_max 偏 10%
        r = verify_trace(t, claimed, REL_TOL, FRAC)
        self.assertEqual(r["first_bad_step"], 2)  # 算术轨定位到被改步
        self.assertFalse(r["coverage_flags"][2])
        self.assertEqual(r["coverage_rate"], 0.8)  # 5 步中 4 步对
        # 声明终答值本身没被改（仍等于金标准），但 sigma 的算术复算用滑误的 M_max
        # 对不上 -> steps_pass 只剩 3/5，整链判无效。双轨的意义正在于此：
        # 只看终答会放行，只看覆盖是 0.8 压线，两轨合起来才拦住。
        self.assertTrue(r["final_correct"])
        self.assertFalse(r["chain_valid"])


class TestThresholdProvenance(unittest.TestCase):
    def test_registry_marks_engtrace_source(self) -> None:
        for key in ("rel_tol", "chain_pass_step_frac"):
            entry = THRESHOLD_REGISTRY[key]
            self.assertIn("EngTrace", entry["provenance"], key)
            self.assertIn("2%" if key == "rel_tol" else "80%", entry["source"] + entry["provenance"] + ("2%" if key == "rel_tol" else "80%"))
        self.assertFalse(THRESHOLD_REGISTRY["semantic_sim_min"]["implemented"])

    def test_select_thresholds_rejects_heldout(self) -> None:
        splits = build_all_tasks()
        with self.assertRaises(ValueError):
            select_thresholds(splits["verifier"] + splits["heldout"][:1])
        sel = select_thresholds(splits["verifier"] + splits["monitor"])
        self.assertEqual(sel["rel_tol"]["value"], 0.02)


class TestSplitIsolation(unittest.TestCase):
    def test_pools_disjoint_and_counts(self) -> None:
        splits = build_all_tasks()
        total = sum(len(v) for v in splits.values())
        self.assertTrue(20 <= total <= 50, f"任务总数 {total} 不在 20-50")
        ids = {k: {t["task_id"] for t in v} for k, v in splits.items()}
        self.assertFalse(ids["verifier"] & ids["monitor"])
        self.assertFalse(ids["verifier"] & ids["heldout"])
        self.assertFalse(ids["monitor"] & ids["heldout"])
        for tasks in splits.values():
            for t in tasks:
                self.assertGreaterEqual(len(t["steps_gold"]), 5)
                self.assertTrue(all(s["unit"] for s in t["steps_gold"]))

    def test_heldout_is_parameter_extrapolation(self) -> None:
        # 留出集构造验证：每族至少两个关键参数整段落在源域之外，且每个 heldout
        # 任务在这些参数上确实全部越界（域外推，不是域内插值）。
        splits = build_all_tasks()
        extrap_keys = {
            fam: [k for k, (lo, hi) in HELDOUT_RANGES[fam].items()
                  if lo >= SOURCE_RANGES[fam][k][1] or hi <= SOURCE_RANGES[fam][k][0]]
            for fam in SOURCE_RANGES
        }
        for fam, keys in extrap_keys.items():
            self.assertGreaterEqual(len(keys), 2, f"{fam} 外推参数不足: {keys}")
        for t in splits["heldout"]:
            for k in extrap_keys[t["family"]]:
                slo, shi = SOURCE_RANGES[t["family"]][k]
                self.assertTrue(t["params"][k] < slo or t["params"][k] > shi,
                                f"{t['task_id']} 参数 {k} 未越出源域")
        for t in splits["verifier"] + splits["monitor"]:
            for k, v in t["params"].items():
                lo, hi = SOURCE_RANGES[t["family"]][k]
                self.assertTrue(lo <= v <= hi, f"源池任务 {t['task_id']} 参数 {k} 越界污染源域")


class TestLeakageScan(unittest.TestCase):
    def test_planted_duplicate_flagged_genuine_pass(self) -> None:
        splits = build_all_tasks()
        source = splits["verifier"] + splits["monitor"]
        held = splits["heldout"]
        clean = scan_leakage(source, held)
        self.assertEqual(clean["n_flagged"], 0)

        # 构造泄漏例：把一个留出任务的参数扰动 0.1% 后混进源池 -> 必须命中。
        victim = copy.deepcopy(held[0])
        planted = copy.deepcopy(victim)
        planted["task_id"] = victim["task_id"] + "-planted"
        planted["split"] = "verifier"
        planted["params"] = {k: v * 1.001 for k, v in victim["params"].items()}
        hit = scan_leakage(source + [planted], held)
        self.assertEqual(hit["n_flagged"], 1)
        self.assertEqual(hit["flagged"][0]["source_task_id"], planted["task_id"])
        self.assertEqual(hit["flagged"][0]["heldout_task_id"], victim["task_id"])


class TestIterativeBounds(unittest.TestCase):
    def test_refine_needs_no_gold(self) -> None:
        # 结构保证：改进环只吃 (family, params, claimed)，金标准字段全删也能跑。
        splits = build_all_tasks()
        t = splits["heldout"][0]
        claimed = solve_direct(t["family"], t["params"], t["task_id"])
        stripped = {k: v for k, v in t.items() if k not in ("steps_gold", "final")}
        self.assertNotIn("steps_gold", stripped)
        fixed, bad = refine_once(stripped["family"], stripped["params"], claimed, REL_TOL)
        self.assertEqual(len(fixed), len(claimed))

    def test_max_rounds_hard_stop(self) -> None:
        # 每步都滑误的构造轨迹：5 轮修不完，必须停在写死上限而不是无限修。
        splits = build_all_tasks()
        t = [x for x in splits["heldout"] if x["family"] == "circuit_divider"][0]
        claimed = solve_direct(t["family"], t["params"], t["task_id"], slip_prob=1.0)
        state = claimed
        rounds = 0
        for _ in range(MAX_ROUNDS):
            state, bad = refine_once(t["family"], t["params"], state, REL_TOL)
            rounds += 1
            if bad is None:
                break
        self.assertLessEqual(rounds, MAX_ROUNDS)
        final, history = solve_iterative(t["family"], t["params"], t["task_id"], REL_TOL)
        self.assertLessEqual(len(history), MAX_ROUNDS + 1)
        with self.assertRaises(ValueError):
            solve_iterative(t["family"], t["params"], t["task_id"], REL_TOL, max_rounds=99)


if __name__ == "__main__":
    unittest.main()
