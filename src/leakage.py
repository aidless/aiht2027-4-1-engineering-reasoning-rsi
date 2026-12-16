"""泄漏扫描（4.1）：源任务 vs 留出任务的文本 n-gram + 参数邻近双查。

判定口径（写死并落盘报告）：一对任务被记为泄漏命中，当且仅当
（a）指令文本 word 3-gram Jaccard ≥ text_thresh（数字归一化后比较），且
（b）同名工况参数的最大相对距离 ≤ param_thresh。
模板族任务的指令骨架天然相同（数字归一化后同族 Jaccard≈1），所以单看文本
必然全命中——真正的泄漏信号是「文本像 + 参数也近乎重复」。两项原始量都报告，
不把模板相同冒充泄漏，也不把该剔的近重复放走。
"""

from __future__ import annotations

import re


def normalize_text(s: str) -> str:
    s = re.sub(r"\d+(?:\.\d+)?(?:e[+-]?\d+)?", "#", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def word_ngrams(s: str, n: int = 3) -> set[str]:
    toks = normalize_text(s).split()
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def param_distance(pa: dict, pb: dict) -> float:
    """同名参数的最大相对距离；无共同参数返回 inf（不可比）。"""
    keys = set(pa) & set(pb)
    if not keys:
        return float("inf")
    return max(abs(pa[k] - pb[k]) / max(abs(pa[k]), abs(pb[k]), 1e-300) for k in keys)


def scan_leakage(source_tasks: list[dict], heldout_tasks: list[dict],
                 text_thresh: float = 0.90, param_thresh: float = 0.02,
                 ngram_n: int = 3) -> dict:
    flagged: list[dict] = []
    max_jaccard = 0.0
    min_param_dist_same_text = float("inf")
    n_checked = 0
    for h in heldout_tasks:
        hg = word_ngrams(h["instruction"], ngram_n)
        for s in source_tasks:
            if s["family"] != h["family"]:
                continue  # 跨族文本不可比，只查同族（模板骨架相同才谈得上近重复）
            n_checked += 1
            jac = jaccard(hg, word_ngrams(s["instruction"], ngram_n))
            max_jaccard = max(max_jaccard, jac)
            dist = param_distance(s["params"], h["params"])
            if jac >= text_thresh:
                min_param_dist_same_text = min(min_param_dist_same_text, dist)
            if jac >= text_thresh and dist <= param_thresh:
                flagged.append({
                    "source_task_id": s["task_id"],
                    "heldout_task_id": h["task_id"],
                    "family": h["family"],
                    "text_jaccard": jac,
                    "param_max_rel_dist": dist,
                })
    return {
        "n_pairs_checked_same_family": n_checked,
        "text_thresh": text_thresh,
        "param_thresh": param_thresh,
        "ngram_n": ngram_n,
        "n_flagged": len(flagged),
        "flagged": flagged,
        "max_text_jaccard_same_family": max_jaccard,
        "min_param_dist_among_text_similar": (
            None if min_param_dist_same_text == float("inf") else min_param_dist_same_text
        ),
        "criterion": "命中 = 数字归一化 word 3-gram Jaccard≥阈值 且 参数最大相对距离≤阈值（同族内比较）",
        "note": "同族模板骨架相同，归一化后文本 Jaccard≈1 属构造预期；泄漏信号看参数邻近，两项原始量已全报。",
    }
