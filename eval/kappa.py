"""RQ1: does the system agree with human judgements?

    uv run python eval/kappa.py --labels eval/out/labels_A.csv eval/out/labels_B.csv --project SLUG
    uv run python eval/kappa.py --labels a.csv b.csv --results data/demo/results.json
    uv run python eval/kappa.py --selftest

1. Labeler A vs labeler B: Cohen's kappa per field (+ quadratic-weighted kappa for the ordinal
   shot size), raw agreement, n.
2. Consensus = per field, the takes where A and B gave the same value (n reported). Written to
   eval/out/consensus.csv (blank where they disagreed) for ablation.py.
3. System vs consensus: kappa and raw accuracy per field. The verdict is reported three ways:
   system 'uncertain' as its own category, uncertain -> fail, and uncertain takes excluded.

Kappa is undefined ("n/a") when chance agreement is already perfect, e.g. every take got the same
value from both sides. 95% CIs are percentile bootstraps over takes (1000 resamples, seed 0).
Outputs: eval/out/kappa.md, eval/out/kappa.json (and consensus.csv).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (FIELDS, NONE, OUT_DIR, SIZES, agreement, cohen_kappa, consensus, fmt, fmt_kappa,  # noqa: E402
                     load_system, md_table, pairs_for, read_labels, system_values, write_labels,
                     write_outputs)

PRELIM = ("> **Preliminary.** Small pilot sample (see n per row); kappa CIs are wide. "
          "Treat as indicative only.\n")


def rater_agreement(A: dict, B: dict) -> dict:
    out = {}
    for f in FIELDS:
        prs = pairs_for(f, A, B)
        out[f] = agreement(prs)
        if f == "shot_size":
            ordinal = pairs_for(f, A, B, drop=[NONE])
            out["shot_size_qw"] = agreement(ordinal, labels=SIZES, weights="quadratic")
    return out


def system_agreement(sysv: dict, cons: dict) -> dict:
    out = {}
    ids = sorted(set(sysv) & set(cons))
    for f in FIELDS:
        if f == "verdict":
            continue
        out[f] = agreement(pairs_for(f, cons, sysv, ids))
        if f == "shot_size":
            out["shot_size_qw"] = agreement(pairs_for(f, cons, sysv, ids, drop=[NONE]),
                                            labels=SIZES, weights="quadratic")
    v = pairs_for("verdict", cons, sysv, ids)
    out["verdict_3way"] = agreement(v, labels=["pass", "fail", "uncertain"])
    out["verdict_unc_as_fail"] = agreement([(h, "fail" if s == "uncertain" else s) for h, s in v])
    out["verdict_unc_excluded"] = agreement([(h, s) for h, s in v if s != "uncertain"])
    out["verdict_n_uncertain"] = sum(1 for _, s in v if s == "uncertain")
    return out


def _rows(res: dict, names: dict[str, str]) -> list[list]:
    return [[names.get(k, k), fmt(a["n"]), fmt(a["acc"]), fmt_kappa(a)]
            for k, a in res.items() if isinstance(a, dict)]


def render(labeler_res: dict | None, cons_n: dict, sys_res: dict | None, info: dict) -> str:
    names = {"shot_size_qw": "shot_size (quadratic-weighted κ)", "verdict_3way": "verdict (uncertain kept as 3rd class)",
             "verdict_unc_as_fail": "verdict (uncertain → fail)", "verdict_unc_excluded": "verdict (uncertain excluded)"}
    md = ["# RQ1: agreement with human judgements", "", PRELIM]
    md.append(f"Labels: {', '.join(info['label_files'])}. System: {info.get('source', 'n/a')}"
              f"{' — ' + info['results'] if info.get('results') else ''}.\n")
    if labeler_res is not None:
        md += ["## Labeler A vs labeler B", "",
               md_table(["field", "n", "raw agreement", "Cohen's κ [95% CI]"], _rows(labeler_res, names)), ""]
    md += ["## Consensus (takes where the labelers agree)", "",
           md_table(["field", "n consensus", "of n labelled by both"],
                    [[f, fmt(cons_n[f][0]), fmt(cons_n[f][1])] for f in FIELDS]), ""]
    if sys_res is not None:
        md += ["## System vs consensus", "",
               md_table(["field", "n", "accuracy", "Cohen's κ [95% CI]"], _rows(sys_res, names)), "",
               f"System said *uncertain* on {sys_res['verdict_n_uncertain']} of "
               f"{sys_res['verdict_3way']['n']} verdict-labelled takes.", ""]
    md.append("κ is n/a when undefined (e.g. both sides used a single category). "
              "System 'none' = no value measured (e.g. no person found); it counts as a disagreement, "
              "and is dropped for the weighted shot-size κ.")
    return "\n".join(md) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", nargs="+", help="label CSVs (labeler A, labeler B)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--project", help="project slug (system output from the project DB)")
    src.add_argument("--results", help="results.json written by `dejaview check --out`")
    ap.add_argument("--root", help="projects root (default data/projects)")
    ap.add_argument("--stored", action="store_true",
                    help="use the project's stored results (with manual overrides / keep-it) instead of a fresh "
                         "automatic re-check")
    ap.add_argument("--out", default="kappa", help="output stem in eval/out/")
    ap.add_argument("--selftest", action="store_true", help="run the hand-computed kappa checks and exit")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.labels:
        ap.error("--labels is required")

    sets = [read_labels(p) for p in a.labels]
    info = {"label_files": a.labels}
    labeler_res = rater_agreement(sets[0], sets[1]) if len(sets) >= 2 else None
    if len(sets) > 2:
        print("note: >2 label files; A-vs-B kappa uses the first two, consensus uses all", file=sys.stderr)
    cons = consensus(sets)
    both = set(sets[0]).intersection(*sets[1:]) if len(sets) > 1 else set(sets[0])
    cons_n = {f: (sum(1 for t in cons if cons[t][f] is not None),
                  sum(1 for t in both if all(s[t].get(f) is not None for s in sets))) for f in FIELDS}
    cpath = write_labels(OUT_DIR / f"{a.out}_consensus.csv" if a.out != "kappa" else OUT_DIR / "consensus.csv",
                         [{"take_id": t, "labeler": "consensus", **v} for t, v in sorted(cons.items())])

    sys_res, sysv = None, {}
    if a.project or a.results:
        specs, ms, rs, sinfo = load_system(a.project, a.results, a.root, fresh=not a.stored)
        info.update(sinfo)
        sysv = {t: system_values(ms.get(t), rs.get(t)) for t in set(ms) | set(rs)}
        missing = sorted(set(cons) - set(sysv))
        if missing:
            print(f"warning: {len(missing)} labelled takes not in system output: {missing[:5]}...", file=sys.stderr)
        sys_res = system_agreement(sysv, cons)

    md = render(labeler_res, cons_n, sys_res, info)
    mp, jp = write_outputs(a.out, md, {"info": info, "labelers": labeler_res, "consensus_n": cons_n,
                                       "system_vs_consensus": sys_res,
                                       "per_take": {t: {"consensus": cons.get(t), "system": sysv.get(t)}
                                                    for t in sorted(set(cons) | set(sysv))}})
    print(md)
    print(f"wrote {mp}, {jp}, {cpath}", file=sys.stderr)


# --------------------------------------------------------------------------- self-test

def selftest() -> None:
    """Hand-computed checks (no project needed)."""
    # 1. Classic 2x2 example: 50 items; both yes 20, A yes/B no 5, A no/B yes 10, both no 15.
    #    p_o = 35/50 = .70; p_e = .5*.6 + .5*.4 = .50; kappa = (.70-.50)/(1-.50) = .40
    a = ["yes"] * 20 + ["yes"] * 5 + ["no"] * 10 + ["no"] * 15
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    k = cohen_kappa(a, b)
    assert abs(k - 0.40) < 1e-9, k

    # 2. Quadratic-weighted, 3 ordinal levels: a=[0,1,2], b=[0,2,2].
    #    W_ij = ((i-j)/2)^2; observed disagreement = W_12 = .25 (per 3 items, scaled out)
    #    marginals a=[1,1,1], b=[1,0,2]; expected sum W*E = (2/3) + (.25/3 + .5/3) + (1/3) = 1.25
    #    kappa_w = 1 - .25/1.25 = 0.80
    kw = cohen_kappa([0, 1, 2], [0, 2, 2], labels=[0, 1, 2], weights="quadratic")
    assert abs(kw - 0.80) < 1e-9, kw
    # unweighted on the same data: p_o = 2/3, p_e = (1*1 + 1*0 + 1*2)/9 = 1/3 -> kappa = .5
    assert abs(cohen_kappa([0, 1, 2], [0, 2, 2]) - 0.5) < 1e-9

    # 3. Degenerate cases -> None (reported n/a)
    assert cohen_kappa(["pass", "pass"], ["pass", "pass"]) is None
    assert cohen_kappa([], []) is None
    # one rater constant, the other not: defined, equals 0
    assert abs(cohen_kappa(["a", "a", "a", "a"], ["a", "b", "a", "b"])) < 1e-9
    # perfect agreement
    assert cohen_kappa(list("abcab"), list("abcab")) == 1.0

    # 4. Cross-check against scikit-learn on random data (seeded)
    try:
        import numpy as np
        from sklearn.metrics import cohen_kappa_score

        rng = np.random.default_rng(0)
        for _ in range(20):
            x = rng.integers(0, 4, 30).tolist()
            y = [v if rng.random() < .6 else int(rng.integers(0, 4)) for v in x]
            for w in (None, "linear", "quadratic"):
                ours = cohen_kappa(x, y, labels=[0, 1, 2, 3], weights=w)
                ref = cohen_kappa_score(x, y, labels=[0, 1, 2, 3], weights=w)
                assert abs(ours - ref) < 1e-9, (w, ours, ref)
        sk = "sklearn cross-check ok"
    except ImportError:
        sk = "sklearn not installed; cross-check skipped"

    # 5. Consensus + verdict mapping
    A = {"t1": {"shot_size": "MS", "verdict": "pass"}, "t2": {"shot_size": "LS", "verdict": "fail"}}
    B = {"t1": {"shot_size": "MS", "verdict": "fail"}, "t2": {"shot_size": "LS", "verdict": "fail"}}
    A = {t: {f: v.get(f) for f in FIELDS} for t, v in A.items()}
    B = {t: {f: v.get(f) for f in FIELDS} for t, v in B.items()}
    c = consensus([A, B])
    assert c["t1"]["shot_size"] == "MS" and c["t1"]["verdict"] is None and c["t2"]["verdict"] == "fail"
    print(f"kappa self-test passed ({sk})")


if __name__ == "__main__":
    main()
