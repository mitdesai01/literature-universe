# -*- coding: utf-8 -*-
"""name_embed: test an embedding name matcher against the current name check (E1), before deciding to use it.

What it is
  An embedding model turns each company name into a vector; names of the same company end up close together even when
  spelled differently ("Intl Business Machines" / "IBM Corp"). This module runs such a model on every VRscores employer
  name and every Compustat company with a fiscal year in the name-match years (2012-2022, polisy_triangulate's
  name_years), keeps the close pairs, and reports what the model would add to the linkage compared with the name match.
  It changes no link: polisy_triangulate's rule (2 of 3 checks) and its frozen links stay as they are. Use the
  outputs to decide, with a hand check, whether the model is worth adding.

Models (pick with SETTINGS["backend"] or match_names(settings={"backend": ...}))
  "cnm"              easonanalytica/cnm-multilingual-small-v2 through the company_name_matcher package (the model the
                     supervisor suggested; fine-tuned on company names; names are prefixed with "$" as its demo does)
  "cnm_default"      paraphrase-multilingual-MiniLM-L12-v2 through company_name_matcher (the package's untuned default)
  "linktransformer"  dell-research-harvard/lt-wikidata-comp-en, the company-name model of LinkTransformer
                     (Arora and Dell 2023, arXiv 2309.00789), loaded with sentence-transformers
  Install once per Colab session:  !pip install -q company-name-matcher   (it brings sentence-transformers)

The rule for a usable pair ("embed_ok"), mirroring the uniqueness rule of the name check
  1. similarity >= threshold
  2. the Compustat company is the employer's best match, and the next-best company is at least `margin` lower
  3. the employer is the company's best match among VRscores employers (mutual best match)
  threshold and margin are starting values, not established standards: threshold_sweep.csv shows how the counts move
  with the threshold, and the hand check of audit_new_matches.xlsx is what should set them.

How to run (Colab, after the lab notebook's cells 1-3 and tri.build_links())
  import name_embed as ne
  res = ne.match_names()                                   # the supervisor's model
  res = ne.match_names(settings={"backend": "linktransformer"})
  Outputs go to POLISY/linkage/name_embed/<backend>/: candidates.csv, summary.csv, threshold_sweep.csv,
  audit_new_matches.xlsx (fill 'correct' with 1 / 0 / ?), then  ne.audit_result()  gives the share correct.

No political variable is read: VRscores names, years and worker counts come through polisy_triangulate's reader,
which refuses party columns, and the audit workbook shows names and sizes only.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

import polisy_triangulate as tri

__version__ = "0.1 (2026-11-09)"

SETTINGS = {
    "backend": "cnm",          # "cnm", "cnm_default", "linktransformer"
    "model": None,             # a Hugging Face model id to override the backend's default
    "threshold": 0.85,         # starting value; calibrate with threshold_sweep.csv and the hand check
    "margin": 0.03,            # best minus second-best similarity an employer needs for its match to count as unique
    "k": 3,                    # candidates kept per employer (for the review file)
    "min_workers": 25,         # same floor as module 04 and polisy_triangulate
    "batch": 2048,             # employers scored per block (memory: batch x Compustat firms floats)
    "audit_n": 50,             # new matches drawn for the hand check
    "seed": 20261109,          # fixes the audit draw
}
MODELS = {
    "cnm": "easonanalytica/cnm-multilingual-small-v2",
    "cnm_default": "paraphrase-multilingual-MiniLM-L12-v2",
    "linktransformer": "dell-research-harvard/lt-wikidata-comp-en",
}
SWEEP = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


def log(msg):
    tri.log(msg)


# ----------------------------------------------------------------------------------------------- the model
def _normalize(x):
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1.0)


def make_encoder(backend="cnm", model=None):
    """A function: list of names -> unit-length vectors, plus a description of the model for the record."""
    model = model or MODELS.get(backend)
    if backend in ("cnm", "cnm_default"):
        try:
            from company_name_matcher import CompanyNameMatcher
        except ImportError as e:  # pragma: no cover
            raise SystemExit("run  !pip install -q company-name-matcher  first") from e
        if backend == "cnm":
            prep = lambda n: "$" + n.strip()   # noqa: E731  (the fine-tuned model's name token, as in its demo)
        else:
            import re
            prep = lambda n: re.sub(r"[^a-z0-9\s]", "", n.lower()).strip()   # noqa: E731  (as in its demo)
        m = CompanyNameMatcher(model, preprocess_fn=prep, use_cache=False)
        enc = lambda names: _normalize(m.get_embeddings(list(names)))   # noqa: E731
    elif backend == "linktransformer":
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise SystemExit("run  !pip install -q sentence-transformers  first") from e
        st = SentenceTransformer(model)
        enc = lambda names: _normalize(st.encode(list(names), batch_size=256, show_progress_bar=False))   # noqa: E731
    else:
        raise ValueError(f"unknown backend {backend!r}; use one of {list(MODELS)}")
    return enc, {"backend": backend, "model": model, "package_versions": _versions()}


def _versions():
    out = {}
    for pkg in ("company_name_matcher", "sentence_transformers", "torch"):
        try:
            mod = __import__(pkg)
            out[pkg] = getattr(mod, "__version__", "?")
        except ImportError:
            pass
    return out


# ----------------------------------------------------------------------------------------------- scoring
def _score(vr_vec, comp_vec, k, batch):
    """Top-k Compustat firms per employer, the employer's second-best score, and each firm's best employer."""
    n_vr, n_c = len(vr_vec), len(comp_vec)
    k = min(k, n_c)
    top_i = np.zeros((n_vr, k), dtype=np.int64)
    top_s = np.zeros((n_vr, k), dtype=np.float32)
    second = np.zeros(n_vr, dtype=np.float32)
    firm_best = np.full(n_c, -np.inf, dtype=np.float32)
    firm_best_vr = np.full(n_c, -1, dtype=np.int64)
    for a in range(0, n_vr, batch):
        sim = vr_vec[a:a + batch] @ comp_vec.T                          # cosine similarity (vectors are unit length)
        kk = min(max(k, 2), n_c)
        idx = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        part = np.take_along_axis(sim, idx, axis=1)
        order = np.argsort(-part, axis=1)
        idx, part = np.take_along_axis(idx, order, axis=1), np.take_along_axis(part, order, axis=1)
        top_i[a:a + batch], top_s[a:a + batch] = idx[:, :k], part[:, :k]
        second[a:a + batch] = part[:, 1] if part.shape[1] > 1 else -1.0
        col = sim.argmax(axis=0)
        val = sim[col, np.arange(n_c)]
        better = val > firm_best
        firm_best[better], firm_best_vr[better] = val[better], col[better] + a
    return top_i, top_s, second, firm_best, firm_best_vr


# ----------------------------------------------------------------------------------------------- main step
def match_names(base=None, paths=None, settings=None, encoder=None):
    """Run the embedding matcher and compare it with the current links. Returns a dict of DataFrames.

    encoder   optional (function, description) to use instead of downloading a model (the tests use this)."""
    t0 = time.time()
    E = dict(SETTINGS)
    E.update(settings or {})
    TS = tri._settings({"min_workers": E["min_workers"]})
    P = tri._paths(base, paths)
    name = E["backend"] if encoder is None else encoder[1].get("backend", "custom")
    out = P["out"] / "name_embed" / name
    out.mkdir(parents=True, exist_ok=True)
    norm, _ = tri._norm_fn()
    vr_path = tri._resolve(P, "vr_employer", True, "Run the lab notebook's cell 3 first.")
    comp_src = tri._compustat_source(P)
    c = tri._con(P["out"])
    try:
        emp = tri._vr_employers(c, vr_path, TS, norm)                # names, years, worker counts only
        comp = tri._read_compustat(comp_src)
        y0, y1 = TS["name_years"]
        win = comp[(comp.fyear >= y0) & (comp.fyear <= y1)].dropna(subset=["conm"])
        cy = win.sort_values(["gvkey", "fyear"]).drop_duplicates("gvkey", keep="last").reset_index(drop=True)
        emp15 = comp[comp.fyear == TS["match_year"]].drop_duplicates("gvkey").set_index("gvkey").emp
        cy["emp"] = cy.gvkey.map(emp15)                                  # Compustat employees in 2015, for the sheet
        pool = emp[emp.vr_workers_window >= E["min_workers"]].dropna(subset=["vr_name"]).reset_index(drop=True)
        log(f"name_embed {__version__}: {len(pool):,} VRscores employers (>= {E['min_workers']} workers in some year "
            f"{y0}-{y1}) against {len(cy):,} Compustat firms with a fiscal year in {y0}-{y1} (latest name)")

        enc, desc = encoder if encoder is not None else make_encoder(E["backend"], E["model"])
        t1 = time.time()
        vr_vec, comp_vec = _embed_unique(enc, pool.vr_name), _embed_unique(enc, cy.conm)
        log(f"embedded {len(pool) + len(cy):,} names with {desc.get('model', name)} in {time.time() - t1:.0f}s")
        top_i, top_s, second, firm_best, firm_best_vr = _score(vr_vec, comp_vec, E["k"], E["batch"])

        rows = []
        for r in range(top_i.shape[1]):
            rows.append(pd.DataFrame({"vr_i": np.arange(len(pool)), "rank": r + 1,
                                      "comp_i": top_i[:, r], "score": top_s[:, r]}))
        cand = pd.concat(rows, ignore_index=True)
        sweep_base = cand[cand["rank"] == 1].copy()                    # every employer's best firm, for the sweep
        cand = cand[cand.score >= min(SWEEP[0], E["threshold"])]
        cand["second_score"] = second[cand.vr_i]
        cand["margin_ok"] = (cand["rank"] == 1) & ((cand.score - cand.second_score) >= E["margin"])
        cand["mutual_best"] = (cand["rank"] == 1) & (firm_best_vr[cand.comp_i] == cand.vr_i.values)
        cand["embed_ok"] = (cand.score >= E["threshold"]) & cand.margin_ok & cand.mutual_best
        cand = cand.assign(vrid=pool.vrid.values[cand.vr_i], vr_name=pool.vr_name.values[cand.vr_i],
                           vr_workers_max=pool.vr_workers_max.values[cand.vr_i],
                           gvkey=cy.gvkey.values[cand.comp_i], comp_name=cy.conm.values[cand.comp_i],
                           comp_emp_match_year=cy.emp.values[cand.comp_i]).drop(columns=["vr_i", "comp_i"])

        # size check (E4) for every candidate, with polisy_triangulate's own rule
        cand = tri._size_evidence(c, cand, comp, TS)
    finally:
        c.close()

    cand = _compare(cand, P)
    cand["score"], cand["second_score"] = cand.score.round(4), cand.second_score.round(4)
    keep = ["vrid", "vr_name", "vr_workers_max", "gvkey", "comp_name", "comp_emp_match_year", "rank", "score",
            "second_score", "margin_ok", "mutual_best", "embed_ok", "category", "r1_tier", "match_type", "set_main",
            "main_gvkey", "e1", "e2", "e3", "e4", "size_status", "size_ratio_median"]
    cand = cand[keep].sort_values(["vrid", "rank"]).reset_index(drop=True)
    cand.to_csv(out / "candidates.csv", index=False)

    summ = _summary(cand)
    summ.to_csv(out / "summary.csv", index=False)
    sweep = _sweep(sweep_base, second, firm_best_vr, E["margin"])
    sweep.to_csv(out / "threshold_sweep.csv", index=False)
    audit = _audit_sheet(cand, out, E)
    (out / "run.json").write_text(json.dumps({"version": __version__, "settings": E, "model": desc,
                                              "name_years": list(TS["name_years"]), "vr_employers": int(len(pool)),
                                              "compustat_firms": int(len(cy))}, indent=2, default=str))
    with pd.option_context("display.width", 200, "display.max_colwidth", 80):
        print(summ.to_string(index=False))
    log(f"done in {time.time() - t0:.0f}s; outputs in {out}. Next: fill 'correct' in audit_new_matches.xlsx, "
        f"then ne.audit_result(settings={{'backend': '{name}'}})")
    return {"candidates": cand, "summary": summ, "sweep": sweep, "audit": audit}


def _embed_unique(enc, names):
    s = pd.Series(names, dtype="object").fillna("").astype(str)
    uniq = pd.Series(s.unique())
    vec = enc(uniq.tolist())
    pos = pd.Series(np.arange(len(uniq)), index=uniq.values)
    return np.asarray(vec)[pos[s.values].values]


def _compare(cand, P):
    """Join what the current linkage knows about each pair: module 04's tier, match type, evidence, main-set firm."""
    lp = P["out"] / "links_all.csv"
    cols = ["vrid", "gvkey", "r1_tier", "match_type", "set_main", "e1", "e2", "e3"]
    if lp.exists():
        links = pd.read_csv(lp, dtype={"vrid": str, "gvkey": str}, low_memory=False)
        links["gvkey"] = tri._gvkey(links.gvkey)
        cand = cand.merge(links[cols], on=["vrid", "gvkey"], how="left")
        main = links[links.set_main.eq(True)].drop_duplicates("vrid").set_index("vrid").gvkey
        cand["main_gvkey"] = cand.vrid.map(main)
    else:
        log("links_all.csv not found: run tri.build_links() first for the comparison columns")
        for k in cols[2:]:
            cand[k] = np.nan
        cand["main_gvkey"] = np.nan
    for k in ("e1", "e2", "e3", "set_main"):
        cand[k] = cand[k].eq(True)
    in_r1 = cand.r1_tier.notna()
    disc = cand.e2 | cand.e3
    cand["category"] = np.select(
        [~cand.embed_ok,
         cand.main_gvkey.notna() & cand.main_gvkey.ne(cand.gvkey),
         cand.e1,
         in_r1,
         disc | cand.e4],
        ["below the rule",
         "disagrees with the main dataset",
         "same as the name check (E1)",
         "module 04 found it, but it failed the name check",
         "new, and DISCERN or size agrees"],
        "new, no other check agrees")
    return cand


def _summary(cand):
    ok = cand[cand.embed_ok]
    e1_pairs = cand.loc[cand.e1, ["vrid", "gvkey"]].drop_duplicates()
    rows = [("VRscores employers with a candidate at or above the lowest threshold", cand.vrid.nunique(), np.nan),
            ("Pairs passing the rule (embed_ok)", len(ok), ok.vr_workers_max.sum())]
    for cat in ["same as the name check (E1)", "module 04 found it, but it failed the name check",
                "new, and DISCERN or size agrees", "new, no other check agrees", "disagrees with the main dataset"]:
        x = ok[ok.category == cat]
        rows.append(("  " + cat, len(x), x.vr_workers_max.sum()))
    df = pd.DataFrame(rows, columns=["measure", "pairs", "VRscores workers"])
    df["VRscores workers"] = df["VRscores workers"].round(0)
    df["pairs"] = df["pairs"].astype("Int64")
    note = ("Name-check pairs (E1) in the candidates that the model also finds: "
            f"{int(ok.e1.sum()):,} of {len(e1_pairs):,}" if len(e1_pairs) else "no E1 pairs to compare (run build_links)")
    return pd.concat([df, pd.DataFrame([{"measure": note}])], ignore_index=True)


def _sweep(best, second, firm_best_vr, m):
    """How many employers would pass at each threshold (with the margin and mutual-best rules held fixed)."""
    b = best.copy()
    b["mutual"] = firm_best_vr[b.comp_i.values] == b.vr_i.values
    b["gap"] = b.score.values - second[b.vr_i.values]
    return pd.DataFrame([{"threshold": t, "pairs passing": int(((b.score >= t) & b.mutual & (b.gap >= m)).sum()),
                          "employers with a best score at or above it": int((b.score >= t).sum())} for t in SWEEP])


# ----------------------------------------------------------------------------------------------- hand check
AUDIT_COLS = ["audit_id", "VRscores employer", "VRscores workers (largest year)", "Compustat company",
              "Compustat employees 2015 (thousands)", "similarity", "correct", "note"]


def _audit_sheet(cand, out, E):
    """A sample of new matches (not already a name-check pair) for a person to judge: same company or subsidiary?"""
    new = cand[cand.embed_ok & cand.category.str.startswith("new")]
    n = min(E["audit_n"], len(new))
    path = out / "audit_new_matches.xlsx"
    if n == 0:
        log("no new matches to check by hand")
        return pd.DataFrame(columns=AUDIT_COLS)
    smp = new.sample(n=n, random_state=E["seed"]).reset_index(drop=True)
    sheet = pd.DataFrame({"audit_id": [f"N{i + 1:03d}" for i in range(n)], "VRscores employer": smp.vr_name,
                          "VRscores workers (largest year)": smp.vr_workers_max.round(0),
                          "Compustat company": smp.comp_name,
                          "Compustat employees 2015 (thousands)": smp.comp_emp_match_year,
                          "similarity": smp.score, "correct": "", "note": ""})
    key = smp[["vrid", "gvkey", "category"]].assign(audit_id=sheet.audit_id)
    if path.exists():
        log(f"{path.name} exists and is kept (delete it to draw a new sample)")
    else:
        with pd.ExcelWriter(path) as x:
            pd.DataFrame({"How to check": [
                "Prepared for the Research Team",
                "Each row is a VRscores employer and a Compustat company that the name model matched, and the current "
                "name check did not.",
                "correct: 1 if it is the same company or a subsidiary it owned in 2012-2021, 0 if not, ? if unsure.",
                "Check company websites and 10-K subsidiary lists (Exhibit 21). Never use party or donation data."]}
            ).to_excel(x, sheet_name="How to check", index=False)
            sheet.to_excel(x, sheet_name="Check", index=False)
        key.to_csv(out / "audit_new_matches_key.csv", index=False)
    return sheet


def audit_result(base=None, paths=None, settings=None):
    """Share of the hand-checked new matches that are correct, with a 95% interval (Wilson), by category."""
    E = dict(SETTINGS)
    E.update(settings or {})
    out = tri._paths(base, paths)["out"] / "name_embed" / E["backend"]
    sheet = pd.read_excel(out / "audit_new_matches.xlsx", sheet_name="Check", dtype=str)
    key = pd.read_csv(out / "audit_new_matches_key.csv", dtype=str)
    d = key.merge(sheet[["audit_id", "correct"]], on="audit_id")
    d["c"] = d.correct.map(tri._code)
    rows = []
    for cat, x in list(d.groupby("category")) + [("all new matches", d)]:
        coded = x[x.c.isin(["0", "1"])]
        k, n = int((coded.c == "1").sum()), len(coded)
        _, lo, hi = tri._wilson(k, n)
        rows.append({"category": cat, "checked": n, "correct": k, "share correct": round(k / n, 3) if n else np.nan,
                     "95% low": round(lo, 3) if n else np.nan, "95% high": round(hi, 3) if n else np.nan,
                     "unsure or blank": int(len(x) - n)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "audit_result.csv", index=False)
    print(res.to_string(index=False))
    return res
