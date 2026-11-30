# -*- coding: utf-8 -*-
"""cnm_match_run: the Paper-1 name match, VRscores employers to Compustat firms, run end to end (steps 0-7 of the
name matching strategy), ending in one report workbook to share.

What it does
  0  records the package, model and input files (manifest)
  1  Paper-1 firms with a fiscal year in 2012-2021, with every name they have (Compustat conm and DIPI companyName)
  2  VRscores employers with any year in 2012-2022
  3  two forms of every name: one for the model, one for exact matching; flags short, generic and cut-off names
  4  exact stage: identical names after cleaning
  5  model stage: every firm name against every employer name; the 10 closest employers per firm
  6  hints for reviewers (size, state, industry, years); size never decides anything
  7  the blind review sample (stratified by score band) and the recall sample (150 random firms)
  report: cnm_run_report_<tag>.xlsx, the file to share. It holds counts, score bands, the top candidate of every firm,
          examples per band and the comparison with module 04. No party, donation or DIPI ideology data are read.

How to run (Colab, GPU runtime: Runtime > Change runtime type > GPU)
  (sentence-transformers is already in Colab; company_name_matcher is needed only for the easonanalytica model)
  import sys; sys.path.insert(0, "/content/drive/MyDrive/POLISY")
  import cnm_match_run as cmr
  cmr.CONFIG.update(COMP=..., DIPI=..., VR=...)      # only if your paths differ from the defaults
  res = cmr.run()

The automatic-accept rule below is the one written in the strategy (0.85, near tie 0.02). Nothing is final until the
hand review: the crosswalk is written later, from the review decisions.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

__version__ = "1.3 (2026-11-30)"

BASE = Path(os.environ.get("POLISY_BASE", "/content/drive/MyDrive/POLISY"))
CONFIG = {
    "COMP": BASE / "polisy_da/data/raw/Compustat_Final.csv",
    "DIPI": BASE / "data/Organizational Leadership File.csv",
    "VR": BASE / "polisy_da/data/canonical/vr_employer.parquet",
    "PANEL": BASE / "data/07_analytical_sample.csv",   # the Paper-1 analytical sample (only gvkey, fyear and
                                                       # name_permno_adj are read from it; never its political columns)
    "M04": BASE / "polisy_da/data/keys/cw_vrid_gvkey.csv",               # optional: module 04's name match
    "OUT": BASE / "polisy_da/data/keys/cnm",
    "TAG": "v4",
    "FIRM_YEARS": (2012, 2021),
    "VR_YEARS": (2012, 2022),
    # The model that scores names. LinkTransformer's company-name model (Arora and Dell 2023) is the default: the
    # suggested easonanalytica/cnm-multilingual-small-v2 gave every name nearly the same embedding in our tests
    # (accuracy 0.52 on its authors' 127 test pairs, against 0.83 for this model). Any sentence-transformers model id
    # works here; the easonanalytica model is run through company_name_matcher with its "$" marker.
    "MODEL": "dell-research-harvard/lt-wikidata-comp-en",
    "MODEL_REVISION": None,  # a Hugging Face commit id to pin the model; None = latest (recorded in the manifest)
    "PACKAGE_COMMIT": "2ec1fdace79e17e4dd1df090d60b394f96588bf2",
    "K": 10,                 # candidates kept per firm
    "CUTOFF": 0.85,          # automatic accept: top candidate at or above this score ...
    "NEAR_TIE": 0.02,        # ... and the second candidate at least this much lower
    "TRUNC_LEN": 28,         # Compustat names this long or longer may be cut off
    "BATCH": 64,             # firm names scored per block
    "SEED": 20261129,
    # review sample: pairs per group (planned maximum; a smaller group is reviewed in full)
    "SAMPLE": {"exact": 50, ">=0.95": 60, "0.90-0.95": 80, "0.85-0.90": 100, "0.80-0.85": 100,
               "0.75-0.80": 60, "<0.75": 60},
    "RECALL_FIRMS": 150,
    # subsidiaries: SEC Exhibit 21 lists from WRDS Company Subsidiary Data (zip or csv files); set to None to skip
    "SUBS": BASE / "data/Subs_*.zip",
    "SUB_FORMS": ("10-K", "10-K/A", "10-K405", "10-KT", "10-KT/A"),   # annual reports only (S-4 etc. describe deals)
    "SUB_YEARS": (2011, 2023),   # fiscal years of the parent's 10-K that are kept (VRscores 2012-2022, one year either side)
    "SUB_COMMON_ZIPF": 3.0,      # a one-word subsidiary name this common in English (wordfreq) goes to review
    "SUB_CHECK_N": 100,          # accepted subsidiary matches drawn for the hand check
}
BANDS = [(0.95, 9, ">=0.95"), (0.90, 0.95, "0.90-0.95"), (0.85, 0.90, "0.85-0.90"), (0.80, 0.85, "0.80-0.85"),
         (0.75, 0.80, "0.75-0.80"), (-9, 0.75, "<0.75")]
GENERIC = {"american", "national", "united", "first", "general", "global", "international", "group", "holdings",
           "bank", "capital", "energy", "systems", "solutions"}
# Compustat labels at the end of a name, with or without a space before the hyphen, or in brackets
TAGS = re.compile(r"\s*(?:-\s*(?:cl\s*[a-z]|class\s*[a-z]|old|redh|adr|spon\s*adr|lp|new|pre\s*amend|pro\s*forma)"
                  r"|\((?:old|new|the)\))\s*$", re.I)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------- names
# A copy of polisy_core.norm_name (module 04's cleaning, as copied in polisy_triangulate), so this script runs alone.
_LEGAL_TAIL = {"inc", "incorporated", "corp", "corporation", "co", "company", "companies", "llc",
               "ltd", "limited", "plc", "lp", "llp", "holdings", "holding", "group", "the", "and"}
_ABBR = {"international": "intl", "technologies": "tech", "technology": "tech", "systems": "sys",
         "services": "svcs", "communications": "comm", "manufacturing": "mfg",
         "pharmaceuticals": "pharma", "laboratories": "labs", "industries": "inds",
         "financial": "finl", "national": "natl", "american": "amer", "america": "amer",
         "corporation": "corp", "company": "co", "incorporated": "inc"}


def _norm_name_copy(s):
    if not isinstance(s, str):
        return ""
    s = re.sub(r"\(.*?\)", " ", s.lower())
    s = re.sub(r"/[a-z]{2,4}/?", " ", s)
    s = re.sub(r"-\s*(cl|class)\s*[a-z]\b", " ", s)
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    toks = [_ABBR.get(t, t) for t in s.split()]
    out, run = [], []
    for t in toks:
        if len(t) == 1 and t.isalpha():
            run.append(t)
            continue
        if run:
            out.append("".join(run))
            run = []
        out.append(t)
    if run:
        out.append("".join(run))
    while out and out[0] == "the":
        out = out[1:]
    while out and out[-1] in _LEGAL_TAIL:
        out.pop()
    return " ".join(out)


def _norm_fn():
    """polisy_core.norm_name (module 04's cleaning) when it can be imported, else this script's own copy of it."""
    try:
        import polisy_core as pc
        return pc.norm_name, "polisy_core.norm_name"
    except Exception:  # noqa: BLE001
        return _norm_name_copy, "copy of polisy_core.norm_name inside cnm_match_run"


def strip_tags(s):
    s = str(s)
    prev = None
    while prev != s:                      # "SMITHFIELD FOODS INC -OLD -CL A" -> both labels go
        prev, s = s, TAGS.sub("", s).strip()
    return s


def embed_form(s):
    """The form the model sees: Unicode-normalized, lowercase, labels and a leading 'the' removed, legal endings kept."""
    s = unicodedata.normalize("NFKC", str(s)).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = strip_tags(s)
    return re.sub(r"^the\s+", "", s).strip()


# Compustat abbreviations, written out before matching (firm names only; VRscores names are written in full)
ABBREV = {"intl": "international", "bldg": "building", "bldgs": "buildings", "hldgs": "holdings", "hldg": "holding",
          "hlds": "holdings", "finl": "financial", "ins": "insurance", "invst": "investment",
          "invt": "investment", "mgmt": "management", "mgt": "management", "pptys": "properties", "ppty": "property",
          "rlty": "realty", "mortg": "mortgage", "mtg": "mortgage", "grp": "group", "svcs": "services", "svc": "service",
          "sys": "systems", "tr": "trust", "natl": "national", "amer": "american", "pharm": "pharmaceuticals",
          "pharma": "pharmaceuticals", "technolog": "technology", "technologi": "technologies",
          "resh": "research", "prtnrs": "partners", "ptnrs": "partners", "cos": "companies", "mfg": "manufacturing",
          "util": "utilities", "elec": "electric", "prods": "products", "prod": "products", "engr": "engineering",
          "entmt": "entertainment", "hlth": "health", "commwlth": "commonwealth", "bancshrs": "bancshares",
          "assn": "association", "assoc": "associates", "devel": "development", "dev": "development",
          "comms": "communications", "communic": "communications", "telecomm": "telecommunications",
          "entrp": "enterprises",
          "ctr": "center", "ctrs": "centers", "sci": "sciences",
          "eqty": "equity", "inds": "industries", "ind": "industries", "cp": "corp"}


def expand_abbrev(name):
    """'INSTALLED BLDG PRODUCTS INC' -> 'INSTALLED building products INC' (whole words only)."""
    return re.sub(r"[A-Za-z]+", lambda m: ABBREV.get(m.group(0).lower(), m.group(0)), str(name))


def split_dba(name):
    """'A d/b/a B' -> ['A', 'B']; other names unchanged."""
    parts = re.split(r"\s+(?:d/b/a|dba|d\.b\.a\.)\s+", str(name), flags=re.I)
    return [p.strip() for p in parts if p.strip()]


def add_forms(df, col, norm):
    df = df.copy()
    df["name_embed"] = df[col].map(embed_form)
    df["name_norm"] = df[col].map(lambda x: norm(strip_tags(x)) if isinstance(x, str) else "")
    df["short_flag"] = df.name_norm.str.len() <= 3
    # the whole name is one common word (checked before norm_name, which abbreviates "american" to "amer")
    legal = {"inc", "corp", "corporation", "co", "company", "llc", "ltd", "limited", "plc", "lp", "the"}
    words = df[col].map(lambda x: [w for w in re.sub(r"[^a-z0-9 ]", " ", strip_tags(str(x)).lower()).split()
                                   if w not in legal])
    df["generic_flag"] = words.map(lambda w: len(w) == 1 and w[0] in GENERIC)
    return df


# ----------------------------------------------------------------------------------------------- steps 0-2
def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _manifest(C, model_info, norm_src, out):
    files = {k: str(C[k]) for k in ("COMP", "DIPI", "VR", "PANEL", "M04")}
    fp = {}
    for k, p in files.items():
        p = Path(p)
        fp[k] = {"path": str(p), "exists": p.exists(),
                 "bytes": p.stat().st_size if p.exists() else None,
                 "sha256": _sha256(p) if p.exists() else None}
    try:
        freeze = subprocess.run(["pip", "freeze"], capture_output=True, text=True, timeout=120).stdout
    except Exception:  # noqa: BLE001
        freeze = ""
    m = {"script": __version__, "tag": C["TAG"], "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
         "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in C.items()
                      if k not in ("COMP", "DIPI", "VR", "PANEL", "M04", "OUT")},
         "model": model_info, "name_cleaning": norm_src, "inputs": fp, "pip_freeze": freeze}
    (out / f"cnm_run_manifest_{C['TAG']}.json").write_text(json.dumps(m, indent=2, default=str))
    return m


def firm_list(C, norm):
    y0, y1 = C["FIRM_YEARS"]
    comp = pd.read_csv(C["COMP"], dtype={"gvkey": str}, low_memory=False)
    comp.columns = [c.lower() for c in comp.columns]
    if "indfmt" in comp.columns:
        comp = comp[comp.indfmt.eq("INDL")]
    comp["gvkey"] = comp.gvkey.str.zfill(6)
    comp["fyear"] = pd.to_numeric(comp.fyear, errors="coerce")
    win = comp[comp.fyear.between(y0, y1)]
    dipi = pd.read_csv(C["DIPI"], usecols=["gvkey", "companyName", "year"], dtype={"gvkey": str})
    dipi["gvkey"] = dipi.gvkey.str.zfill(6)
    panel = Path(C["PANEL"])
    pnames = None
    if panel.exists():
        want = {"gvkey", "fyear", "year", "name_permno_adj"}          # never the political columns
        if panel.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq
            p = pd.read_parquet(panel, columns=[c for c in pq.read_schema(panel).names if c.lower() in want])
        elif panel.suffix.lower() == ".dta":
            with pd.read_stata(panel, iterator=True) as r:
                cols = [c for c in r.varlist if c.lower() in want]
            p = pd.read_stata(panel, columns=cols, convert_categoricals=False)
        else:
            p = pd.read_csv(panel, usecols=lambda c: c.lower() in want, low_memory=False)
        p.columns = [c.lower() for c in p.columns]
        ycol = "fyear" if "fyear" in p.columns else "year"
        p["gvkey"] = p.gvkey.astype(str).str.replace(r"\.0+$", "", regex=True).str.zfill(6)
        p = p[pd.to_numeric(p[ycol], errors="coerce").between(y0, y1)]
        gv = set(p.gvkey)
        if "name_permno_adj" in p.columns:
            pnames = p[["gvkey", "name_permno_adj"]].dropna().drop_duplicates()
        source = f"Paper-1 analytical sample ({panel.name}), firms with a fiscal year in {y0}-{y1}"
    else:
        gv = set(win.gvkey) & set(dipi.loc[dipi.year.between(y0, y1), "gvkey"])
        source = (f"FALLBACK: firms in both DIPI and Compustat in {y0}-{y1} (no Paper-1 panel file found; this is "
                  f"wider than the analytical sample)")
    log(f"step 1 firm list: {len(gv):,} firms; {source}")
    names = [win[win.gvkey.isin(gv)][["gvkey", "conm"]].drop_duplicates()
             .rename(columns={"conm": "name_raw"}).assign(name_source="compustat_conm"),
             dipi[dipi.gvkey.isin(gv)][["gvkey", "companyName"]].drop_duplicates()
             .rename(columns={"companyName": "name_raw"}).assign(name_source="dipi_companyName")]
    if pnames is not None:
        names.append(pnames.rename(columns={"name_permno_adj": "name_raw"}).assign(name_source="discern_name_permno_adj"))
    Q = pd.concat(names).dropna()
    Q = Q.assign(name_raw=Q.name_raw.map(split_dba)).explode("name_raw").drop_duplicates(["gvkey", "name_raw"])
    Q["trunc_flag"] = Q.name_raw.str.len() >= C["TRUNC_LEN"]
    Q["name_expanded"] = Q.name_raw.map(lambda x: expand_abbrev(strip_tags(x)))
    Q = add_forms(Q, "name_expanded", norm)
    Q = Q[Q.name_embed != ""].reset_index(drop=True)
    ctx_cols = [c for c in ("tic", "city", "state", "naics", "weburl") if c in win.columns]
    win = win.assign(emp=pd.to_numeric(win["emp"], errors="coerce") if "emp" in win.columns else np.nan)
    ctx = (win[win.gvkey.isin(gv)].sort_values("fyear").groupby("gvkey")
           .agg(**{c: (c, "last") for c in ctx_cols}, comp_first_fyear=("fyear", "min"),
                comp_last_fyear=("fyear", "max"), comp_emp_median=("emp", "median")))
    gone = comp.groupby("gvkey").fyear.max()
    ctx["comp_last_fyear_any"] = ctx.index.map(gone)
    return Q, ctx, source, len(gv)


def employer_list(C, norm):
    y0, y1 = C["VR_YEARS"]
    v = pd.read_parquet(C["VR"], columns=["vrid", "year", "company_name", "employee_count"])   # no party columns
    v = v[v.year.between(y0, y1)]
    R = (v.groupby(["vrid", "company_name"])
         .agg(vr_year_first=("year", "min"), vr_year_last=("year", "max"), vr_n_years=("year", "nunique"),
              vr_emp_median=("employee_count", "median"), vr_emp_max=("employee_count", "max")).reset_index())
    log(f"step 2 employer list: {R.vrid.nunique():,} VRscores employers with a year in {y0}-{y1}; "
        f"{int(R.vrid.duplicated().sum()):,} employers have more than one name")
    R = add_forms(R, "company_name", norm)
    return R[R.name_embed != ""].reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- step 5
def make_encoder(C):
    info = {"model": C["MODEL"]}
    try:
        from huggingface_hub import HfApi
        info["model_revision"] = HfApi().model_info(C["MODEL"], revision=C.get("MODEL_REVISION")).sha
    except Exception as e:  # noqa: BLE001
        info["model_revision"] = f"not recorded ({type(e).__name__})"
    try:
        import torch
        info["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        info["device"] = "?"
    if C["MODEL"].startswith("easonanalytica/"):
        from company_name_matcher import CompanyNameMatcher
        info["package_commit"] = C["PACKAGE_COMMIT"]
        m = CompanyNameMatcher(C["MODEL"], preprocess_fn=lambda n: "$" + n.strip(), use_cache=False)
        raw = m.get_embeddings
    else:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(C["MODEL"], revision=C.get("MODEL_REVISION"))
        raw = lambda names: st.encode(list(names), batch_size=256, show_progress_bar=False)   # noqa: E731

    def enc(names, bs=4096):
        out = [np.asarray(raw(names[i:i + bs]), dtype=np.float32) for i in range(0, len(names), bs)]
        return np.vstack(out) if out else np.zeros((0, 1), dtype=np.float32)
    return enc, info


def sanity_check(enc):
    """Stop before the long run if the model cannot tell names apart (the failure of the first run)."""
    pairs = [("apple inc", "apple inc.", "high"), ("aar corp", "aar corp.", "high"),
             ("abbott laboratories", "mpg ranch", "low"), ("aetna inc", "officemart inc", "low"),
             ("american airlines group inc", "enforcement technology group inc", "low")]
    E = _unit(enc([x for a, b, _ in pairs for x in (a, b)]))
    rows = [(a, b, want, float(E[2 * i] @ E[2 * i + 1])) for i, (a, b, want) in enumerate(pairs)]
    for a, b, want, sc in rows:
        log(f"  sanity check: {a!r} vs {b!r} = {sc:.3f} (should be {want})")
    hi = min(sc for *_, w, sc in rows if w == "high")
    lo = max(sc for *_, w, sc in rows if w == "low")
    if not hi > lo + 0.10:
        raise RuntimeError("the model scores unrelated names as high as identical ones: stop. Try another MODEL, or "
                           "older library versions, before running the match.")
    return rows


def _unit(x):
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.where(n > 0, n, 1.0)).astype(np.float32)


def _topk(EQ, ER, k, batch):
    """Indices and scores of the k most similar rows of ER for every row of EQ (on the GPU when there is one)."""
    k = min(k, len(ER))
    try:
        import torch
        if not torch.cuda.is_available():
            raise ImportError
        er = torch.from_numpy(ER).cuda()
        I, V = [], []
        for s in range(0, len(EQ), batch * 8):
            v, i = torch.topk(torch.from_numpy(EQ[s:s + batch * 8]).cuda() @ er.T, k, dim=1)
            I.append(i.cpu().numpy()); V.append(v.cpu().numpy())
        del er
        return np.vstack(I), np.vstack(V)
    except ImportError:
        I, V = [], []
        for s in range(0, len(EQ), batch):
            S = EQ[s:s + batch] @ ER.T
            i = np.argpartition(-S, k - 1, axis=1)[:, :k]
            V.append(np.take_along_axis(S, i, axis=1)); I.append(i)
        return (np.vstack(I), np.vstack(V)) if I else (np.zeros((0, k), int), np.zeros((0, k)))


def model_stage(Q, R, enc, C):
    t0 = time.time()
    uq = pd.Series(Q.name_embed.unique())
    ur = pd.Series(R.name_embed.unique())
    log(f"step 5 embedding {len(uq):,} firm names and {len(ur):,} employer names (a GPU makes this minutes)")
    EQ, ER = _unit(enc(uq.tolist())), _unit(enc(ur.tolist()))
    log(f"  embedded in {time.time() - t0:.0f}s")
    qpos = pd.Series(np.arange(len(uq)), index=uq.values)
    I, V = _topk(EQ, ER, 50, C["BATCH"])
    C_ = pd.DataFrame({"qe": np.repeat(np.arange(len(EQ)), I.shape[1]), "re": I.ravel(),
                       "cosine_score": V.ravel().astype(float)})
    C_["name_embed_q"] = uq.values[C_.qe]
    C_["name_embed_r"] = ur.values[C_.re]
    q_rows = Q[["gvkey", "name_raw", "name_source", "name_embed"]].rename(columns={"name_embed": "name_embed_q"})
    C_ = C_.merge(q_rows, on="name_embed_q")
    r_rows = R[["vrid", "company_name", "name_embed"]].rename(columns={"name_embed": "name_embed_r"})
    C_ = C_.merge(r_rows, on="name_embed_r")
    C_ = (C_.sort_values(["gvkey", "vrid", "cosine_score"], ascending=[True, True, False])
          .drop_duplicates(["gvkey", "vrid"])
          .sort_values(["gvkey", "cosine_score", "vrid"], ascending=[True, False, True]))
    C_["rank"] = C_.groupby("gvkey").cumcount() + 1
    C_ = C_[C_["rank"] <= C["K"]].copy()
    C_["gap_to_next"] = C_.cosine_score - C_.groupby("gvkey").cosine_score.shift(-1)
    log(f"  {len(C_):,} candidate pairs for {C_.gvkey.nunique():,} firms in {time.time() - t0:.0f}s")

    def score_pairs(pairs):
        """Scores for given (gvkey, vrid) pairs: best over the firm's names."""
        if pairs.empty:
            return pairs.assign(cosine_score=np.nan)
        x = pairs.merge(q_rows[["gvkey", "name_embed_q"]], on="gvkey").merge(r_rows[["vrid", "name_embed_r"]], on="vrid")
        rp = pd.Series(np.arange(len(ur)), index=ur.values)
        x["cosine_score"] = np.einsum("ij,ij->i", EQ[qpos[x.name_embed_q].values], ER[rp[x.name_embed_r].values])
        return x.groupby(["gvkey", "vrid"], as_index=False).cosine_score.max()

    # self-check against the library's own function
    if hasattr(enc, "self_check") and len(C_):
        chk = C_[C_["rank"] == 1].sample(min(50, C_.gvkey.nunique()), random_state=1)
        diff = max(abs(enc.self_check(r.name_embed_q, r.name_embed_r) - r.cosine_score) for r in chk.itertuples())
        log(f"  self-check on {len(chk)} pairs: largest difference from compare_companies {diff:.2e}")
        if diff > 1e-3:
            raise RuntimeError("scores differ from the library's compare_companies: stop and check the model version")
    return C_, score_pairs, (ur, ER)


# ----------------------------------------------------------------------------------------------- subsidiaries
_PLACES = {"united states", "usa", "us", "canada", "china", "mexico", "germany", "united kingdom", "uk", "japan",
           "france", "india", "brazil", "netherlands", "ireland", "delaware", "nevada", "texas", "california",
           "new york", "florida", "illinois", "ohio", "georgia", "virginia", "washington", "none", "nan", "n a", "na"}


_LEGAL = {"inc", "incorporated", "corp", "corporation", "co", "company", "llc", "l", "c", "ltd", "limited", "lp",
          "llp", "plc", "pllc", "pc", "the", "na", "sa"}


def strict_key(s):
    """A stricter key than norm_name for subsidiary names: only legal endings go, words like 'holdings' or 'group'
    stay, so 'Logistics Holdings Inc' no longer equals 'Logistics'."""
    s = re.sub(r"\(.*?\)", " ", strip_tags(str(s)).lower()).replace("&", " and ")
    words = [w for w in re.sub(r"[^a-z0-9 ]", " ", s).split() if w not in _LEGAL]
    return " ".join(words)


def _common(word, zipf):
    try:
        from wordfreq import zipf_frequency
        return zipf_frequency(word, "en") >= zipf
    except ImportError:          # without wordfreq every one-word name goes to review
        return True


def exhibit21_names(C, gvkeys, norm):
    """US subsidiary names from the parents' 10-K Exhibit 21, by gvkey, with the fiscal years they were listed."""
    import glob
    import tempfile
    import zipfile
    try:
        import duckdb
    except ImportError as e:  # pragma: no cover
        raise SystemExit("subsidiary files need duckdb: run  %pip install -q duckdb  first") from e
    files = sorted(glob.glob(str(C["SUBS"])))
    if not files:
        log(f"subsidiaries: no files match {C['SUBS']}; the subsidiary pass is skipped")
        return None
    tmp = Path(tempfile.mkdtemp(prefix="exhibit21_"))
    csvs = []
    for f in files:
        if f.lower().endswith(".zip"):
            with zipfile.ZipFile(f) as z:
                for m in z.namelist():
                    if m.lower().endswith(".csv"):
                        z.extract(m, tmp / Path(f).stem)
                        csvs.append(str(tmp / Path(f).stem / m))
        else:
            csvs.append(f)
    log(f"subsidiaries: reading {len(csvs)} file(s) from {len(files)} download(s)")
    c = duckdb.connect()
    forms = ", ".join("'" + x + "'" for x in C["SUB_FORMS"])
    src = "[" + ", ".join("'" + p.replace("'", "''") + "'" for p in csvs) + "]"
    s = c.execute(f"""
        SELECT lpad(gvkey, 6, '0') AS gvkey, cik, coalesce(nullif(clean_company, ''), subsidiary_name) AS sub_name,
               subdiv_code AS sub_state, TRY_CAST(rdate AS DATE) AS rdate, TRY_CAST(fdate AS DATE) AS fdate
        FROM read_csv({src}, header=true, all_varchar=true, union_by_name=true)
        WHERE form IN ({forms}) AND country_code = 'US'""").df()
    c.close()
    # filers without a gvkey in the file: link through the CIK in Compustat when it has one
    comp = pd.read_csv(C["COMP"], dtype=str, usecols=lambda x: x.lower() in ("gvkey", "cik"), low_memory=False)
    comp.columns = [x.lower() for x in comp.columns]
    if "cik" in comp.columns:
        ckey = (comp.dropna(subset=["cik"]).assign(cik=lambda d: d.cik.str.zfill(10), gvkey=lambda d: d.gvkey.str.zfill(6))
                .drop_duplicates("cik").set_index("cik").gvkey)
        miss = s.gvkey.isna() | s.gvkey.eq("000000")
        s.loc[miss, "gvkey"] = s.loc[miss, "cik"].astype(str).str.zfill(10).map(ckey)
    s = s[s.gvkey.isin(gvkeys)].dropna(subset=["sub_name"])
    d = s.rdate.fillna(s.fdate)
    s["fyear"] = d.dt.year - (d.dt.month <= 5).astype(int)          # Compustat's fiscal-year rule
    s = s[s.fyear.between(*C["SUB_YEARS"])]
    g = (s.groupby(["gvkey", "sub_name"])
         .agg(sub_first_year=("fyear", "min"), sub_last_year=("fyear", "max"), sub_n_years=("fyear", "nunique"),
              sub_state=("sub_state", "first")).reset_index())
    g = add_forms(g.rename(columns={"sub_name": "name_raw"}), "name_raw", norm)
    g["sub_key"] = g.name_raw.map(strict_key)
    junk = ((g.sub_key.str.len() <= 3) | g.sub_key.isin(_PLACES) | g.sub_key.str.fullmatch(r"[ivx]+")
            | g.name_norm.isin(_PLACES))
    one = g.sub_key.str.split().str.len().eq(1)
    common = pd.Series(False, index=g.index)
    common[one] = g.loc[one, "sub_key"].map(lambda w: _common(w, C.get("SUB_COMMON_ZIPF", 3.0)))
    g["common_word_flag"] = common
    g["generic_flag"] = g.generic_flag | junk
    log(f"subsidiaries: {len(g):,} US subsidiary names for {g.gvkey.nunique():,} of your firms "
        f"({int(junk.sum()):,} too short or place names, kept out of automatic accepts)")
    return g[g.name_embed != ""].reset_index(drop=True)


def subsidiary_stage(SN, R, enc, ref_emb, accepted_firm_pairs, C, firm_names=None):
    """Each subsidiary name against every employer name: the exact match and the model's best employer."""
    ur, ER = ref_emb
    if "sub_key" not in R.columns:
        R = R.assign(sub_key=R.company_name.map(strict_key))
    ex = SN[SN.sub_key != ""].merge(R[["vrid", "sub_key"]], on="sub_key")
    ex = ex[["gvkey", "name_raw", "vrid"]].assign(exact_flag=True)
    us = pd.Series(SN.name_embed.unique())
    log(f"subsidiaries: embedding {len(us):,} subsidiary names")
    I, V = _topk(_unit(enc(us.tolist())), ER, 2, C["BATCH"])
    best = pd.DataFrame({"name_embed": us.values, "name_embed_r": ur.values[I[:, 0]],
                         "sub_score": V[:, 0].astype(float), "sub_gap": (V[:, 0] - V[:, 1]).astype(float)})
    m = SN.merge(best, on="name_embed").merge(
        R[["vrid", "company_name", "name_embed"]].rename(columns={"name_embed": "name_embed_r"}), on="name_embed_r")
    m = pd.concat([m, SN.merge(ex, on=["gvkey", "name_raw"])], ignore_index=True)
    m["exact_flag"] = m.exact_flag.eq(True)
    m = (m.sort_values(["gvkey", "vrid", "exact_flag", "sub_score"], ascending=[True, True, False, False])
         .drop_duplicates(["gvkey", "vrid"]))
    m = m.merge(R.drop_duplicates("vrid")[["vrid", "company_name", "vr_year_first", "vr_year_last", "vr_emp_median",
                                            "vr_emp_max"]].rename(columns={"company_name": "vr_name"}), on="vrid")
    acc = accepted_firm_pairs
    other = acc.groupby("vrid").gvkey.agg(set)
    m["already_firm_match"] = pd.MultiIndex.from_frame(m[["gvkey", "vrid"]]).isin(pd.MultiIndex.from_frame(acc))
    m["other_firm_conflict"] = [bool(other.get(v, set()) - {g}) for g, v in zip(m.gvkey, m.vrid)]
    if firm_names is not None:            # the subsidiary name is another firm's own name (e.g. 'Apple Inc')
        owners = firm_names[firm_names.name_norm != ""].groupby("name_norm").gvkey.agg(set)
        own = [bool(owners.get(n, set()) - {g}) for g, n in zip(m.gvkey, m.name_norm)]
        m["other_firm_conflict"] = m.other_firm_conflict | pd.Series(own, index=m.index)
    m["sub_conflict"] = m.vrid.map(m[m.exact_flag].groupby("vrid").gvkey.nunique()).fillna(0) > 1
    m["common_word_flag"] = m.common_word_flag.eq(True)
    bad = m.short_flag | m.generic_flag | m.other_firm_conflict | m.sub_conflict | m.already_firm_match
    m["auto_accept_sub"] = m.exact_flag & ~bad & ~m.common_word_flag
    m["review_sub"] = m.exact_flag & ~bad & m.common_word_flag          # common one-word names: a person decides
    # the model's best employer for a subsidiary name is kept for reference only: it is never accepted or reviewed
    m["model_only"] = ~m.exact_flag
    m["relation"] = "subsidiary"
    keep = ["gvkey", "name_raw", "vrid", "vr_name", "exact_flag", "sub_score", "sub_gap", "auto_accept_sub",
            "review_sub", "model_only", "already_firm_match", "other_firm_conflict", "sub_conflict", "short_flag",
            "generic_flag", "common_word_flag",
            "sub_first_year", "sub_last_year", "sub_n_years", "sub_state", "vr_year_first", "vr_year_last",
            "vr_emp_median", "vr_emp_max", "relation"]
    m = m[keep].rename(columns={"name_raw": "subsidiary_name"})
    m["sub_score"], m["sub_gap"] = m.sub_score.round(4), m.sub_gap.round(4)
    log(f"subsidiaries: {int(m.auto_accept_sub.sum()):,} employers accepted (exact subsidiary name), "
        f"{int(m.review_sub.sum()):,} common one-word names for review, for "
        f"{m[m.auto_accept_sub | m.review_sub].gvkey.nunique():,} firms")
    return m[m.exact_flag | (m.sub_score >= C["CUTOFF"] - 0.05)].reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- the run
def run(config=None, encoder=None):
    C = dict(CONFIG)
    C.update(config or {})
    out = Path(C["OUT"])
    out.mkdir(parents=True, exist_ok=True)
    tag = C["TAG"]
    norm, norm_src = _norm_fn()
    t0 = time.time()

    Q, ctx, firm_source, n_firms = firm_list(C, norm)
    R = employer_list(C, norm)
    Q.to_parquet(out / f"cnm_query_names_{tag}.parquet", index=False)
    R.to_parquet(out / f"cnm_ref_names_{tag}.parquet", index=False)

    # step 4: exact stage
    ex = Q[Q.name_norm != ""].merge(R[["vrid", "name_norm"]], on="name_norm")[["gvkey", "vrid"]].drop_duplicates()
    ex_firms_per_vrid = ex.groupby("vrid").gvkey.nunique()
    ex_vrids_per_firm = ex.groupby("gvkey").vrid.nunique()
    log(f"step 4 exact stage: {len(ex):,} pairs, {ex.gvkey.nunique():,} firms, {ex.vrid.nunique():,} employers")

    # step 5: model stage
    enc, model_info = encoder if encoder is not None else make_encoder(C)
    model_info["sanity_check"] = sanity_check(enc)
    man = _manifest(C, model_info, norm_src, out)
    cand, score_pairs, ref_emb = model_stage(Q, R, enc, C)

    m04 = None
    if Path(C["M04"]).exists():
        m04 = pd.read_csv(C["M04"], dtype={"gvkey": str, "vrid": str}, low_memory=False)
        m04["gvkey"] = m04.gvkey.str.replace(r"\.0+$", "", regex=True).str.zfill(6)
        m04 = m04[m04.gvkey.isin(set(Q.gvkey))][["gvkey", "vrid", "tier"]].drop_duplicates(["gvkey", "vrid"])
    extra = pd.concat([ex] + ([m04[["gvkey", "vrid"]]] if m04 is not None else [])).drop_duplicates()
    extra = extra.merge(cand[["gvkey", "vrid"]], how="left", indicator=True)
    extra = extra[extra["_merge"] == "left_only"][["gvkey", "vrid"]]
    if len(extra):
        add = score_pairs(extra).assign(rank=np.nan, gap_to_next=np.nan)
        add = add.merge(Q.drop_duplicates("gvkey")[["gvkey", "name_raw", "name_source"]], on="gvkey") \
                 .merge(R.drop_duplicates("vrid")[["vrid", "company_name"]], on="vrid")
        cand = pd.concat([cand, add], ignore_index=True)
    cand["in_top_k"] = cand["rank"].notna()

    # step 6: flags and hints
    cand = cand.merge(ex.assign(exact_flag=True), on=["gvkey", "vrid"], how="left")
    cand["exact_flag"] = cand.exact_flag.eq(True)
    if m04 is not None:
        cand = cand.merge(m04.rename(columns={"tier": "m04_tier"}), on=["gvkey", "vrid"], how="left")
    else:
        cand["m04_tier"] = np.nan
    cand["m04_flag"] = cand.m04_tier.notna()
    qf = Q.groupby("gvkey").agg(gvkey_name=("name_raw", "first"), short_flag=("short_flag", "all"),
                                generic_flag=("generic_flag", "all"), trunc_flag=("trunc_flag", "any"),
                                n_names=("name_raw", "nunique"))
    cand = cand.merge(qf, on="gvkey", how="left").merge(ctx, left_on="gvkey", right_index=True, how="left")
    rf = R.drop_duplicates("vrid").set_index("vrid")[["vr_year_first", "vr_year_last", "vr_n_years",
                                                      "vr_emp_median", "vr_emp_max"]]
    cand = cand.merge(rf, left_on="vrid", right_index=True, how="left")
    cand["size_ratio"] = cand.vr_emp_median / (cand.comp_emp_median * 1000)
    cand["size_flag"] = ~cand.size_ratio.between(0.002, 1.5)
    cand["near_tie_flag"] = cand["rank"].eq(1) & (cand.gap_to_next < C["NEAR_TIE"])
    cand["exact_conflict"] = cand.exact_flag & (cand.vrid.map(ex_firms_per_vrid).fillna(0) > 1)
    cand["exact_multi_vrid"] = cand.exact_flag & (cand.gvkey.map(ex_vrids_per_firm).fillna(0) > 1)
    cand["years_gap_flag"] = cand.comp_last_fyear_any.lt(cand.vr_year_last - 1)   # firm left Compustat earlier
    flagged = cand.short_flag | cand.generic_flag
    # several employers with the firm's exact name: accept only one holding 90% or more of their workers
    exw = cand[cand.exact_flag].drop_duplicates(["gvkey", "vrid"])
    share = exw.vr_emp_max / exw.groupby("gvkey").vr_emp_max.transform("sum")
    cand["exact_share"] = cand.set_index(["gvkey", "vrid"]).index.map(
        dict(zip(zip(exw.gvkey, exw.vrid), share))).astype(float)
    cand["auto_accept_exact"] = (cand.exact_flag & ~flagged & ~cand.exact_conflict
                                 & (~cand.exact_multi_vrid | (cand.exact_share >= 0.90)))
    cand["auto_accept_model"] = (cand["rank"].eq(1) & (cand.cosine_score >= C["CUTOFF"]) & ~cand.near_tie_flag
                                 & ~flagged & ~cand.exact_flag)
    cand["auto_accept"] = cand.auto_accept_exact | cand.auto_accept_model
    cand["cosine_score"] = cand.cosine_score.round(4)
    cand["gap_to_next"] = cand.gap_to_next.round(4)
    cand = cand.drop(columns=[c for c in ("qe", "re", "name_embed_q", "name_embed_r") if c in cand.columns])
    cand.to_parquet(out / f"cnm_candidates_{tag}.parquet", index=False)

    # firm-level view: each firm in one group (exact first, else the band of its top candidate)
    top1 = cand[cand["rank"].eq(1)].set_index("gvkey")
    firms = pd.DataFrame(index=sorted(set(Q.gvkey)))
    firms["has_exact"] = firms.index.isin(set(ex.gvkey))
    firms["top_score"] = top1.cosine_score.reindex(firms.index)
    firms["group"] = np.where(firms.has_exact, "exact", pd.cut(firms.top_score, [b[0] for b in BANDS[::-1]] + [9],
                                                                right=False, labels=[b[2] for b in BANDS[::-1]])
                              .astype(str))

    # subsidiaries (Exhibit 21): a second pass with subsidiary names, accepted employers enter as subsidiaries
    subs = None
    if C.get("SUBS"):
        SN = exhibit21_names(C, set(Q.gvkey), norm)
        if SN is not None and len(SN):
            SN.to_parquet(out / f"cnm_subsidiary_names_{tag}.parquet", index=False)
            subs = subsidiary_stage(SN, R, enc, ref_emb, cand.loc[cand.auto_accept, ["gvkey", "vrid"]].drop_duplicates(),
                                    C, firm_names=Q[["gvkey", "name_norm"]])
            subs = subs.merge(cand.drop_duplicates("gvkey")[["gvkey", "gvkey_name"]], on="gvkey", how="left")
            subs.to_parquet(out / f"cnm_sub_candidates_{tag}.parquet", index=False)
            _sub_check_sheet(subs, C, out)

    review, recall = _review_samples(cand, firms, C, out)
    report = _report(C, man, firm_source, n_firms, Q, R, ex, cand, firms, m04, review, recall, out, subs)
    log(f"done in {time.time() - t0:.0f}s. Send this file: {report}")
    return {"candidates": cand, "firms": firms, "subsidiaries": subs, "report": report}


# ----------------------------------------------------------------------------------------------- step 7
HINTS = ["gvkey_name", "company_name", "state", "city", "naics", "weburl", "comp_first_fyear", "comp_last_fyear_any",
         "comp_emp_median", "vr_year_first", "vr_year_last", "vr_emp_median"]


def _review_samples(cand, firms, C, out):
    rng = np.random.default_rng(C["SEED"])
    picks = []
    for grp, n in C["SAMPLE"].items():
        g = firms.index[firms.group == grp]
        take = g if len(g) <= n else rng.choice(g, n, replace=False)
        sub = cand[cand.gvkey.isin(take)]
        sub = sub[sub.exact_flag] if grp == "exact" else sub[sub["rank"].eq(1)]
        sub = sub.drop_duplicates("gvkey")
        picks.append(sub.assign(stratum=grp, stratum_firms=len(g)))
    rev = pd.concat(picks, ignore_index=True)
    rev = rev.sample(frac=1, random_state=C["SEED"]).reset_index(drop=True)
    rev["review_id"] = [f"R{i + 1:04d}" for i in range(len(rev))]
    cols = ["review_id"] + [h for h in HINTS if h in rev.columns]
    sheet = rev[cols].assign(code="", note="")                     # blind: no score, rank or stratum
    key = rev[["review_id", "gvkey", "vrid", "stratum", "stratum_firms", "cosine_score", "rank", "exact_flag"]]
    # recall: random firms, all candidates in random order
    n = min(C["RECALL_FIRMS"], len(firms))
    rf = rng.choice(firms.index, n, replace=False)
    rc = cand[cand.gvkey.isin(rf) & cand.in_top_k].sample(frac=1, random_state=C["SEED"])
    rc = rc.sort_values("gvkey", kind="stable")
    rsheet = rc[[h for h in HINTS if h in rc.columns] + ["gvkey", "vrid"]].assign(correct_vrid_for_this_firm="")
    tag = C["TAG"]
    path = out / f"cnm_review_sample_{tag}.xlsx"
    if path.exists():
        log(f"{path.name} exists and is kept (delete it to draw a new sample)")
    else:
        with pd.ExcelWriter(path) as x:
            pd.DataFrame({"How to code": [
                "Prepared for the Research Team", "",
                "Sheet 'Pairs': is the VRscores employer the same firm as the Compustat company? code: 1 SAME, "
                "2 VARIANT (older or newer name of the same firm), 3 PARENT_SUB, 4 UNRELATED, 5 CANNOT_TELL.",
                "Sheet 'Recall': for each firm, mark the correct employer (1) among its candidates, or write "
                "'no counterpart' after a keyword search of cnm_ref_names.",
                "Decide from names and the hint columns only. Never use party, donation or DIPI ideology data."]}
            ).to_excel(x, sheet_name="How to code", index=False)
            sheet.to_excel(x, sheet_name="Pairs", index=False)
            rsheet.to_excel(x, sheet_name="Recall", index=False)
        key.to_csv(out / f"cnm_review_key_{tag}.csv", index=False)
        log(f"step 7 review sample: {len(sheet):,} pairs and {n} recall firms in {path.name} (key kept separately)")
    return key, rsheet


def _sub_check_sheet(subs, C, out):
    """Two sheets for people: a blind random sample of accepted subsidiary matches (to measure their precision), and
    every exact match on a common one-word name (e.g. 'Google', 'Henry'), largest employer first, to decide."""
    tag = C["TAG"]
    path = out / f"cnm_review_subsidiaries_{tag}.xlsx"
    if path.exists():
        log(f"{path.name} exists and is kept (delete it to draw a new sample)")
        return
    cols = ["gvkey_name", "subsidiary_name", "vr_name", "sub_first_year", "sub_last_year", "sub_state",
            "vr_year_first", "vr_year_last", "vr_emp_max"]
    acc = subs[subs.auto_accept_sub]
    smp = acc.sample(min(C["SUB_CHECK_N"], len(acc)), random_state=C["SEED"]).reset_index(drop=True)
    smp["check_id"] = [f"S{i + 1:04d}" for i in range(len(smp))]
    com = subs[subs.review_sub].sort_values("vr_emp_max", ascending=False).reset_index(drop=True)
    com["check_id"] = [f"W{i + 1:05d}" for i in range(len(com))]
    with pd.ExcelWriter(path) as x:
        pd.DataFrame({"How to code": [
            "Prepared for the Research Team", "",
            "Each row: a firm, a subsidiary it listed in its 10-K (Exhibit 21), and the VRscores employer with that name.",
            "code: 1 = the VRscores employer is this subsidiary (part of the firm); 0 = a different organization; "
            "? = cannot tell. Use websites and the 10-K. Never use party or donation data.",
            "Sheet 'Accepted sample': a random sample of automatic accepts, to measure how often they are right.",
            "Sheet 'Common one-word names': not accepted until coded. Largest employers first: they carry most of the "
            "weight, so code from the top and stop where the employers become very small."]}
        ).to_excel(x, sheet_name="How to code", index=False)
        smp[["check_id"] + [c for c in cols if c in smp.columns]].assign(code="", note="").to_excel(
            x, sheet_name="Accepted sample", index=False)
        com[["check_id"] + [c for c in cols if c in com.columns]].assign(code="", note="").to_excel(
            x, sheet_name="Common one-word names", index=False)
    pd.concat([smp[["check_id", "gvkey", "vrid"]].assign(sheet="accepted sample"),
               com[["check_id", "gvkey", "vrid"]].assign(sheet="common one-word names")]).to_csv(
        out / f"cnm_review_subsidiaries_key_{tag}.csv", index=False)
    log(f"subsidiary check: {len(smp):,} accepted matches sampled, {len(com):,} common one-word names to decide "
        f"(in {path.name})")


# ----------------------------------------------------------------------------------------------- report
def _report(C, man, firm_source, n_firms, Q, R, ex, cand, firms, m04, review, recall, out, subs=None):
    tag = C["TAG"]
    acc = cand[cand.auto_accept]
    funnel = pd.DataFrame([
        ("Paper-1 firms (step 1)", n_firms, firm_source),
        ("  firm names (Compustat + DIPI, after d/b/a split)", len(Q), ""),
        ("  firms with more than one name", int((Q.groupby("gvkey").name_raw.nunique() > 1).sum()), ""),
        ("  firms flagged short / generic / possibly cut off", f"{int(Q.groupby('gvkey').short_flag.all().sum())} / "
         f"{int(Q.groupby('gvkey').generic_flag.all().sum())} / {int(Q.groupby('gvkey').trunc_flag.any().sum())}", ""),
        ("VRscores employers (step 2)", R.vrid.nunique(), f"any year {C['VR_YEARS'][0]}-{C['VR_YEARS'][1]}"),
        ("Exact stage: firms with an identical cleaned name", ex.gvkey.nunique(), ""),
        ("  exact pairs", len(ex), ""),
        ("  firms whose exact name fits several employers", int((ex.groupby("gvkey").vrid.nunique() > 1).sum()),
         "accepted only when one employer holds 90%+ of their workers; else review"),
        ("  employers whose exact name fits several firms", int((ex.groupby("vrid").gvkey.nunique() > 1).sum()), ""),
        ("Model stage: candidate pairs (top %d per firm)" % C["K"], int(cand.in_top_k.sum()), ""),
        ("Automatic accept (provisional, before review): firms", acc.gvkey.nunique(), ""),
        ("  through the exact stage", acc[acc.auto_accept_exact].gvkey.nunique(), ""),
        ("  through the model (rank 1, score >= %.2f, no near tie)" % C["CUTOFF"],
         acc[acc.auto_accept_model].gvkey.nunique(), ""),
        ("Firms without any automatic accept", n_firms - acc.gvkey.nunique(), "go to review or stay unmatched"),
        ("Automatic accepts with a size ratio outside 0.002-1.5", int(acc.size_flag.sum()), "information only"),
        ("Automatic accepts where the firm left Compustat before the employer's last year",
         int(acc.years_gap_flag.sum()), "acquired or delisted firms: check"),
    ], columns=["measure", "value", "note"])
    if subs is not None:
        firms_acc = set(acc.gvkey)
        sub_firms = set(subs.loc[subs.auto_accept_sub, "gvkey"])
        funnel = pd.concat([funnel, pd.DataFrame([
            ("Subsidiary pass (Exhibit 21, US subsidiaries, parents' 10-Ks)", "", ""),
            ("  employers accepted through an exact subsidiary name", int(subs.auto_accept_sub.sum()),
             "enter the firm as subsidiaries"),
            ("  firms that gain at least one subsidiary employer", len(sub_firms), ""),
            ("  of which firms with no match by their own name", len(sub_firms - firms_acc), "new firms covered"),
            ("  exact matches on a common one-word name (e.g. 'Henry', 'Gateway')", int(subs.review_sub.sum()),
             "not accepted until reviewed"),
            ("  model-only matches of subsidiary names", int(subs.model_only.sum()), "kept for reference, never used"),
            ("  subsidiary matches blocked: employer belongs to another firm", int(subs.other_firm_conflict.sum()),
             "check by hand"),
        ], columns=["measure", "value", "note"])], ignore_index=True)
    bands = (firms.groupby("group").agg(firms=("top_score", "size"), median_top_score=("top_score", "median"))
             .reindex(["exact"] + [b[2] for b in BANDS]))
    edges = [-1.0] + [round(x, 2) for x in np.arange(0.30, 1.0, 0.05)] + [1.0001]   # top bin includes 1.0
    hist = pd.cut(firms.top_score, edges).value_counts().sort_index()
    hist = hist.rename_axis("top score of the firm").reset_index(name="firms")
    hist["top score of the firm"] = hist["top score of the firm"].astype(str)
    show = ["gvkey", "gvkey_name", "n_names", "vrid", "company_name", "cosine_score", "gap_to_next", "exact_flag",
            "m04_flag", "m04_tier", "auto_accept", "near_tie_flag", "short_flag", "generic_flag", "trunc_flag",
            "size_ratio", "size_flag", "years_gap_flag", "state", "naics", "comp_emp_median", "vr_emp_median"]
    show = [c for c in show if c in cand.columns]
    top1 = cand[cand["rank"].eq(1)][show].merge(firms[["group"]], left_on="gvkey", right_index=True)
    ex_rows = []
    rng = np.random.default_rng(C["SEED"] + 1)
    for grp in ["exact"] + [b[2] for b in BANDS]:
        g = firms.index[firms.group == grp]
        for gv in (g if len(g) <= 15 else rng.choice(g, 15, replace=False)):
            x = cand[(cand.gvkey == gv) & cand["rank"].le(3)].sort_values("rank")
            ex_rows.append(x[[c for c in ("gvkey", "gvkey_name", "rank", "company_name", "cosine_score", "exact_flag",
                                          "size_ratio", "state") if c in x.columns]].assign(group=grp))
    examples = pd.concat(ex_rows, ignore_index=True) if ex_rows else pd.DataFrame()
    shared = (cand[cand["rank"].eq(1)].groupby("vrid").agg(firms=("gvkey", "nunique"),
                                                           employer=("company_name", "first"),
                                                           firm_names=("gvkey_name", lambda s: "; ".join(s.astype(str)[:6])))
              .query("firms > 1").sort_values("firms", ascending=False).reset_index())
    if m04 is not None and len(m04):
        hi = m04[m04.tier.isin(["high", "medium"])]
        mm = hi.merge(cand[["gvkey", "vrid", "rank", "cosine_score", "auto_accept"]], on=["gvkey", "vrid"], how="left")
        comp04 = pd.DataFrame([
            ("Module 04 high/medium pairs for Paper-1 firms", len(mm)),
            ("  same employer is the model's top candidate", int(mm["rank"].eq(1).sum())),
            ("  in the model's top %d but not first" % C["K"], int(mm["rank"].between(2, C["K"]).sum())),
            ("  not in the top %d" % C["K"], int(mm["rank"].isna().sum())),
            ("  accepted automatically by the new rule", int(mm.auto_accept.eq(True).sum())),
            ("Firms accepted by the new rule that module 04 had not matched",
             len(set(acc.gvkey) - set(m04.gvkey)))], columns=["measure", "value"])
        disagree = mm[mm["rank"].ne(1)].merge(cand[cand["rank"].eq(1)][["gvkey", "company_name", "cosine_score"]]
                                              .rename(columns={"company_name": "model_top_employer",
                                                               "cosine_score": "model_top_score"}), on="gvkey",
                                              how="left").head(300)
    else:
        comp04 = pd.DataFrame([("module 04 file not found", "")], columns=["measure", "value"])
        disagree = pd.DataFrame()
    strata = review.groupby("stratum").agg(sampled=("review_id", "size"), firms_in_group=("stratum_firms", "first"))
    run_sheet = pd.DataFrame([(k, json.dumps(v, default=str) if isinstance(v, (dict, list)) else v)
                              for k, v in man.items() if k != "pip_freeze"], columns=["item", "value"])
    path = out / f"cnm_run_report_{tag}.xlsx"
    with pd.ExcelWriter(path) as x:
        pd.DataFrame({"About this report": [
            "Prepared for the Research Team", "",
            "Paper-1 name match, VRscores employers to Compustat firms (steps 0-7 of the name matching strategy).",
            "Automatic accepts are provisional: the crosswalk is written only after the blind hand review.",
            "Contains firm and employer names, scores, sizes and context only. No party, donation or DIPI ideology data.",
            "Sheets: Funnel, Bands, Score histogram, Top candidate per firm, Examples by band, Shared employers, "
            "Module 04 comparison, Module 04 disagreements, Review sample, Run."]}).to_excel(
            x, sheet_name="About", index=False)
        funnel.to_excel(x, sheet_name="Funnel", index=False)
        bands.reset_index().to_excel(x, sheet_name="Bands", index=False)
        hist.to_excel(x, sheet_name="Score histogram", index=False)
        top1.to_excel(x, sheet_name="Top candidate per firm", index=False)
        examples.to_excel(x, sheet_name="Examples by band", index=False)
        shared.head(500).to_excel(x, sheet_name="Shared employers", index=False)
        comp04.to_excel(x, sheet_name="Module 04 comparison", index=False)
        disagree.to_excel(x, sheet_name="Module 04 disagreements", index=False)
        strata.reset_index().to_excel(x, sheet_name="Review sample", index=False)
        if subs is not None:
            show_s = ["gvkey", "gvkey_name", "subsidiary_name", "vr_name", "auto_accept_sub", "review_sub",
                      "common_word_flag", "other_firm_conflict", "sub_first_year", "sub_last_year", "vr_emp_median"]
            pick = pd.concat([subs[subs.auto_accept_sub].sample(min(300, int(subs.auto_accept_sub.sum())), random_state=1),
                              subs[subs.review_sub].sample(min(150, int(subs.review_sub.sum())), random_state=1)])
            pick[show_s].to_excel(x, sheet_name="Subsidiary matches", index=False)
            per = (subs[subs.auto_accept_sub].groupby("gvkey").agg(firm=("gvkey_name", "first"),
                                                                   subsidiary_employers=("vrid", "nunique"),
                                                                   workers=("vr_emp_max", "sum"))
                   .sort_values("subsidiary_employers", ascending=False).head(300).reset_index())
            per.to_excel(x, sheet_name="Firms with most subsidiaries", index=False)
        run_sheet.to_excel(x, sheet_name="Run", index=False)
    print(funnel.to_string(index=False))
    return path
