"""Add the DOIs in new-papers.txt to papers.json. Python standard library only.

Each new paper takes its theme and position from the existing papers whose
titles are most similar. Papers already on the map are never moved.
"""
import html, json, math, random, re, sys, time, urllib.error, urllib.parse, urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "politics-map/1.0 (https://github.com/mitdesai01/literature-universe)"}
PREPRINT = {"10.2139": "SSRN", "10.3386": "NBER Working Paper", "10.31235": "SocArXiv",
            "10.31234": "PsyArXiv", "10.31219": "OSF Preprints", "10.48550": "arXiv"}
STOP = set("the a an of and in on for to from with by how do does is are as at evidence study role "
           "effect effects impact between under when why what their its".split())


def clean(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", html.unescape(s or "")))).strip()


def first(v):
    return (v[0] if v else "") if isinstance(v, list) else (v or "")


def norm_doi(s):
    s = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", s.strip(), flags=re.I).lower()
    m = re.match(r"(?:https?://arxiv\.org/abs/|10\.48550/arxiv\.|arxiv:)(.+)", s)
    return "arxiv:" + re.sub(r"v\d+$", "", m[1]) if m else s


def get(url, accept):
    for wait in (5, 20, 0):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, "Accept": accept}), timeout=40) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code not in (429, 500, 502, 503, 504) or not wait:
                raise
            time.sleep(wait)


def fetch(doi):
    """Crossref first. arXiv DOIs are registered elsewhere, so doi.org answers for those."""
    if not doi.startswith("arxiv:"):
        j = get("https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/"), "application/json")
        if j:
            return j["message"]
    real = "10.48550/arXiv." + doi[6:] if doi.startswith("arxiv:") else doi
    return get("https://doi.org/" + urllib.parse.quote(real, safe="/"), "application/vnd.citationstyles.csl+json")


def words(t):
    return {re.sub(r"(ies|s)$", "", w) for w in re.findall(r"[a-z][a-z0-9-]{2,}", t.lower())} - STOP


def authors(rec):
    a = [x.get("family") or x.get("name") or x.get("literal") or "" for x in rec.get("author", [])]
    a = [x for x in a if x] or ["Unknown"]
    return a[0] if len(a) == 1 else f"{a[0]} & {a[1]}" if len(a) == 2 else \
        f"{a[0]}, {a[1]} & {a[2]}" if len(a) == 3 else a[0] + " et al."


def build(rec, doi, papers, themes, theme=None):
    title, sub = clean(first(rec.get("title"))), clean(first(rec.get("subtitle")))
    if sub and sub.lower() not in title.lower():
        title = title.rstrip(":") + ": " + sub
    date = ((rec.get("issued") or {}).get("date-parts") or [[None]])[0]
    if not title or not date[0]:
        raise ValueError("the record has no title or year")
    W = [words(p["t"]) for p in papers]
    df = Counter(w for s in W for w in s)
    idf = lambda w: math.log(1 + len(papers) / (1 + df[w]))
    size = lambda s: math.sqrt(sum(idf(w) ** 2 for w in s)) or 1
    me = words(title)
    score = [sum(idf(w) ** 2 for w in me & s) / size(me) / size(s) for s in W]
    order = sorted(range(len(papers)), key=lambda i: -score[i])
    if theme is None:
        vote = defaultdict(float)
        for i in order[:12]:
            vote[papers[i]["k"]] += score[i]
        if not any(vote.values()):
            raise ValueError("no similar title on the map; add a theme after a | sign")
        theme = max(vote, key=vote.get)
    near = [i for i in order if papers[i]["k"] == theme][:3]
    rnd = random.Random(doi)
    at = lambda f: [round(sum(papers[i][f][d] for i in near) / len(near) + rnd.uniform(-.03, .03), 3)
                    for d in range(len(papers[0][f]))]
    prefix = doi.split("/")[0]
    venue = "arXiv" if doi.startswith("arxiv:") else PREPRINT.get(prefix)
    kind = 1 if venue or rec.get("type") == "posted-content" else 0
    venue = venue or clean(first(rec.get("container-title"))) or clean(rec.get("publisher")) or "Unknown outlet"
    if re.search(r"academy of management.*proceedings", venue, re.I):
        kind, venue = 2, "AOM Annual Meeting Proceedings"
    index = {p["d"]: i for i, p in enumerate(papers)}
    refs = dict.fromkeys(index[r["DOI"].lower()] for r in rec.get("reference") or []
                         if r.get("DOI") and r["DOI"].lower() in index)
    return dict(t=title, a=authors(rec), y=date[0], m=date[0] * 12 + (date[1] if len(date) > 1 else 0), v=venue,
                s=kind, c=rec.get("is-referenced-by-count") or 0, d=doi, k=theme, p=at("p"), g=at("g"),
                n=order[:5], r=list(refs), x=1)


def main():
    papers = json.loads((HERE / "papers.json").read_text(encoding="utf-8"))
    themes = [t["name"] for t in json.loads((HERE / "themes.json").read_text(encoding="utf-8"))]
    have, added, failed = {p["d"] for p in papers}, 0, []
    for line in (HERE / "new-papers.txt").read_text(encoding="utf-8").splitlines():
        line = line.split(" #")[0].strip()
        if not line or line.startswith("#"):
            continue
        raw, _, want = line.partition("|")
        doi = norm_doi(raw)
        if doi in have:
            continue
        try:
            theme = None
            if want.strip():
                hits = [i for i, n in enumerate(themes) if want.strip().lower() in n.lower()]
                if len(hits) != 1:
                    raise ValueError(f"theme '{want.strip()}' matches {len(hits)} themes")
                theme = hits[0]
            rec = fetch(doi)
            if not rec:
                raise ValueError("no record found for this DOI")
            p = build(rec, doi, papers, themes, theme)
        except Exception as e:
            failed.append(f"{raw.strip()}: {e}")
            continue
        papers.append(p); have.add(doi); added += 1
        print(f"Added: {p['t']} ({p['y']}) -> {themes[p['k']]}")
        time.sleep(1)
    if added:
        rows = ",\n".join(json.dumps(p, ensure_ascii=False, separators=(",", ":")) for p in papers)
        (HERE / "papers.json").write_text("[\n" + rows + "\n]", encoding="utf-8")
    for f in failed:
        print("::warning::Not added. " + f)
    print(f"{added} added, {len(failed)} not added, {len(papers)} on the map")


if __name__ == "__main__":
    main()
