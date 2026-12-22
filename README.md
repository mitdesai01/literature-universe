# literature-universe

- [Politics and organizations map](https://mitdesai01.github.io/literature-universe/politics-map/): interactive 3D map of research on politics and organizations, including working papers
- [Original literature plot](https://mitdesai01.github.io/literature-universe/)

## Updating the politics map

**Add a paper:** put its DOI on a new line in [`politics-map/new-papers.txt`](politics-map/new-papers.txt) and commit to `main`. A GitHub Action looks the paper up, places it beside the papers with the most similar titles and rebuilds the site. If a DOI could not be added, the run in the Actions tab says why.

**Change anything else:** edit the file and commit to `main`. GitHub Pages republishes the site.

| File in `politics-map/` | What it holds |
|---|---|
| `index.html` | The page and its text |
| `papers.json` | The papers, one per line |
| `themes.json` | Theme names, descriptions and colors |
| `add_papers.py` | The script that the Action runs |

In `papers.json`, papers refer to each other by their order in the file. Do not delete or reorder lines.
