# IEEE paper: how to get the PDF (Overleaf)

`main.tex` is a complete IEEE conference paper (official `IEEEtran` class, two columns) with
6 figures, 6 tables and 29 references. Every number in it comes from the project's result files.

## Compile on Overleaf (free, nothing to install)

1. Go to <https://www.overleaf.com> and sign in (or create a free account).
2. Click **New Project → Upload Project** and choose **`IEEE_paper_overleaf.zip`** (in the main project folder).
3. Overleaf opens `main.tex` and compiles it automatically with pdfLaTeX. Click **Recompile** if the PDF does not appear.
4. Click the **download** icon above the PDF to save it.

## Before submitting

* Replace the author placeholders at the top of `main.tex`: `[Author Name]`, `[Department]`, `[University]`, `[City]`, `[email address]`.
  For more than one author, copy the whole `\IEEEauthorblockN{...} \IEEEauthorblockA{...}` block and separate the copies with `\and`.
* The paper should come out at about 6–7 pages. If your venue has a page limit, the "Seasonal Analysis" subsection
  and Table V are the easiest to remove without losing the three main evaluations.

## Files

| File | What it is |
|---|---|
| `main.tex` | the paper |
| `figures/*.pdf` | vector figures, made by `python 07_paper_assets.py` |
| `paper_numbers.json` | extra statistics computed for the paper (seasonal MAE, autocorrelation check, data statistics) |

If you re-run the project scripts, the figures update automatically. Numbers written in `main.tex` must then be checked
against `results/*.json` and `paper_numbers.json`, because a `.tex` file does not update itself.
