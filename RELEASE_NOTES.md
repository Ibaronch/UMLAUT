# UMLAUT 2.0.0

Suggested GitHub tag: `2.0.0` (same style as the previous tags `1.0` and `2.0.beta`).

Bug-fix release of the Python version of UMLAUT; it replaces the beta version 2.0.beta. For valid inputs the results
are unchanged, except in the cases listed under "Fixed".

## Fixed

- **`test=True` without `CLN`** stopped with a `TypeError`. The default `CLN` is now computed first and then increased
  by 1, as already done when `CLN` is given.
- **`GETPDF=True` with `def_x_PDF=True`** stopped with a `ValueError`. If the training set had exactly 100 objects it
  did not stop, but the returned PDF was wrong. `def_x_PDF` now only selects the default 100-point grid; the PDF is then
  computed as for any other grid.
- **PDFs with more than one output.** When the PDF grid has one column per output (as the default grid does), all
  outputs were binned on the grid of the first output, so the PDFs of the other outputs were zero. Each output now uses
  its own grid column.
- **`IN_SCALINGS` as a 1D vector** stopped with an `IndexError`. With a single output, `out_scalings` is returned as a
  2D array, and its average over the test instances is a 1D vector: `Examples/ex3.py` passes this vector back as
  `IN_SCALINGS` and stopped at its second run. A 1D vector is now applied to every output.
- **Examples in `README.md` and `documentation.md`** returned only placeholder values, because their training sets had
  fewer than `3 × CLN` valid values per feature. The training sets have been enlarged. The code blocks of both files,
  which were never closed, are now closed.
- **`Examples/ex5.py` and `Examples/ex6.py`** stopped with a `TypeError` with pandas 3 or later, which no longer has the
  `delim_whitespace` option of `read_csv`. They now use the equivalent `sep=r'\s+'`, valid with every pandas version.
- **`Examples/UMLAUT.py`**, the copy of `UMLAUT.py` imported by the example scripts, is updated to 2.0.0 (with the old
  copy, `Examples/ex3.py` still stopped).

## Changed

- **Version number in the code**: `UMLAUT.Version` and `UMLAUT.__version__` ("2.0.0"); `python UMLAUT.py` prints the
  version. Version history in the header of `UMLAUT.py` and in `README.md`.
- A **warning** now reports the test instances skipped for lack of usable data: no valid input feature, no feature with
  at least `3 × CLN` valid training values, or too few training samples valid in all the used features. As before, the
  outputs of these instances keep the placeholder values (estimate 0 or `None`, uncertainty and feature weights -99).
- `README.md`: `UMLAUT.py` needs only `numpy` and `scipy`; `pandas` and `matplotlib` are needed only by the scripts in
  `Examples`. Added a note on the `3 × CLN` rule, a Zenodo DOI badge, the version history and a citation section.
- `documentation.md`: notes on the `3 × CLN` rule, on `CLN` with `test=True`, on `def_x_PDF`, and on the accepted shapes
  of `X_PDF` and `IN_SCALINGS`.

## Files changed

`UMLAUT.py`, `README.md`, `documentation.md`, `Examples/UMLAUT.py` (identical to `UMLAUT.py`), `Examples/ex5.py`,
`Examples/ex6.py`. The other files in `Examples` (scripts and data files `Set_*.txt`) are unchanged.

## Verification

- 153 test configurations covering all the options: outputs and warnings are bit-identical to the previous version,
  except in the cases listed above.
- Scripts in `Examples` (`ex1`, `ex2`, `ex2B`, `ex3`, `ex4`, `ex5`, `ex6`), run in their folder with the distributed
  data files: results bit-identical to 2.0.beta; `ex3` now runs to the end. Checked with fixed (64-byte) memory
  alignment, because the local linear fit (`AVERAGE='fit'`) can differ in the last digit (about 1e-15) depending on
  memory alignment.
- All the scripts in `Examples` also run with pandas 3.1 and numpy 2.5.
- The examples in `README.md` and `documentation.md` run and return estimates.
