# Report source

ACL two-column template (`acl.sty`, `acl_natbib.bst` from
[acl-org/acl-style-files](https://github.com/acl-org/acl-style-files)). Figures are read from
`report/figures/` (made by `python -m src.report`); every number comes from
`report/numbers.md`, or from the results file named next to it in the text.

Build (one self-contained command, BibTeX included):

```bash
tectonic -X compile report/latex/report.tex
cp report/latex/report.pdf report.pdf
```

Any TeX Live install works too: `pdflatex report && bibtex report && pdflatex report && pdflatex report`
from this folder.
