# Text and equations of the API documentation

`scripts/build_docs.py` adds each of these files to the page of the module with the same name. Figures
are drawn by `scripts/make_figures.py`.

* Each notebook in `Examples/notebooks` becomes a page in `tutorials/`, with the results saved in it. `pymap3d.md` links them.
  `tutorials/functions.html` lists the functions that they use, and makes itself.
* Write equations with MathJax: `\(` and `\)` in a line, `$$` on their own lines.
* Link a figure as `figures/name.svg`, and describe it in the alternative text.
* Only give a source that you have checked.
