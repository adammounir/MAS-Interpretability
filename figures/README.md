# Figures

Diagram sources (TikZ). The style is defined once in `style/figstyle.tex`; its rules are in [`docs/figures.md`](../docs/figures.md).

- `style/figstyle.tex`: colours, line width, box/panel/tab/arrow/graph styles.
- `src/`: one standalone `.tex` per diagram, starting with `\input{../style/figstyle}`.
  - `style_reference.tex`: reference figure for the style (panel, tab, agent boxes, arrows).
  - `interaction_graphs.tex`: the standard interaction graphs of phase 1.

Compile from `figures/src/`:
```bash
latexmk -pdf <name>.tex        # pdflatex, Helvetica clone
latexmk -xelatex <name>.tex    # exact font (TeX Gyre Heros)
```
Compiled PDFs are not committed.
