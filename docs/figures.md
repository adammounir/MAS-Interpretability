# Figure style

Every figure of the project (diagrams, plots, slides, paper) follows this style, so that a colour or a shape means the same thing everywhere.
Diagrams: `figures/style/figstyle.tex` (TikZ). Plots: `masinterp.analysis.style` (matplotlib). Examples: `figures/src/`.

## 1. Colours

Palette of Wong (2011, *Nature Methods* 8:441), also called Okabe–Ito: distinguishable with the common forms of colour blindness.

| Role | Colour | Used for |
|---|---|---|
| Agent 1 | `#0072B2` | everything that belongs to agent 1 |
| Agent 2 | `#E69F00` | everything that belongs to agent 2 |
| Agent 3 | `#009E73` | everything that belongs to agent 3 |
| Key | `#D55E00` | the unit we follow (a key fact, a deleted answer, the same information repeated by another agent), errors, the second series of a comparison |
| Mechanism | `#CC79A7` | model internals (phase 2 only) |
| Ink | `#000000` | text, outlines, arrows, axes |
| Muted | `#5C5C5C` | secondary text, reference lines |
| Tab | `#E3E3E3` | title tabs of panels |
| Surface | `#F5F5F5` | panel background |
| Neutral | `#BDBDBD` | a unit that belongs to no agent |

Each agent colour has three intensities:

| | Agent 1 | Agent 2 | Agent 3 | Used for |
|---|---|---|---|---|
| full | `#0072B2` | `#E69F00` | `#009E73` | lines and markers in plots |
| 30 % | `#B2D5E8` | `#F8E2B2` | `#B2E2D5` | agent nodes in interaction graphs |
| 14 % | `#DBEBF4` | `#FCF2DB` | `#DBF1EB` | boxes in diagrams |

Text in an agent colour uses the darker variants `#0072B2`, `#9A6A00`, `#00785A`. Most text stays in ink.

Rules:
- A colour keeps its role in every figure. Agents are numbered 1–3 as in `docs/method.md`, and agent *i* always has the same colour, whatever its position in a graph.
- Never encode a binary difference (correct / wrong, yes / no) with red against green. Correct = ink with ✓; wrong = key colour with ×.
- No other colours. A new role needs an entry in `docs/decisions.md`.

## 2. Shapes (diagrams)

- Square corners everywhere. No rounded boxes, no shadows, no gradients.
- **One line width, 0.8 pt, for every outline and arrow** (`\figlw`). Outlines are black.
- Boxes: black outline, filled with the 14 % tint of the agent they belong to.
- Panels: black outline on the surface grey, with a **title tab** attached to the top-left corner (grey fill, black outline, bold title), e.g. "(a) Original discussion".
- Arrows: black, straight, small solid head. Labels on arrows in muted text.
- Interaction graphs: agents as circles (30 % tint, black outline, number inside); edge *j → i* means "*i* reads the previous answer of *j*"; self-loops drawn as small loops.

## 3. Plots

- One axis per panel (no dual axes); left and bottom spines only; ticks outward; no grid.
- Lines 1.6 pt, markers 5 pt; series named by direct labels at the end of the line rather than a legend box when possible.
- Effects are shown as a point with its 95 % interval; the reference (0, or the no-exchange schedule) is a dashed muted line.
- Every plot of a graph effect states its reference and *n*.
- Illustrative values are labelled as such in the figure itself.

## 4. Type

- Font: TeX Gyre Heros (a Helvetica clone); Helvetica or Arial as fallback. Maths in the LaTeX default.
- Paper: 9 pt base, 8 pt legends and annotations, 7 pt ticks (never smaller), at the final width: one column 3.5 in, full page 7.2 in. Slides: 24 / 20 / 18 pt.
- Labels in English, sentence case. Bold only for titles, agent names and the answer.

## 5. Files

- `figures/style/figstyle.tex`: colours, `\figlw`, styles `box`, `bubble`, `panel`, `tab`, `header`, `calcbox`, `rulebox`, `flow`, `gnode`, `gedge`, `note`, and helpers `\hl`, `\relay`, `\removed`, `\ans`, `\okmark`, `\badmark`.
- `figures/src/*.tex`: one standalone file per diagram (`\input{../style/figstyle}`); compile with `latexmk -pdf` (or `-xelatex` for the exact font). Compiled PDFs are not committed.
- `src/masinterp/analysis/style.py`: the same constants for matplotlib, `apply_style("paper" | "slides")`, `agent_color(i)`, `tint(color, fraction)`.

## 6. Checklist before a figure goes into a report or the paper

- Colours only from the table above, each in its role.
- All outlines black, 0.8 pt; square corners.
- Smallest text ≥ 7 pt at the final width.
- The caption states what was measured, *n*, the reference and what the intervals are.
