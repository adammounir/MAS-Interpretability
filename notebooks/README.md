# Notebooks

Exploration and prototypes. Nothing in `src/` imports them.

- Notebooks run with papermill have a cell tagged `parameters` (model preset, dataset, number of questions, schedules).
- Commit notebooks without outputs (`jupyter nbconvert --clear-output --inplace <notebook>.ipynb`); results go to `results/`.
- Code that is reused moves to `src/masinterp/` with tests.
