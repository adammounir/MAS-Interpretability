# Notebooks

Exploration and prototypes. Nothing in `src/` imports them.

- `debate_exploration.ipynb` - first prototype (laptop, interactive).
- `debate_phase1_cluster.ipynb` - phase-1 runs with papermill (cluster or laptop): one model on the accelerator at a time, resume, run metadata, comparison with the no-exchange schedule (`docs/decisions.md` D-011 to D-017).

- Notebooks run with papermill have a cell tagged `parameters` (model preset, dataset, number of questions, schedules).
- Commit notebooks without outputs (`jupyter nbconvert --clear-output --inplace <notebook>.ipynb`); results go to `results/`.
- Code that is reused moves to `src/masinterp/` with tests.
