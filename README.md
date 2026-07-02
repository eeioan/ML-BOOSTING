# ML-BOOSTING

CatBoost-based solution for a tabular multiclass classification task. The repository contains a small research trail with feature analysis, GPU training, cross-validation experiments, and submission generation.

## Project Goal

Build a strong gradient-boosting baseline for a structured dataset with mixed numeric and categorical features, then improve it with CatBoost on GPU and fold-based validation.

## Dataset

- `train.csv`: 80,000 rows, 119 features, and a 5-class target (`A` to `E`)
- `test.csv`: 20,000 rows with the same 119 feature columns
- Feature space: columns `f1` to `f119`
- Missing values are present and handled explicitly in the notebooks

## Approach

The best notebook in the repository follows this workflow:

1. Load `train.csv` and `test.csv`
2. Treat `f71` to `f119` as categorical features
3. Use `Phik` correlation analysis to identify additional categorical signal-rich features
4. Train `CatBoostClassifier` on GPU
5. Validate with stratified cross-validation / holdout splits
6. Export predictions to a submission file

## Results

Local validation results from the experiments in this repo:

- Best observed accuracy: `60.8%`
- Several intermediate experiments: roughly `55%` to `59%`

These numbers come from notebook validation, not from a public leaderboard.

## Notebooks

- `better solution/baseline_solution.ipynb` - initial baseline
- `better solution/catboostGPU + Research .ipynb` - feature research, Phik analysis, and CV experiments
- `better solution/catboostGPUbest .ipynb` - strongest CatBoost GPU pipeline
- `works-bad(Wrong Kross-Validation) /catboostGPUcategorial .ipynb` - an earlier experimental branch kept for reference

## Stack

- Python
- Pandas, NumPy
- CatBoost
- scikit-learn
- Phik
- Seaborn, Matplotlib

## Quick Start

Install the dependencies you need for the notebooks:

```bash
pip install catboost scikit-learn pandas numpy phik seaborn matplotlib
```

Then open the notebooks in Jupyter or VS Code and run the pipeline in `better solution/catboostGPUbest .ipynb`.

## Repository Structure

```text
ML-BOOSTING/
├── train.csv
├── test.csv
├── README.md
├── better solution/
│   ├── baseline_solution.ipynb
│   ├── catboostGPU + Research .ipynb
│   └── catboostGPUbest .ipynb
└── works-bad(Wrong Kross-Validation) /
	└── catboostGPUcategorial .ipynb
```

## Notes

- The repository is notebook-driven and keeps exploratory work alongside the best-performing pipeline.
- Some notebooks are intentionally left as experiments or reference attempts.
- If you want to present this project in a portfolio, highlight the GPU CatBoost workflow, feature analysis, and validation discipline.