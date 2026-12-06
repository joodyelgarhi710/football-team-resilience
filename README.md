# Team Resilience in Football – A Quantitative Analysis

Bachelor's thesis in Media Informatics at **LMU Munich** (2026), supervised by Prof. Dr. Dieter Kranzlmüller.

**How do football teams react after conceding a goal – and does that reaction predict whether they come back?**

This project uses event data from international men's and women's tournaments to measure how teams change their behaviour after a setback, and tests whether those changes can predict a comeback with statistical and machine learning models.

---

## Approach

1. **Feature engineering** – For every goal conceded, the team's behaviour is compared *before* and *after* the setback using event data:
   - **Compactness** – average distance of a team's actions from their centroid (how tightly the team plays)
   - **Centroid** – average position on the pitch, normalised for attacking direction
   - **Pressures** – number of pressing actions
   - **Pass success** – share of successful passes
   - plus game context: **goal differential** and **time remaining**
2. **Exploratory data analysis** – summary statistics and group comparisons between comeback and non-comeback situations.
3. **Predictive modelling** – predicting `comeback` (1 = team came back, 0 = no comeback):
   - Logistic regression (train/test split and 5-fold cross-validation, odds ratios)
   - Random forest and gradient boosting (in-sample and train/test)
   - Generalised linear mixed model (GLMM) with a random intercept per match, evaluated with grouped cross-validation

## Dataset

| | |
|---|---|
| Source | [StatsBomb Open Data](https://github.com/statsbomb/open-data) |
| Matches | 65 international matches (men's and women's tournaments) |
| Setbacks analysed | 206 (189 complete cases) |

## Key results

| Model | Evaluation | ROC-AUC |
|---|---|---|
| Logistic regression | 30 % hold-out test set | **0.73** |
| Logistic regression | 5-fold cross-validation (pooled) | **0.72** |
| Random forest | 5-fold cross-validation | 0.71 |
| Gradient boosting | train/test | 0.55 |
| GLMM (random intercept per match) | grouped CV by match | ~0.50 |

- **Simple, interpretable models worked best.** Logistic regression outperformed the more complex tree-based models on this small dataset.
- **Game context dominates.** Time remaining and goal differential were the strongest predictors of a comeback.
- **Behavioural changes add signal, but carefully.** Changes in compactness and pressing were associated with comebacks, but the effect did not generalise to unseen matches once match-level differences were controlled for (GLMM with grouped CV). This shows how important it is to validate models on truly unseen data.

<p align="center">
  <img src="results/roc_curve_logistic_regression.png" width="480" alt="ROC curve of the logistic regression model">
</p>

## Repository structure

```
analysis/
  00_first_analysis.ipynb               # first version of the feature engineering
  01_feature_engineering.ipynb          # load StatsBomb events, compute before/after metrics per setback
  02_exploratory_analysis.ipynb         # descriptive statistics and group comparisons
  03_logistic_regression_cv.ipynb       # logistic regression: train/test + 5-fold CV, ROC curve
  04_logistic_regression_odds_ratios.ipynb
  05_random_forest_in_sample.ipynb
  06_random_forest_train_test.ipynb
  07_gradient_boosting_in_sample.ipynb
  08_gradient_boosting_train_test.ipynb
  09_glmm_in_sample.ipynb               # mixed model with random intercept per match
  10_glmm_grouped_cv.ipynb              # GLMM evaluated with GroupKFold by match
  team_resilience_summary_v6_timefixed.csv        # engineered dataset (men's matches)
  team_resilience_summary_v6_timefixed_women.csv  # engineered dataset (incl. women's matches)
  *.csv, *.png, *.txt, glmm_results*/   # all model outputs (reports, confusion matrices, ROC curves, ...)
results/
  roc_curve_*.png, glmm_summary_*.txt
data/
  statsbomb_data_part1-4.zip            # raw StatsBomb event data (137 match files, zipped)
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook analysis/
```

The engineered datasets and every model output are included, so notebooks **02–10 run directly** from the `analysis/` folder.

To re-run the feature engineering (notebooks 00–01), unzip the four files in `data/` into the `analysis/` folder. They contain the raw StatsBomb event data for all 137 matches as JSON files.

## Tech stack

Python · pandas · NumPy · scikit-learn · statsmodels · matplotlib · seaborn · Jupyter

## Data attribution

Data provided by [StatsBomb](https://statsbomb.com/) via the StatsBomb Open Data repository.

## Author

**Joody Elgarhi** – [LinkedIn](https://www.linkedin.com/in/joody-elgarhi-41424431a)
