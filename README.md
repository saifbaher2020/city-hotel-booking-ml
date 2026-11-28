# City Hotel Booking ML — Team 61

CSE382 | Corrected Milestone 1 working copy, prepared for Milestone 2.

## Active workflow

- `data/H2.csv`: original 79,330 × 31 source dataset, unchanged.
- `src/data/`: EDA, missing-value audit, verified missing-value visualization, initial feature policy.
- `src/preprocessing/split_data.py`: original grouped stratified split generator.
- `clean_data.py`: eligibility rules (exclude known zero guests or zero nights; retain zero ADR alone and exact duplicate records).
- `finalize_feature_policy.py`: derive approved 16/16/8 feature lists and audit predictor overlap.
- `preprocessor.py`: shared imputation, scaling and encoding factory.
- `modeling_pipeline.py`: development loader, integrated pipelines, grouped CV and smoke checks.
- `train_final_baselines.py`: all five baseline estimators and saved complete pipelines.

## Setup and reproduction (PowerShell from project root)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/data/professional_eda.py
python src/data/feature_audit.py
python src/data/audit_missing_values.py
python src/data/visualize_verified_missing.py
python src/preprocessing/clean_data.py
python src/preprocessing/finalize_feature_policy.py
python src/preprocessing/modeling_pipeline.py
python src/preprocessing/train_final_baselines.py
```

The frozen `outputs/splits/split_assignments.csv` is included and should be retained. If it is missing, `python src/preprocessing/split_data.py` is the original regeneration command; use the pinned environment and compare against the frozen assignments before adopting a regenerated split. The original split uses full-row grouping, cancellation stratification and seeds 42/43. Do not repeatedly select or inspect test performance. The EDA scripts describe the source dataset, not the final modeling population.

## Final policy and results

Training: 56,354 eligible rows; validation: 11,284 eligible rows. Initial booking is the intended prediction point; published data may reflect later booking snapshots, so feature timing cannot be guaranteed. The six-feature sensitivity results are retained in `outputs/audit/feature_sensitivity/`. Customer history is omitted from supervised models; MarketSegment and CustomerType are omitted from clustering. Remaining supervised booking categories are conditional on availability at prediction time. Numerical mode imputation and StandardScaler; categorical Unknown imputation and one-hot encoding; fit on training only. Grouped CV fits a new pipeline per fold.

| Model | Validation / training sample result |
|---|---|
| Linear Regression | MAE 16.8773, RMSE 22.9616, R² 0.6276 |
| Logistic Regression | accuracy 0.7527, F1 0.6773, ROC-AUC 0.8276 |
| MiniBatch K-Means | silhouette 0.1554, DB 1.9462 (2,000 training rows) |

Final pipelines, metrics, predictions, confusion matrices and cluster profiles are in `outputs/baselines_final/`. Historical comparison tables and EDA figures are retained; they are not final model metrics. Original experiments and scripts are recoverable from the original Project(2).zip. The extreme ADR sensitivity experiment and clustering stability analysis remain pending. No final test evaluation has been performed.

## Working copy versus submission

This is a local working copy, not the official submission ZIP. Final joblib pipelines are included for local use only; regenerate in the pinned environment if needed. Exclude serialized fitted models from the official submission. The full progress report is still required; the included EDA report is historical. Repository URL supplied in the handover: https://github.com/saifbaher2020/city-hotel-booking-ml-team (verify against local `git remote -v`; earlier README used a different URL). Team roster, individual contributions and submitted commit SHA must be completed by the team. Do not replace or delete your existing `.git` directory.

Dataset reference: António, Almeida and Nunes, Hotel booking demand datasets, Data in Brief (2019), https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/.
