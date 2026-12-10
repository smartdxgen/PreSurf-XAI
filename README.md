# PreSurf-XAI

PreSurf-XAI is a research pipeline for modeling documented surfactant administration in preterm infants admitted to the NICU for respiratory distress.

- **Stage 1** uses CatBoost to estimate whether at least one dose was administered. The intended prediction time is after NICU admission and before the first dose.
- **Stage 2** uses Random Forest to explore one versus two documented doses among treated infants. This is an exploratory dose-count analysis.

## Run the corrected analysis

Use Python 3.14 and install the pinned dependencies:

```bash
python -m pip install -r analysis/requirements.txt
```

With institutional authorization and access to the matching encoded and source workbooks, run:

```bash
python analysis/run_corrected_analysis.py --encoded /path/to/encoded.xlsx --raw /path/to/source.xlsx --output /path/to/new-results
```

The workbooks must align in row order. The encoded workbook must include `Patient_ID`, `Surfactant_Group`, `Surfactant_Administered` (0, 1, or 2), `Treatment_Type`, and the predictor columns. See the script for the restricted predictor list and data checks. The output directory must be new.

For exact reproduction of the study run, use the authorized study workbooks and include `--group-overrides /path/to/reviewed-overrides.csv`. The private overrides file has one column named `data_row`, with 1-based data-row positions excluding the header. Each entry must come from clinical record verification. Keep paths, workbooks, and the override file outside this public repository.

## Evaluation and results

The analysis uses a shared, patient-grouped holdout, nested grouped cross-validation, and training-fold preprocessing. It compares a broad retrospective predictor set with a restricted provisional early predictor set. The broad predictor set includes respiratory and care-process variables. The analysis reports cluster-bootstrap intervals, calibration, and grouped SHAP summaries.

Classification metrics use a reference probability cutoff of 0.50. The script writes `evaluation.json` and `roc_and_calibration.png` to the chosen local output directory.

Stage 1 targets observed treatment under local practice. Clinical use would require prospective timing verification and external validation. Stage 2 does not establish a rule for repeat dosing.

## Exploratory operating points

After fitting the primary models, reproduce the development-only logistic recalibration and Youden cutoff selection for Stage 1 and the alternative-cutoff comparison for Stage 2:

```bash
python analysis/run_exploratory_operating_points.py --encoded /path/to/encoded.xlsx --raw /path/to/source.xlsx --group-overrides /path/to/reviewed-overrides.csv --output /path/to/operating-points.json
```

The command writes aggregate results to a new file. Use `--stage 1` or `--stage 2` to run a single analysis. These operating points are exploratory.

## Reporting checks

The reporting audit adds gestational-age baselines, cumulative predictor sets, gestational-age strata, percentile bootstrap intervals for additional metrics, prevalence scenarios, and corrected Stage 1 SHAP plots. The split-sensitivity script reports grouped out-of-fold performance across seeds and tests the gestational-age eligibility discrepancy. Both require authorized files and the same reviewed override CSV described above.

```bash
python analysis/run_reporting_audit.py --encoded /path/to/encoded.xlsx --raw /path/to/source.xlsx --group-overrides /path/to/reviewed-overrides.csv --output /path/to/reporting-audit.json --shap-figure /path/to/stage1-shap.png
python analysis/run_split_sensitivity.py --encoded /path/to/encoded.xlsx --raw /path/to/source.xlsx --group-overrides /path/to/reviewed-overrides.csv --output /path/to/split-sensitivity.json
```

The primary analysis records the source-field and applicability audit in the local evaluation JSON. Bootstrap intervals are conditional on fixed fitted models. Report valid replicate counts after excluding one-class resamples.

## Data access

Study workbooks and study results are kept outside this public repository. Requests for patient-level data should be directed to the corresponding author and are subject to institutional approval, applicable data-sharing agreements, and ethics requirements.
