"""Audit and internally validate PreSurf-XAI using patient-grouped splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.special import logit
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, classification_report, confusion_matrix, f1_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 42
GROUP = "Patient_ID"
DOSE = "Surfactant_Administered"
DESIGN_GROUP = "Surfactant_Group"
EXCLUDED = {GROUP, DOSE, DESIGN_GROUP, "Date", "Treatment_Type"}
NUMERIC = {
    "Gestational_Age_Days_total", "Maternal_Age", "Gravida", "Parity",
    "Birth_Weight", "Birth_Height", "Head_Circumference", "Apgar_1min",
    "Apgar_5min", "Umbilical_pH", "Base_Excess", "FiO2",
}
# This definition is based on field names. Verify availability in local records.
EARLY = [
    "Gestational_Age_Days_total", "Maternal_Age", "Gravida", "Parity",
    "Maternal_Education", "Delivery_Mode", "Maternal_Occupation",
    "Maternal_Diabetes", "Maternal_Blood_Pressure", "Substance_Use_Pregnancy",
    "PROM", "Chorioamnionitis", "History_Premature_Birth", "Antenatal_Steroid",
    "Amniotic_Fluid", "Fetal_Growth", "Fetal_Distress", "IVF",
    "Multiple_Birth", "Infant_Gender", "Birth_Weight",
]


RAW_AUDIT_FIELDS = (
    'Surfactant receiving group',
    'ID',
    'Date',
    'Gestational age(weeks)',
    'Gestational age(Days)',
    'Maternal age (years)',
    'Gravida',
    'Parity',
    "Mother's education level",
    'Mode of delivery (natural or cesarean section)',
    "Pregnant mother's job",
    'Maternal diabetes',
    'Type of treatment',
    'Maternal blood pressure status during pregnancy',
    'Smoking/Drug pregnancy?',
    'PROM',
    'chorioamnionitis',
    'History of premature birth',
    'Antenatal steroid',
    'Amount of amniotic fluid',
    'Growth',
    'Fetal distress (FD)',
    'In vitro fertilization',
    'Multiple birth',
    'gender',
    ' weight at birth',
    'height at birth',
    'head circumference at birth',
    'breathing condition at birth',
    'Presence of respiratory distress',
    'Resuscitation at birth',
    'Oxygen usage',
    'CPAP Usage',
    'Positive pressure ventilation usage',
    'Tracheal intubation',
    'Cardiac compression',
    'Medication usage',
    '1-min Apgar score',
    '5-min Apgar score',
    'Umbilical cord PH',
    'base excess',
    'Respiratory oxygen concentration (FIO2)',
    'Surfactant administeration',
)

def assign_analysis_groups(frame, overrides_file):
    groups, original_ids = pd.factorize(frame[GROUP], sort=True)
    if overrides_file is None:
        return frame.assign(**{GROUP: groups})

    overrides = pd.read_csv(overrides_file)
    if list(overrides.columns) != ["data_row"]:
        raise ValueError("The group overrides CSV must contain only the data_row column.")
    rows = pd.to_numeric(overrides["data_row"], errors="raise")
    if (
        rows.isna().any()
        or not rows.between(1, len(frame)).all()
        or not rows.mod(1).eq(0).all()
        or rows.duplicated().any()
    ):
        raise ValueError("Group overrides must contain unique, 1-based data row numbers.")
    positions = np.sort(rows.to_numpy(dtype=int) - 1)
    if not frame[GROUP].duplicated(keep=False).iloc[positions].all():
        raise ValueError("Group overrides may only target records with a shared source ID.")
    groups[positions] = np.arange(len(original_ids), len(original_ids) + len(positions))
    return frame.assign(**{GROUP: groups})


def read_inputs(encoded_file, raw_file, overrides_file):
    frame = pd.read_excel(encoded_file)
    required = {GROUP, DOSE, DESIGN_GROUP, *EARLY}
    if missing := required - set(frame):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame[GROUP].isna().any() or set(frame[DOSE].unique()) != {0, 1, 2}:
        raise ValueError("Every row requires a patient ID and a dose label of 0, 1, or 2.")

    raw = pd.read_excel(raw_file)
    if not raw["ID"].equals(frame[GROUP]):
        raise ValueError("The original and encoded workbook IDs differ in row order.")
    frame = assign_analysis_groups(frame, overrides_file)
    missing_raw_columns = set(RAW_AUDIT_FIELDS) - set(raw.columns)
    if missing_raw_columns:
        raise ValueError(f"Missing source audit fields: {sorted(missing_raw_columns)}")
    raw_missing = raw.loc[:, list(RAW_AUDIT_FIELDS)].isna().sum()
    encoded_missing = frame.isna().sum()
    diabetes = raw["Maternal diabetes"].isin(["Gestational diabetes", "Diabetes mellitus"])
    treatment_blank = raw["Type of treatment"].isna()
    diabetes_treatment_audit = {
        "diabetes_records": int(diabetes.sum()),
        "blank_in_diabetes_records": int((diabetes & treatment_blank).sum()),
        "recorded_in_diabetes_records": int((diabetes & ~treatment_blank).sum()),
        "blank_in_no_diabetes_records": int((~diabetes & treatment_blank).sum()),
        "recorded_in_no_diabetes_records": int((~diabetes & ~treatment_blank).sum()),
    }
    treatment_encoding = pd.crosstab(
        raw["Type of treatment"].isna().rename("source_blank"),
        frame["Treatment_Type"],
        dropna=False,
    )
    audit = {
        "rows": len(frame),
        "distinct_patient_ids": frame[GROUP].nunique(),
        "repeated_ids": int(frame[GROUP].duplicated(keep=False).groupby(frame[GROUP]).any().sum()),
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "ids_with_differing_dose_labels": int(frame.groupby(GROUP)[DOSE].nunique().gt(1).sum()),
        "design_group_by_documented_dose": pd.crosstab(frame[DESIGN_GROUP], frame[DOSE]).to_dict(orient="index"),
        "raw_missing_by_field": raw_missing.to_dict(),
        "diabetes_treatment_applicability": diabetes_treatment_audit,
        "encoded_missing_by_field": encoded_missing.to_dict(),
        "raw_fields_over_20_percent_blank": raw_missing[raw_missing.gt(0.20 * len(raw))].to_dict(),
        "treatment_type_encoding_by_raw_missingness": treatment_encoding.to_dict(orient="index"),
    }
    audit["numeric_summary_by_documented_dose"] = {
        int(dose): group[sorted(NUMERIC & set(frame))].describe().to_dict()
        for dose, group in frame.groupby(DOSE)
    }
    categorical = sorted(set(frame) - NUMERIC - EXCLUDED)
    audit["categorical_summary_by_documented_dose"] = {
        name: {
            str(dose): {str(code): int(count)
                        for code, count in subset[name].value_counts(dropna=False).items()}
            for dose, subset in frame.groupby(DOSE)
        }
        for name in categorical
    }
    return frame, audit


def grouped_splits(y, groups, folds, seed):
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(splitter.split(np.zeros(len(y)), y, groups))
    classes = set(y)
    for training, validation in splits:
        if set(groups[training]) & set(groups[validation]):
            raise RuntimeError("Patient IDs overlap across a split.")
        if set(y[training]) != classes or set(y[validation]) != classes:
            raise ValueError("A grouped split lacks a class. Use fewer folds or more records.")
    return splits


def pipeline_and_grid(features, stage):
    numeric = [name for name in features if name in NUMERIC]
    categorical = [name for name in features if name not in NUMERIC]
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
        ("categorical", categorical_steps, categorical),
    ])
    if stage == 1:
        model = CatBoostClassifier(
            iterations=150, learning_rate=0.05, random_seed=SEED, thread_count=1,
            verbose=False, allow_writing_files=False,
        )
        grid = {"model__depth": [3, 5], "model__l2_leaf_reg": [3, 10]}
    else:
        model = RandomForestClassifier(
            n_estimators=150, random_state=SEED, n_jobs=1,
        )
        grid = {"model__max_depth": [4, None], "model__min_samples_leaf": [4, 10],
                "model__class_weight": [None, "balanced"]}
    return Pipeline([("preprocess", preprocess), ("model", model)]), grid


def fit_search(pipeline, grid, x, y, groups, folds, seed):
    search = GridSearchCV(
        clone(pipeline), grid, scoring="roc_auc", error_score="raise",
        cv=grouped_splits(y, groups, folds, seed), n_jobs=1,
    )
    return search.fit(x, y)


def metric_values(y, probabilities):
    predicted = (probabilities >= 0.5).astype(int)
    return {
        "auroc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(y, probabilities),
        "brier": brier_score_loss(y, probabilities),
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, average="macro"),
        "positive_recall": float(predicted[y == 1].mean()),
        "negative_recall": float(1 - predicted[y == 0].mean()),
    }


def patient_bootstrap_indices(y, groups, repetitions):
    unique = np.unique(groups)
    index_by_id = [np.flatnonzero(groups == group) for group in unique]
    rng = np.random.default_rng(SEED)
    for _ in range(repetitions):
        draw = rng.integers(len(unique), size=len(unique))
        index = np.concatenate([index_by_id[group] for group in draw])
        if len(np.unique(y[index])) == 2:
            yield index


def bootstrap_intervals(y, probabilities, groups, repetitions):
    values = [
        metric_values(y[index], probabilities[index])
        for index in patient_bootstrap_indices(y, groups, repetitions)
    ]
    summary = pd.DataFrame(values)
    intervals = {
        key: [float(lo), float(hi)] for key, (lo, hi) in
        summary.quantile([0.025, 0.975]).to_dict(orient="list").items()
    }
    return {"valid_resamples": len(values), "percentile_95_ci": intervals}


def paired_auroc_difference(broad, restricted, repetitions):
    y, groups, broad_prob = broad
    restricted_y, restricted_groups, restricted_prob = restricted
    if not (np.array_equal(y, restricted_y) and np.array_equal(groups, restricted_groups)):
        raise RuntimeError("The paired comparison requires identical held-out records.")
    differences = [
        roc_auc_score(y[idx], broad_prob[idx]) - roc_auc_score(y[idx], restricted_prob[idx])
        for idx in patient_bootstrap_indices(y, groups, repetitions)
    ]
    return {
        "broad_minus_restricted_auroc": roc_auc_score(y, broad_prob) - roc_auc_score(y, restricted_prob),
        "percentile_95_ci": np.quantile(differences, [0.025, 0.975]).tolist(),
        "valid_resamples": len(differences),
    }


def summarize_test(y, probabilities, groups, repetitions):
    predicted = (probabilities >= 0.5).astype(int)
    log_odds = logit(np.clip(probabilities, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    # Large C approximates an unpenalized calibration fit and stabilizes separation.
    calibration = LogisticRegression(C=1e6, max_iter=1000).fit(log_odds, y)
    observed, predicted_bin = calibration_curve(y, probabilities, n_bins=5, strategy="quantile")
    fpr, tpr, _ = roc_curve(y, probabilities)
    return {
        "rows": len(y),
        "patient_ids": len(np.unique(groups)),
        "positive_fraction": float(y.mean()),
        "threshold": 0.5,
        "metrics": metric_values(y, probabilities),
        "patient_cluster_bootstrap": bootstrap_intervals(y, probabilities, groups, repetitions),
        "classification_report": classification_report(y, predicted, labels=[0, 1],
                                                      output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        "calibration": {
            "intercept": float(calibration.intercept_[0]),
            "slope": float(calibration.coef_[0, 0]),
            "mean_predicted": predicted_bin.tolist(),
            "observed_fraction": observed.tolist(),
        },
        "roc": {"false_positive_rate": fpr.tolist(), "true_positive_rate": tpr.tolist()},
    }


def held_out_shap(pipeline, x, stage):
    preprocessor = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    transformed = preprocessor.transform(x)
    if stage == 1:
        values = model.get_feature_importance(Pool(transformed), type="ShapValues")[:, :-1]
        scale = "CatBoost raw margin"
    else:
        import shap

        values = shap.TreeExplainer(model)(transformed).values[:, :, 1]
        scale = "Random Forest probability for two doses"

    # Sum dummy-column contributions for each source variable before taking magnitudes.
    by_feature = {}
    offset = 0
    for name in preprocessor.transformers_[0][2]:
        by_feature[name] = float(np.abs(values[:, offset]).mean())
        offset += 1
    categorical = preprocessor.transformers_[1][2]
    if categorical:
        encoder = preprocessor.named_transformers_["categorical"].named_steps["encode"]
        for name, categories in zip(categorical, encoder.categories_, strict=True):
            stop = offset + len(categories)
            by_feature[name] = float(np.abs(values[:, offset:stop].sum(axis=1)).mean())
            offset = stop
    if offset != values.shape[1]:
        raise RuntimeError("The transformed feature count does not match the SHAP output.")
    return {
        "scale": scale,
        "mean_absolute_shap": dict(sorted(by_feature.items(), key=lambda item: -item[1])),
    }


def evaluate(frame, train_rows, test_rows, features, stage, repetitions):
    x = frame[features]
    doses = frame[DOSE].to_numpy()
    patient_ids = frame[GROUP].to_numpy()
    if stage == 2:
        train_rows = train_rows[doses[train_rows] > 0]
        test_rows = test_rows[doses[test_rows] > 0]
    target = (doses >= stage).astype(int)
    dev_x, dev_y, dev_groups = x.iloc[train_rows], target[train_rows], patient_ids[train_rows]
    pipeline, grid = pipeline_and_grid(features, stage)

    outer_aucs = []
    for split_no, (outer_train, outer_valid) in enumerate(
        grouped_splits(dev_y, dev_groups, 5, SEED), start=1,
    ):
        candidate = fit_search(
            pipeline, grid, dev_x.iloc[outer_train], dev_y[outer_train],
            dev_groups[outer_train], 4, SEED + split_no,
        )
        probabilities = candidate.predict_proba(dev_x.iloc[outer_valid])[:, 1]
        outer_aucs.append(roc_auc_score(dev_y[outer_valid], probabilities))

    final = fit_search(pipeline, grid, dev_x, dev_y, dev_groups, 5, SEED)
    test_x = x.iloc[test_rows]
    test_probability = final.predict_proba(test_x)[:, 1]
    result = summarize_test(target[test_rows], test_probability, patient_ids[test_rows], repetitions)
    result["held_out_shap"] = held_out_shap(final.best_estimator_, test_x, stage)
    result["model"] = "CatBoost" if stage == 1 else "Random Forest"
    result["outcome"] = "Any documented dose versus none" if stage == 1 else "Two documented doses versus one"
    result["development"] = {
        "rows": len(train_rows),
        "patient_ids": len(np.unique(dev_groups)),
        "outer_fold_auroc": outer_aucs,
        "outer_auroc_mean": float(np.mean(outer_aucs)),
        "outer_auroc_sd": float(np.std(outer_aucs, ddof=1)),
        "tuned_parameters": final.best_params_,
        "fitted_model_parameters": final.best_estimator_.named_steps["model"].get_params(),
        "apparent_training_accuracy": accuracy_score(dev_y, final.predict(dev_x)),
    }
    return result, (target[test_rows], patient_ids[test_rows], test_probability)


def plot_results(results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for row, stage in enumerate(("stage_1", "stage_2")):
        roc_ax, cal_ax = axes[row]
        for name, run in results.items():
            entry = run[stage]
            auc = entry["metrics"]["auroc"]
            roc = entry["roc"]
            calibration = entry["calibration"]
            roc_ax.plot(roc["false_positive_rate"], roc["true_positive_rate"],
                        label=f"{name} ({auc:.3f})")
            cal_ax.plot(calibration["mean_predicted"], calibration["observed_fraction"],
                        marker="o", label=name)
        for ax in (roc_ax, cal_ax):
            ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
            ax.set(xlim=(0, 1), ylim=(0, 1))
            ax.legend(loc="lower right", fontsize=8)
        stage_label = f"Stage {row + 1}"
        roc_ax.set(title=f"{stage_label} discrimination", xlabel="False-positive rate",
                   ylabel="True-positive rate")
        cal_ax.set(title=f"{stage_label} calibration", xlabel="Mean predicted probability",
                   ylabel="Observed fraction")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def python_number(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unexpected result type: {type(value)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoded", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--group-overrides", type=Path,
        help="Private CSV listing source data rows independently verified to need separate groups.",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--verified-predictors", type=Path, help="One verified column name per line")
    parser.add_argument("--prediction-time", help="Documented prediction time for the verified predictor set")
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive.")
    if bool(args.verified_predictors) != bool(args.prediction_time):
        parser.error("--verified-predictors and --prediction-time must be supplied together.")

    frame, audit = read_inputs(args.encoded, args.raw, args.group_overrides)
    predictors = [name for name in frame if name not in EXCLUDED]
    feature_sets = {"Broad retrospective": predictors, "Provisional early": EARLY}
    if args.verified_predictors:
        verified = list(dict.fromkeys(
            line.strip() for line in args.verified_predictors.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ))
        if not verified or set(verified) - set(predictors):
            parser.error("Provide a nonempty predictor list containing only eligible encoded columns.")
        feature_sets["Verified timing"] = verified

    train, test = grouped_splits(frame[DOSE].to_numpy(), frame[GROUP].to_numpy(), 5, SEED)[0]
    results = {name: {"predictors": features} for name, features in feature_sets.items()}
    comparisons = {}
    # Complete the primary question before fitting the exploratory dose models.
    for stage in (1, 2):
        test_inputs = {}
        for name, features in feature_sets.items():
            print(f"Running {name}, stage {stage}", flush=True)
            result, test_inputs[name] = evaluate(frame, train, test, features, stage, args.bootstrap)
            results[name][f"stage_{stage}"] = result
            print(f"Held-out AUROC: {result['metrics']['auroc']:.3f}", flush=True)
        comparisons[f"stage_{stage}"] = paired_auroc_difference(
            test_inputs["Broad retrospective"], test_inputs["Provisional early"], args.bootstrap,
        )
    report = {
        "seed": SEED,
        "audit": audit,
        "prediction_time_for_verified_feature_set": args.prediction_time,
        "validation": {
            "development_rows": len(train),
            "held_out_rows": len(test),
            "patient_id_overlap": 0,
            "bootstrap_repetitions_requested": args.bootstrap,
            "holdout": "First fold of a five-fold stratified patient-grouped split",
            "model_selection": "Five development outer folds, four inner folds, AUROC scoring",
            "evaluation_unit": "Record, with grouping and bootstrap resampling by patient ID",
        },
        "interpretation": [
            "The same selected cohort was reused. The grouped holdout provides internal validation.",
            "Records with the same analysis patient ID remain grouped.",
            "Stage 2 is exploratory and evaluated among patients with observed administration.",
            "The provisional early features come from field names. Verify availability against timestamps.",
            "The broad feature set includes care-process signals and serves as a retrospective comparison.",
            "Treatment_Type was excluded as conditional on maternal diabetes. Raw blanks must be interpreted by applicability, and encoded zero combines distinct source states.",
            "No clinical operating threshold was established. Class metrics use the reference cutoff of 0.5.",
            "Calibration describes this sampled cohort and should not be transported directly to routine practice.",
        ],
        "results": results,
        "paired_restriction_comparison": comparisons,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "evaluation.json").write_text(
        json.dumps(report, indent=2, default=python_number, allow_nan=False) + "\n", encoding="utf-8",
    )
    plot_results(results, args.output / "roc_and_calibration.png")


if __name__ == "__main__":
    main()
