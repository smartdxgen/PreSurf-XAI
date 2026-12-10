"""Reproduce the exploratory Stage 1 calibration and Stage 2 cutoff analyses."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             classification_report, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)

import run_corrected_analysis as core


def select_cutoff(y, scores):
    fpr, tpr, cutoffs = roc_curve(y, scores, drop_intermediate=False)
    finite = np.isfinite(cutoffs)
    objective = tpr[finite] - fpr[finite]
    ties = np.isclose(objective, objective.max(), atol=1e-12, rtol=0)
    return float(cutoffs[finite][ties].max()), float(objective.max())


def classification(y, scores, cutoff):
    prediction = scores >= cutoff
    return dict(accuracy=accuracy_score(y, prediction),
                balanced_accuracy=balanced_accuracy_score(y, prediction),
                macro_f1=f1_score(y, prediction, average="macro", zero_division=0),
                recall=float(prediction[y].mean()),
                specificity=float((~prediction[~y]).mean()))


def bootstrap_operating_points(y, scores, groups, cutoff, repetitions, stage):
    indices = list(core.patient_bootstrap_indices(y, groups, repetitions))

    negative, positive = ("one", "two") if stage == 2 else ("none", "any")

    def summarize(threshold):
        point = classification(y, scores, threshold)
        samples = [classification(y[i], scores[i], threshold) for i in indices]
        intervals = {k: np.quantile([r[k] for r in samples], [0.025, 0.975]).tolist()
                     for k in point}
        predicted = scores >= threshold
        return dict(threshold=threshold, metrics=point, ci=intervals,
                    matrix=confusion_matrix(y, predicted, labels=[False, True]).tolist(),
                    classes=classification_report(y, predicted, labels=[False, True],
                        target_names=[negative, positive], output_dict=True, zero_division=0)), samples

    baseline, base_samples = summarize(0.5)
    alternative, alt_samples = summarize(cutoff)
    delta = {k: np.quantile([a[k] - b[k] for b, a in zip(base_samples, alt_samples, strict=True)],
                           [0.025, 0.975]).tolist() for k in baseline["metrics"]}
    auc_samples = [roc_auc_score(y[i], scores[i]) for i in indices]
    return dict(valid_bootstrap_replicates=len(indices), auroc=roc_auc_score(y, scores), auroc_ci=np.quantile(auc_samples, [0.025, 0.975]).tolist(),
                baseline=baseline, alternative=alternative, paired_delta_ci=delta)


def evaluate(frame, features, train, test, stage, repetitions):
    dose = frame[core.DOSE].to_numpy()
    if stage == 2:
        train, test = train[dose[train] > 0], test[dose[test] > 0]
    groups = frame[core.GROUP].to_numpy()
    target = dose >= stage
    dev_y, test_y = target[train], target[test]
    dev_groups = groups[train]
    x = frame[features]
    dev_x = x.iloc[train]
    pipeline, grid = core.pipeline_and_grid(features, stage)
    oof = np.full(len(train), np.nan)
    for n, (fit, valid) in enumerate(core.grouped_splits(dev_y, dev_groups, 5, core.SEED), 1):
        model = core.fit_search(pipeline, grid, dev_x.iloc[fit], dev_y[fit], dev_groups[fit], 4, core.SEED + n)
        oof[valid] = model.predict_proba(dev_x.iloc[valid])[:, 1]
    if not np.isfinite(oof).all():
        raise ValueError("Missing out-of-fold predictions.")
    final = core.fit_search(pipeline, grid, dev_x, dev_y, dev_groups, 5, core.SEED)
    scores = final.predict_proba(x.iloc[test])[:, 1]
    cutoff, objective = select_cutoff(dev_y, oof)
    if stage == 2:
        result = bootstrap_operating_points(test_y, scores, groups[test], cutoff, repetitions, stage)
        result["oof_youden"] = objective
        return result

    def logits(p):
        return logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)

    recalibrator = LogisticRegression(C=1e6, max_iter=1000).fit(logits(oof), dev_y)
    calibrated = recalibrator.predict_proba(logits(scores))[:, 1]
    return dict(auroc=roc_auc_score(test_y, scores),
                raw_brier=brier_score_loss(test_y, scores),
                recalibrated_brier=brier_score_loss(test_y, calibrated),
                calibration_model_intercept=float(recalibrator.intercept_[0]),
                calibration_model_slope=float(recalibrator.coef_[0, 0]),
                oof_youden_cutoff=cutoff, oof_youden=objective,
                operating_points=bootstrap_operating_points(test_y, scores, groups[test], cutoff, repetitions, stage))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoded", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--group-overrides", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("1", "2", "both"), default="both")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive.")
    frame, _ = core.read_inputs(args.encoded, args.raw, args.group_overrides)
    doses = frame[core.DOSE].to_numpy()
    groups = frame[core.GROUP].to_numpy()
    train, test = core.grouped_splits(doses, groups, 5, core.SEED)[0]
    sets = {"Broad retrospective": [c for c in frame if c not in core.EXCLUDED],
            "Provisional early": core.EARLY}
    result = {}
    stages = (1, 2) if args.stage == "both" else (int(args.stage),)
    for stage in stages:
        block = {}
        for name, features in sets.items():
            print(f"Stage {stage}: {name}", flush=True)
            block[name] = evaluate(frame, features, train, test, stage, args.bootstrap)
        result[f"stage_{stage}"] = block
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
