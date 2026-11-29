#!/usr/bin/env python3
"""Check every number printed in the camera-ready paper against the released files.

Paper: M. Abusaqer, "Calibrated Membership Inference Auditing of NLP Text
Classifiers," IEEE ICTAI 2026.

Each reported quantity is recomputed from the record-level files where they exist
(attack scores, model outputs, split manifests) and compared both with the value
stored in the summary files and with the value printed in the paper. ROC-AUC,
thresholds, low-FPR rates, top-risk precision, and the stratified bootstrap
intervals are recomputed with the same functions the study used (src/attack_metrics.py)
and the recorded seeds. The four bundle hashes printed in Section III-F are
recomputed from the released inventories and, file by file, from the released bytes.

Each file is read the way the stage that produced the number read it. The
Logistic Regression evaluation and the DistilBERT threshold selection loaded the
saved score files with the default pandas parser, which is not correctly rounded
for some 19-digit decimals; the held-out DistilBERT metrics were computed in memory
from the exact scores, and the threshold-selection comparison read the files with
correctly rounded parsing. Reading
a file the other way can move a score that ties a threshold to the other side of it
(three DistilBERT 3-epoch test records, for example).

Usage (from the repository root):
    python scripts/verify_paper_numbers.py                  # no network needed
    python scripts/verify_paper_numbers.py --with-sst2-text # also rebuilds the 28
        text-free files from SST-2 (downloads 3.2 MB) and checks their original
        SHA-256, so every file behind the four printed hashes is checked from bytes
    python scripts/verify_paper_numbers.py --fast           # skip the bootstrap reruns

Needs numpy, pandas, and scikit-learn (pyarrow as well for --with-sst2-text).
Exit status 0 means every check passed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import attack_metrics  # noqa: E402  (module used by the study, released unchanged)

SPLITS = REPO / "data_splits" / "sst2_corrected_seed42"
SOURCE = REPO / "data_splits" / "sst2_source_manifests"
LR = REPO / "results" / "sst2_lr"
DB = REPO / "results" / "sst2_distilbert"
THRESH = REPO / "results" / "reviewer1_threshold_comparison_seed42"

C_VALUES = [0.1, 0.3, 1.0, 10.0]
C_TAGS = {0.1: "0_1", 0.3: "0_3", 1.0: "1_0", 10.0: "10_0"}
EPOCHS = [1, 2, 3]
PRIMARY = {"global_loss": "score_loss",
           "maximum_confidence": "score_max_confidence",
           "class_conditional_loss": "score_class_conditional_loss"}
D4, D3, D2 = 0.5e-4, 0.5e-3, 0.5e-2     # half a unit in the last printed digit

CHECKS = []   # (passed, section, description, printed, computed)
SECTION = [""]


def section(name):
    SECTION[0] = name


def _close(a, b, tol):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(b, (int, float, np.integer, np.floating)):
        return abs(float(a) - float(b)) <= tol + 1e-12
    return a == b


def _show(x):
    if isinstance(x, (list, tuple)):
        return "(" + ", ".join(_show(v) for v in x) + ")"
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.6g}"
    return str(x)


def check(description, printed, computed, tol=0.0):
    CHECKS.append((_close(printed, computed, tol), SECTION[0], description, _show(printed), _show(computed)))


def read(path, exact=False):
    """exact=True parses every float correctly rounded, as the in-memory values were."""
    return pd.read_csv(path, float_precision="round_trip" if exact else None)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------- data
def partitions():
    names = {"target_train": "sst2_target_train.csv", "model_validation": "sst2_model_validation.csv",
             "attack_calibration_nonmember": "sst2_attack_calibration_nonmembers.csv",
             "attack_test_nonmember": "sst2_attack_test_nonmembers.csv",
             "final_utility_test": "sst2_final_utility_test.csv"}
    return {k: read(SPLITS / v) for k, v in names.items()}


def lr_scores(c, stage, exact=False):
    return read(LR / "record_outputs" / f"sst2_lr_{C_TAGS[c]}_seed42_attack_{stage}_scores.csv", exact)


def db_scores(e, stage, exact=False):
    folder = "attack_calibration_seed42" if stage == "calibration" else "attack_test_seed42"
    return read(DB / folder / f"sst2_distilbert_e{e}_fp16_seed42_attack_{stage}_scores.csv", exact)


def class_counts(frame):
    counts = frame["label"].value_counts()
    return (int(counts.get(0, 0)), int(counts.get(1, 0)))


def attack_summary(calibration, test, score_column, seed, iterations, bootstrap):
    """Recompute the held-out quantities for one model and one score."""
    selected = attack_metrics.select_threshold_by_max_advantage(calibration["membership_label"], calibration[score_column])
    y, s = test["membership_label"].to_numpy(), test[score_column].to_numpy()
    predicted = (s >= selected["threshold"]).astype(int)
    tpr = float(predicted[y == 1].mean())
    fpr = float(predicted[y == 0].mean())
    out = {
        "threshold": selected["threshold"],
        "test_auc": float(roc_auc_score(y, s)),
        "accuracy": float(accuracy_score(y, predicted)),
        "advantage": tpr - fpr,
        "tpr_1pct": attack_metrics.calculate_tpr_at_fpr(y, s, 0.01)["realized_tpr"],
        "tpr_01pct": attack_metrics.calculate_tpr_at_fpr(y, s, 0.001)["realized_tpr"],
        "top_1pct": attack_metrics.calculate_precision_at_top_fraction(y, s, 0.01)["precision"],
        "top_5pct": attack_metrics.calculate_precision_at_top_fraction(y, s, 0.05)["precision"],
        "max_fp_1pct": attack_metrics.calculate_tpr_at_fpr(y, s, 0.01)["maximum_allowed_false_positives"],
        "max_fp_01pct": attack_metrics.calculate_tpr_at_fpr(y, s, 0.001)["maximum_allowed_false_positives"],
        "minimum_nonzero_fpr": attack_metrics.calculate_tpr_at_fpr(y, s, 0.01)["minimum_nonzero_fpr"],
        "n_cal": len(calibration), "n_test": len(test),
    }
    if bootstrap:
        ci = attack_metrics.bootstrap_auc_confidence_interval(y, s, bootstrap_iterations=iterations,
                                                               confidence_level=0.95, random_seed=seed)
        out["ci"] = (ci["bootstrap_auc_lower"], ci["bootstrap_auc_upper"])
    return out


def old_procedure(test, score_column):
    """The earlier rule: ROC on the test labels, first argmax of TPR - FPR, evaluated on the same records."""
    y, s = test["membership_label"].to_numpy(), test[score_column].to_numpy()
    fpr, tpr, thresholds = roc_curve(y, s)
    best = int(np.argmax(tpr - fpr))
    predicted = (s >= thresholds[best]).astype(int)
    return {"accuracy": float(accuracy_score(y, predicted)),
            "advantage": float(predicted[y == 1].mean() - predicted[y == 0].mean())}


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Recompute every number printed in the paper.")
    ap.add_argument("--with-sst2-text", action="store_true",
                    help="rebuild the text-free files from SST-2 in memory and check their original SHA-256")
    ap.add_argument("--parquet-dir", type=Path, default=None, help="local copies of the SST-2 parquet files")
    ap.add_argument("--fast", action="store_true", help="skip the bootstrap reruns (about a minute)")
    args = ap.parse_args()
    bootstrap = not args.fast
    started = time.time()

    # ======================================================== III-B: partitions (Table I)
    section("Table I and Section III-B")
    parts = partitions()
    cal_members = read(SPLITS / "sst2_attack_calibration_members.csv")
    test_members = read(SPLITS / "sst2_attack_test_members.csv")
    cal_manifest = read(SPLITS / "sst2_attack_calibration_manifest.csv")
    test_manifest = read(SPLITS / "sst2_attack_test_manifest.csv")
    official_train = read(SOURCE / "sst2_official_train_manifest.csv")
    official_val = read(SOURCE / "sst2_official_validation_manifest.csv")
    check("Table I: target training records", 52349, len(parts["target_train"]))
    check("Table I: model validation records", 5000, len(parts["model_validation"]))
    check("Table I: final utility test records", 872, len(parts["final_utility_test"]))
    check("Table I: calibration members", 5000, len(cal_members))
    check("Table I: calibration nonmembers", 5000, len(parts["attack_calibration_nonmember"]))
    check("Table I: test members", 5000, len(test_members))
    check("Table I: test nonmembers", 5000, len(parts["attack_test_nonmember"]))
    check("official training split = 52,349 + 3 x 5,000 records", 67349, len(official_train))
    check("official validation split (872 records) is the final utility test",
          (872, True), (len(official_val), set(official_val["record_id"]) == set(parts["final_utility_test"]["record_id"])))
    internal = ["target_train", "model_validation", "attack_calibration_nonmember", "attack_test_nonmember"]
    check("target training, model validation, and both nonmember pools come from the official training split",
          True, all(set(parts[k]["source_split"]) == {"train"} for k in internal)
          and sum(len(parts[k]) for k in internal) == len(official_train)
          and set().union(*(set(parts[k]["record_id"]) for k in internal)) == set(official_train["record_id"]))
    check("both member pools are drawn from target training and are disjoint", True,
          set(cal_members["record_id"]) <= set(parts["target_train"]["record_id"])
          and set(test_members["record_id"]) <= set(parts["target_train"]["record_id"])
          and not set(cal_members["record_id"]) & set(test_members["record_id"]))
    for stage, manifest in (("calibration", cal_manifest), ("test", test_manifest)):
        counts = manifest["membership_label"].value_counts()
        check(f"{stage} attack stage: 5,000 members and 5,000 nonmembers", (5000, 5000),
              (int(counts.get(1, 0)), int(counts.get(0, 0))))
    for name, frame in (("calibration members", cal_members), ("calibration nonmembers", parts["attack_calibration_nonmember"]),
                        ("test members", test_members), ("test nonmembers", parts["attack_test_nonmember"])):
        check(f"{name}: 2,211 negative and 2,789 positive", (2211, 2789), class_counts(frame))
    keys = list(parts)
    disjoint_ids = all(not set(parts[a]["record_id"]) & set(parts[b]["record_id"]) for i, a in enumerate(keys) for b in keys[i + 1:])
    disjoint_text = all(not set(parts[a]["text_sha256"]) & set(parts[b]["text_sha256"]) for i, a in enumerate(keys) for b in keys[i + 1:])
    check("the five primary partitions are record-disjoint", True, disjoint_ids)
    check("the five primary partitions are normalized-text-disjoint", True, disjoint_text)
    check("calibration and test attack stages are record- and normalized-text-disjoint", True,
          not set(cal_manifest["record_id"]) & set(test_manifest["record_id"])
          and not set(cal_manifest["text_sha256"]) & set(test_manifest["text_sha256"]))
    check("no normalized text occurs on both membership sides of a stage", True,
          all(not set(m.loc[m.membership_label == 1, "text_sha256"]) & set(m.loc[m.membership_label == 0, "text_sha256"])
              for m in (cal_manifest, test_manifest)))
    groups = read(SOURCE / "sst2_conflicting_label_groups.csv")
    member_hashes = set(cal_members["text_sha256"]) | set(test_members["text_sha256"])
    check("five normalized-text groups with conflicting labels", 5, len(groups))
    check("conflicting-label groups are in target training and in no member pool", True,
          set(groups["text_sha256"]) <= set(parts["target_train"]["text_sha256"])
          and not set(groups["text_sha256"]) & member_hashes)
    report = read(SPLITS / "sst2_split_validation_report.csv")
    check("thirty-nine automated split checks, all passed", (39, True), (len(report), bool(report["passed"].all())))

    # ======================================================== III-C: target models
    section("Section III-C")
    lr_config = load_json(LR / "sst2_lr_experiment_config.json")
    tfidf = load_json(LR / "sst2_tfidf_metadata.json")
    settings = lr_config["tfidf_settings"]
    check("TF-IDF: lowercase, English stop words, unigrams and bigrams, min df 2, 20,000 features",
          (True, "english", [1, 2], 2, 20000),
          (settings["lowercase"], settings["stop_words"], settings["ngram_range"], settings["min_df"], settings["max_features"]))
    check("TF-IDF fitted only on target training (52,349 records), vocabulary 20,000",
          ("target_train", 52349, 20000), (tfidf["fitted_on_dataset_role"], tfidf["fitted_record_count"], tfidf["vocabulary_size"]))
    check("the same vectorizer is used for every split (20,000 columns each)", True,
          all(shape[1] == 20000 for shape in tfidf["matrix_shapes"].values()))
    lrs = lr_config["logistic_regression_settings"]
    check("Logistic Regression: liblinear, at most 1,000 iterations, seed 42", ("liblinear", 1000, 42),
          (lrs["solver"], lrs["max_iter"], lrs["random_state"]))
    check("Logistic Regression C values", [0.1, 0.3, 1.0, 10.0], lr_config["c_values"])
    statuses = {e: load_json(DB / "runs" / f"sst2_distilbert_e{e}_fp16_seed42" / "run_status.json") for e in EPOCHS}
    for e, st in statuses.items():
        cfg = st["configuration"]
        check(f"DistilBERT {e} ep.: distilbert-base-uncased at the pinned revision",
              ("distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"),
              (cfg["model_name"], st["model"]["resolved_commit_hash"]))
        check(f"DistilBERT {e} ep.: max length 128, fixed padding, truncation, global batch 16",
              (128, "max_length", True, 16), (cfg["max_length"], cfg["tokenizer_padding"], cfg["tokenizer_truncation"], cfg["global_train_batch_size"]))
        check(f"DistilBERT {e} ep.: AdamW, learning rate 2e-5, weight decay 0.01",
              (True, 2e-5, 0.01), (cfg["optimizer_name"].startswith("torch.optim.AdamW"), cfg["learning_rate"], cfg["weight_decay"]))
        check(f"DistilBERT {e} ep.: linear schedule, no warmup, clipping 1.0, FP16, seed 42",
              ("linear", 0, 1.0, "fp16", 42), (cfg["scheduler_name"], cfg["warmup_steps"], cfg["max_gradient_norm"], st["precision"], cfg["seed"]))
        check(f"DistilBERT {e} ep.: trained for {e} epoch(s), final-epoch model", (e, "final_epoch_model"),
              (st["training"]["epochs_completed"], st["training"]["final_model_selection_policy"]))
        devices = [d["device_name"] for d in st["environment"]["cuda"]["devices"]]
        check(f"DistilBERT {e} ep.: one Windows process, DataParallel over two RTX A2000 12GB GPUs",
              (True, "Single-process two-GPU torch.nn.DataParallel", ["NVIDIA RTX A2000 12GB"] * 2, [0, 1]),
              (st["environment"]["platform"].startswith("Windows"), cfg["training_strategy"], devices, st["training"]["all_training_device_markers"]))
    utility_summary = read(DB / "final_utility_seed42" / "sst2_distilbert_final_utility_summary_seed42.csv")
    calibration_summary = read(DB / "attack_calibration_seed42" / "sst2_distilbert_attack_calibration_summary_seed42.csv")
    check("device markers: both GPUs processed records in final-utility and calibration scoring", True,
          bool(utility_summary["both_gpus_used"].all()) and bool(calibration_summary["both_gpus_used"].all()))
    plan = load_json(DB / "model_validation_comparison" / "sst2_distilbert_frozen_evaluation_plan_seed42.json")
    step5 = load_json(DB / "model_validation_comparison" / "sst2_distilbert_step5_manifest.json")
    utility_record = (DB / "final_utility_seed42" / "sst2_distilbert_final_utility_evaluation_record.json").read_text(encoding="utf-8")
    check("the three epoch configurations were frozen on model validation before final utility",
          (True, [1, 2, 3], "model_validation_only"),
          (step5["bundle_sha256"] in utility_record, plan["frozen_epoch_configurations"], plan["decision_basis"]))

    # ======================================================== III-D: attack scores (Eqs. 1-4)
    section("Section III-D")
    lr_refs = read(LR / "sst2_lr_class_conditional_references.csv")
    db_refs = read(DB / "attack_calibration_seed42" / "sst2_distilbert_class_conditional_references_seed42.csv")
    worst = 0.0
    floor_ok = True
    frames = [(lr_scores(c, st), lr_refs[lr_refs.c_value == c]) for c in C_VALUES for st in ("calibration", "test")]
    frames += [(db_scores(e, st), db_refs[db_refs.epochs == e]) for e in EPOCHS for st in ("calibration", "test")]
    for frame, ref in frames:
        ref = ref.set_index("class_label")
        floor_ok &= bool(np.allclose(ref["applied_loss_scale"], np.maximum(ref["reference_loss_standard_deviation"], 1e-8), rtol=0, atol=0))
        p = frame[["prob_class_0", "prob_class_1"]].to_numpy()
        y = frame["label"].to_numpy()
        loss = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))
        mu = ref.loc[y, "reference_loss_mean"].to_numpy()
        scale = ref.loc[y, "applied_loss_scale"].to_numpy()
        for got, want in ((loss, frame["per_example_loss"]), (-frame["per_example_loss"], frame["score_loss"]),
                          (p.max(axis=1), frame["score_max_confidence"]),
                          ((mu - frame["per_example_loss"]) / scale, frame["score_class_conditional_loss"])):
            worst = max(worst, float(np.max(np.abs(np.asarray(got) - np.asarray(want)))))
    check("Eqs. 1-4 reproduce the stored scores of all 14 score files (max abs difference below 1e-9)", True, worst < 1e-9)
    check("Eq. 4: class scale is max(sigma_y, 1e-8), fitted on calibration nonmembers only", (True, True),
          (floor_ok, set(lr_refs["reference_membership_label"]) == {0} and set(db_refs["reference_membership_label"]) == {0}
           and set(db_refs["reference_source"]) == {"attack_calibration_nonmembers_only"}))

    # ======================================================== LR privacy, recomputed
    section("Table III and Section IV-B")
    lr_metrics = read(LR / "sst2_lr_attack_privacy_metrics.csv")
    lr_out = {}
    for c in C_VALUES:
        cal, test = lr_scores(c, "calibration"), lr_scores(c, "test")
        for attack, column in PRIMARY.items():
            row = lr_metrics[(lr_metrics.c_value == c) & (lr_metrics.attack_name == attack)].iloc[0]
            got = attack_summary(cal, test, column, int(row.bootstrap_seed), int(row.bootstrap_iterations), bootstrap)
            lr_out[(c, attack)] = got
            stored = (row.calibration_selected_threshold, row.test_auc, row.test_accuracy_at_calibrated_threshold,
                      row.test_advantage_at_calibrated_threshold, row.test_tpr_at_1pct_fpr, row.test_tpr_at_0_1pct_fpr,
                      row.test_precision_at_top_1pct, row.test_precision_at_top_5pct)
            recomputed = (got["threshold"], got["test_auc"], got["accuracy"], got["advantage"], got["tpr_1pct"],
                          got["tpr_01pct"], got["top_1pct"], got["top_5pct"])
            check(f"LR C={c:g} {attack}: recomputed threshold, AUC, accuracy, advantage, TPR@1%, TPR@0.1%, top-1%, top-5% equal the stored metrics",
                  stored, recomputed, 1e-12)
            if bootstrap:
                check(f"LR C={c:g} {attack}: bootstrap interval rerun ({int(row.bootstrap_iterations)} iterations, seed {int(row.bootstrap_seed)})",
                      (row.bootstrap_auc_lower, row.bootstrap_auc_upper), got["ci"], 1e-12)
    check("LR: 1,000 bootstrap iterations for every model-attack combination", {1000}, set(lr_metrics.loc[lr_metrics.attack_name.isin(list(PRIMARY)), "bootstrap_iterations"]))
    table3 = {0.1: (.5106, .4989, .5214, .0318, .0112, .0026), 0.3: (.5155, .5040, .5265, .0392, .0098, .0014),
              1.0: (.5212, .5110, .5318, .0448, .0092, .0018), 10.0: (.5309, .5194, .5428, .0584, .0074, .0016)}
    for c, printed in table3.items():
        row = lr_metrics[(lr_metrics.c_value == c) & (lr_metrics.attack_name == "class_conditional_loss")].iloc[0]
        strongest = max(PRIMARY, key=lambda a: lr_out[(c, a)]["test_auc"])
        check(f"Table III C={c:g}: class-conditional loss is the strongest score", "class_conditional_loss", strongest)
        check(f"Table III C={c:g}: AUC [95% CI], Adv., TPR@1%, TPR@0.1%", printed,
              (row.test_auc, row.bootstrap_auc_lower, row.bootstrap_auc_upper, row.test_advantage_at_calibrated_threshold,
               row.test_tpr_at_1pct_fpr, row.test_tpr_at_0_1pct_fpr), D4)
    cc = [lr_out[(c, "class_conditional_loss")] for c in C_VALUES]
    gl = [lr_out[(c, "global_loss")] for c in C_VALUES]
    mc = [lr_out[(c, "maximum_confidence")] for c in C_VALUES]
    cc_rows = [lr_metrics[(lr_metrics.c_value == c) & (lr_metrics.attack_name == "class_conditional_loss")].iloc[0] for c in C_VALUES]
    check("held-out class-conditional AUC rises from 0.5106 (C=0.1) to 0.5309 (C=10), increasing in C",
          (.5106, .5309, True), (cc[0]["test_auc"], cc[-1]["test_auc"], all(a["test_auc"] < b["test_auc"] for a, b in zip(cc, cc[1:]))), D4)
    check("the 95% interval includes 0.5 at C=0.1 and lies above 0.5 for C >= 0.3", (True, True),
          (cc_rows[0].bootstrap_auc_lower <= 0.5 <= cc_rows[0].bootstrap_auc_upper, all(r.bootstrap_auc_lower > 0.5 for r in cc_rows[1:])))
    check("global loss follows a similar but weaker trend (increasing in C, below class-conditional)", (True, True),
          (all(a["test_auc"] < b["test_auc"] for a, b in zip(gl, gl[1:])), all(g["test_auc"] < k["test_auc"] for g, k in zip(gl, cc))))
    check("maximum confidence reaches 0.5154 at C=10", .5154, mc[-1]["test_auc"], D4)
    check("calibrated-threshold advantage rises with C, from 0.0318 to 0.0584", (.0318, .0584, True),
          (cc[0]["advantage"], cc[-1]["advantage"], all(a["advantage"] < b["advantage"] for a, b in zip(cc, cc[1:]))), D4)
    all_tpr = [v["tpr_1pct"] for v in lr_out.values()]
    check("all 12 LR model-attack combinations: TPR at 1% FPR ranges from 0.0074 to 0.0134", (12, .0074, .0134),
          (len(all_tpr), min(all_tpr), max(all_tpr)), D4)
    check("class-conditional TPR at 1% FPR falls from 0.0112 (C=0.1) to 0.0074 (C=10)", (.0112, .0074),
          (cc[0]["tpr_1pct"], cc[-1]["tpr_1pct"]), D4)
    check("class-conditional TPR at 0.1% FPR stays between 0.0014 and 0.0026", (.0014, .0026),
          (min(v["tpr_01pct"] for v in cc), max(v["tpr_01pct"] for v in cc)), D4)
    check("class-conditional top-1% precision as C increases: 0.54, 0.49, 0.47, 0.43", (.54, .49, .47, .43),
          tuple(v["top_1pct"] for v in cc), D2)
    check("C=10 has the largest AUC but the lowest class-conditional TPR at 1% FPR and top-1% precision", (True, True),
          (cc[-1]["tpr_1pct"] == min(v["tpr_1pct"] for v in cc), cc[-1]["top_1pct"] == min(v["top_1pct"] for v in cc)))
    check("1% FPR allows at most 50 false positives and 0.1% FPR at most five among 5,000 test nonmembers",
          (50, 5), (cc[0]["max_fp_1pct"], cc[0]["max_fp_01pct"]))
    check("10,000 calibration and 10,000 test records per model and score", True,
          all(v["n_cal"] == 10000 and v["n_test"] == 10000 for v in lr_out.values()))
    check("one false positive corresponds to FPR 0.0002", .0002, cc[0]["minimum_nonzero_fpr"], 1e-12)

    # ======================================================== LR utility (Table II)
    section("Table II and Section IV-A")
    util = read(LR / "sst2_lr_utility_summary.csv").set_index("c_value")
    table2 = {0.1: (.8198, .8110, .7546, .7471, .0105), 0.3: (.8542, .8505, .7821, .7791, .0233),
              1.0: (.8708, .8682, .7901, .7879, .0435), 10.0: (.8844, .8824, .7878, .7867, .0978)}
    for c, printed in table2.items():
        r = util.loc[c]
        check(f"Table II C={c:g}: Val. Acc., Val. F1, Test Acc., Test F1, Loss gap", printed,
              (r.validation_accuracy, r.validation_macro_f1, r.final_test_accuracy, r.final_test_macro_f1, r.validation_train_loss_gap), D4)
    check("validation macro F1 rises from 0.8110 (C=0.1) to 0.8824 (C=10)", (.8110, .8824),
          (util.loc[0.1].validation_macro_f1, util.loc[10.0].validation_macro_f1), D4)
    check("final-test macro F1 peaks at 0.7879 for C=1 and declines slightly at C=10", (.7879, 1.0, True),
          (util.final_test_macro_f1.max(), float(util.final_test_macro_f1.idxmax()), util.loc[10.0].final_test_macro_f1 < util.loc[1.0].final_test_macro_f1), D4)
    check("train-validation accuracy gap grows from 0.0252 to 0.0528", (.0252, .0528),
          (util.loc[0.1].train_validation_accuracy_gap, util.loc[10.0].train_validation_accuracy_gap), D4)
    check("validation-minus-train loss gap grows from 0.0105 to 0.0978", (.0105, .0978),
          (util.loc[0.1].validation_train_loss_gap, util.loc[10.0].validation_train_loss_gap), D4)
    check("validation utility favors C=10", 10.0, float(util.validation_macro_f1.idxmax()))

    # ======================================================== DistilBERT validation and utility (Table IV)
    section("Table IV and Section IV-D")
    val = {}
    for e in EPOCHS:
        out = read(DB / "runs" / f"sst2_distilbert_e{e}_fp16_seed42" / "model_validation_record_outputs.csv")
        val[e] = (accuracy_score(out.label, out.prediction), f1_score(out.label, out.prediction, average="macro"), float(out.loss.mean()), len(out))
    comparison = read(DB / "model_validation_comparison" / "sst2_distilbert_validation_comparison_seed42.csv").set_index("epochs")
    for e in EPOCHS:
        check(f"DistilBERT {e} ep.: validation accuracy, macro F1, and loss recomputed from 5,000 record outputs",
              (comparison.loc[e].validation_accuracy, comparison.loc[e].validation_macro_f1, comparison.loc[e].validation_loss, 5000),
              val[e], 1e-6)
    check("three epochs: highest validation accuracy (0.9460) and macro F1 (0.9453)", (3, .9460, 3, .9453),
          (max(val, key=lambda e: val[e][0]), max(v[0] for v in val.values()), max(val, key=lambda e: val[e][1]), max(v[1] for v in val.values())), D4)
    check("one epoch: lowest validation cross-entropy loss (0.1918)", (1, .1918),
          (min(val, key=lambda e: val[e][2]), min(v[2] for v in val.values())), D4)
    table4 = {1: (.9071, .9071, .2718, .1223, .1838, .0615), 2: (.9106, .9105, .3618, .0678, .1843, .1165),
              3: (.9060, .9058, .4383, .0409, .2148, .1739)}
    us = utility_summary.set_index("epochs")
    cs = calibration_summary.set_index("epochs")
    test_util = {}
    for e, printed in table4.items():
        out = read(DB / "final_utility_seed42" / f"sst2_distilbert_e{e}_fp16_seed42_final_utility_record_outputs.csv")
        test_util[e] = (accuracy_score(out.label, out.prediction), f1_score(out.label, out.prediction, average="macro"), float(out.loss.mean()))
        cal = db_scores(e, "calibration")
        member_loss = float(cal.loc[cal.membership_label == 1, "per_example_loss"].mean())
        nonmember_loss = float(cal.loc[cal.membership_label == 0, "per_example_loss"].mean())
        check(f"DistilBERT {e} ep.: final utility recomputed from the 872 record outputs equals the stored summary",
              (us.loc[e].accuracy, us.loc[e].macro_f1, us.loc[e].cross_entropy_loss, 872), (*test_util[e], len(out)), 1e-6)
        check(f"DistilBERT {e} ep.: calibration member and nonmember mean loss equal the stored summary",
              (cs.loc[e].member_mean_loss, cs.loc[e].nonmember_mean_loss), (member_loss, nonmember_loss), 1e-9)
        check(f"Table IV {e} ep.: Test Acc., Test F1, Test CE, Mem. loss, Nonmem. loss, Gap", printed,
              (*test_util[e], member_loss, nonmember_loss, nonmember_loss - member_loss), D4)
    check("two epochs: highest final-test accuracy (0.9106) and macro F1 (0.9105)", (2, .9106, .9105),
          (max(test_util, key=lambda e: test_util[e][0]), test_util[2][0], test_util[2][1]), D4)
    check("one epoch: lowest final-test cross-entropy (0.2718); three epochs: 0.4383", (1, .2718, .4383),
          (min(test_util, key=lambda e: test_util[e][2]), test_util[1][2], test_util[3][2]), D4)

    # ======================================================== DistilBERT privacy (Table V)
    section("Table V and Section IV-D")
    db_metrics = read(DB / "attack_test_seed42" / "sst2_distilbert_attack_test_metrics_seed42.csv")
    db_primary = read(DB / "attack_test_seed42" / "sst2_distilbert_attack_test_primary_summary_seed42.csv")
    thresholds = read(DB / "attack_calibration_analysis_seed42" / "sst2_distilbert_selected_attack_thresholds_seed42.csv")
    db_out = {}
    for e in EPOCHS:
        cal, test = db_scores(e, "calibration"), db_scores(e, "test", exact=True)
        for attack, column in PRIMARY.items():
            m = db_metrics[(db_metrics.epochs == e) & (db_metrics.attack_name == attack)].iloc[0]
            p = db_primary[(db_primary.epochs == e) & (db_primary.attack_name == attack)].iloc[0]
            t = thresholds[(thresholds.epochs == e) & (thresholds.attack_name == attack)
                           & (thresholds.threshold_policy == "maximum_calibration_advantage")].iloc[0]
            got = attack_summary(cal, test, column, int(m.bootstrap_seed), int(m.bootstrap_iterations), bootstrap)
            db_out[(e, attack)] = got
            check(f"DistilBERT {e} ep. {attack}: recomputed calibration threshold equals the frozen threshold",
                  t.selected_threshold, got["threshold"], 0.0)
            check(f"DistilBERT {e} ep. {attack}: recomputed AUC, accuracy, advantage, TPR@1%, TPR@0.1%, top-1%, top-5% equal the stored metrics",
                  (m.test_auc, p.test_accuracy_at_calibrated_max_advantage_threshold, p.test_advantage_at_calibrated_max_advantage_threshold,
                   m.test_roc_tpr_at_1pct_fpr, m.test_roc_tpr_at_0_1pct_fpr, m.precision_at_top_1pct, m.precision_at_top_5pct),
                  (got["test_auc"], got["accuracy"], got["advantage"], got["tpr_1pct"], got["tpr_01pct"], got["top_1pct"], got["top_5pct"]), 1e-12)
            if bootstrap:
                check(f"DistilBERT {e} ep. {attack}: bootstrap interval rerun ({int(m.bootstrap_iterations)} iterations, seed {int(m.bootstrap_seed)})",
                      (m.bootstrap_auc_lower, m.bootstrap_auc_upper), got["ci"], 1e-12)
    check("DistilBERT: 2,000 bootstrap iterations", {2000}, set(db_metrics.loc[db_metrics.attack_name.isin(list(PRIMARY)), "bootstrap_iterations"]))
    status = load_json(DB / "attack_test_seed42" / "evaluation_status.json")
    check("all 36 frozen thresholds transferred unchanged; none selected on attack-test records", (True, False),
          (status["all_36_operating_thresholds_transferred_unchanged"], status["operating_thresholds_selected_on_attack_test"]))
    table5 = {1: ("class_conditional_loss", .5137, .5020, .5252, .0086, .0022),
              2: ("class_conditional_loss", .5218, .5108, .5329, .0092, .0006),
              3: ("global_loss", .5250, .5141, .5365, .0084, .0008)}
    for e, printed in table5.items():
        best = max(PRIMARY, key=lambda a: db_out[(e, a)]["test_auc"])
        m = db_metrics[(db_metrics.epochs == e) & (db_metrics.attack_name == best)].iloc[0]
        check(f"Table V {e} ep.: strongest score, AUC [95% CI], max TPR@1% and TPR@0.1% across primary attacks", printed,
              (best, m.test_auc, m.bootstrap_auc_lower, m.bootstrap_auc_upper,
               max(db_out[(e, a)]["tpr_1pct"] for a in PRIMARY), max(db_out[(e, a)]["tpr_01pct"] for a in PRIMARY)), D4)
    for e, (lo, hi) in {1: (.5119, .5137), 2: (.5163, .5218), 3: (.5203, .5250)}.items():
        aucs = [db_out[(e, a)]["test_auc"] for a in PRIMARY]
        check(f"DistilBERT {e} ep.: primary-attack AUC range", (lo, hi), (min(aucs), max(aucs)), D4)
    vals = list(db_out.values())
    check("DistilBERT primary attacks: AUC from 0.5119 to 0.5250", (.5119, .5250),
          (min(v["test_auc"] for v in vals), max(v["test_auc"] for v in vals)), D4)
    check("DistilBERT primary attacks: TPR at 1% FPR never exceeds 0.0092; at 0.1% never exceeds 0.0022", (.0092, .0022),
          (max(v["tpr_1pct"] for v in vals), max(v["tpr_01pct"] for v in vals)), D4)
    check("DistilBERT primary attacks: top-1% precision from 0.43 to 0.49", (.43, .49),
          (min(v["top_1pct"] for v in vals), max(v["top_1pct"] for v in vals)), D2)
    check("DistilBERT primary attacks: top-5% precision from 0.492 to 0.522", (.492, .522),
          (min(v["top_5pct"] for v in vals), max(v["top_5pct"] for v in vals)), D3)
    strongest = {e: max(db_out[(e, a)]["test_auc"] for a in PRIMARY) for e in EPOCHS}
    check("strongest primary AUC rises from 0.5137 (1 ep.) to 0.5250 (3 ep.)", (.5137, .5250), (strongest[1], strongest[3]), D4)
    check("two epochs keep the best final-test macro F1 (0.9105)", (2, .9105),
          (max(test_util, key=lambda e: test_util[e][1]), test_util[2][1]), D4)

    # ======================================================== threshold sensitivity (Table VII, Fig. 4)
    section("Table VII, Fig. 4, and Section V-B")
    stored_all = read(THRESH / "reviewer1_threshold_selection_comparison_all_primary.csv")
    lr_transfer = read(LR / "sst2_lr_attack_threshold_transfer.csv")
    db_transfer = read(DB / "attack_test_seed42" / "sst2_distilbert_transferred_threshold_metrics_seed42.csv")
    rows = []
    for c in C_VALUES:
        test = lr_scores(c, "test", exact=True)
        for attack, column in PRIMARY.items():
            corr = lr_transfer[(lr_transfer.c_value == c) & (lr_transfer.attack_name == attack)].iloc[0]
            old = old_procedure(test, column)
            rows.append(("Logistic Regression", c, attack, corr.test_accuracy, old["accuracy"], corr.test_advantage, old["advantage"], lr_out[(c, attack)]))
    for e in EPOCHS:
        test = db_scores(e, "test", exact=True)
        for attack, column in PRIMARY.items():
            corr = db_transfer[(db_transfer.epochs == e) & (db_transfer.attack_name == attack)
                               & (db_transfer.threshold_policy == "maximum_calibration_advantage")].iloc[0]
            old = old_procedure(test, column)
            rows.append(("DistilBERT", e, attack, corr.test_accuracy, old["accuracy"], corr.test_advantage, old["advantage"], db_out[(e, attack)]))
    check("21 primary model-attack comparisons", 21, len(rows))
    consistent = True
    for family, setting, attack, ca, oa, cv, ov, rec in rows:
        consistent &= abs(ca - rec["accuracy"]) < 1e-12 and abs(cv - rec["advantage"]) < 1e-12
        key = stored_all[(stored_all.model_family == family) & (stored_all.attack_name == attack)
                         & (stored_all.configuration_order == (C_VALUES.index(setting) + 1 if family == "Logistic Regression" else setting))]
        if len(key) != 1:
            consistent = False
            continue
        stored = key.iloc[0]
        consistent &= (abs(stored.old_test_advantage - ov) < 1e-12 and abs(stored.corrected_test_advantage - cv) < 1e-12
                       and abs(stored.old_test_accuracy - oa) < 1e-12 and abs(stored.corrected_test_accuracy - ca) < 1e-12)
    check("old and corrected operating points recomputed from the saved scores equal the stored comparison", True, consistent)
    deltas_adv = [r[6] - r[5] for r in rows]
    deltas_acc = [r[4] - r[3] for r in rows]
    check("old minus corrected advantage over the 21 comparisons: 0.0008 to 0.0120", (.0008, .0120),
          (min(deltas_adv), max(deltas_adv)), D4)
    check("old minus corrected accuracy over the 21 comparisons: 0.0004 to 0.0060", (.0004, .0060),
          (min(deltas_acc), max(deltas_acc)), D4)
    check("the old procedure raises advantage in all 21 comparisons", 21, sum(d > 0 for d in deltas_adv))
    check("Fig. 4: every increase is positive and at most 1.2 percentage points", True,
          all(0 < 100 * d <= 1.2 + 0.005 for d in deltas_adv))
    check("ROC-AUC is unchanged between the two procedures (same score vectors)", 0.0,
          float(stored_all["roc_auc_delta_due_to_threshold_selection"].abs().max()))
    table7 = [("DistilBERT", 1, (.5166, .5172, .0332, .0344, .0012)), ("DistilBERT", 2, (.5214, .5253, .0428, .0506, .0078)),
              ("DistilBERT", 3, (.5266, .5284, .0532, .0568, .0036)), ("Logistic Regression", 0.1, (.5125, .5146, .0250, .0292, .0042)),
              ("Logistic Regression", 0.3, (.5153, .5195, .0306, .0390, .0084)), ("Logistic Regression", 1.0, (.5240, .5255, .0480, .0510, .0030)),
              ("Logistic Regression", 10.0, (.5340, .5351, .0680, .0702, .0022))]
    gl_rows = {(r[0], r[1]): r for r in rows if r[2] == "global_loss"}
    for family, setting, printed in table7:
        r = gl_rows[(family, setting)]
        label = f"{setting} ep." if family == "DistilBERT" else f"C={setting:g}"
        check(f"Table VII {family} {label}: Corr. Acc., Old Acc., Corr. Adv., Old Adv., Delta Adv.", printed,
              (r[3], r[4], r[5], r[6], r[6] - r[5]), D4)
    gl_delta = [r[6] - r[5] for r in gl_rows.values()]
    check("global loss: the old procedure raises advantage by 0.0012 to 0.0084", (.0012, .0084), (min(gl_delta), max(gl_delta)), D4)
    validation = read(THRESH / "reviewer1_threshold_selection_validation.csv")
    provenance = load_json(THRESH / "reviewer1_threshold_selection_provenance.json")
    v = provenance["validation"]
    check("sensitivity validation: 21 primary and 7 global-loss comparisons, all checks passed",
          (21, 7, True), (provenance["row_counts"]["all_primary_comparisons"], provenance["row_counts"]["global_loss_comparisons"], bool(validation["passed"].all())))
    check("sensitivity validation: protected input hashes unchanged, no model or score recomputation", (True, True),
          (v["all_protected_input_hashes_unchanged"], v["no_models_or_scores_recomputed"]))

    # ======================================================== Section V-C and the summary claims
    section("Abstract, Sections V-C and VII")
    check("strongest LR AUC 0.5309; strongest DistilBERT primary AUC 0.5250", (.5309, .5250),
          (max(v["test_auc"] for v in lr_out.values()), max(v["test_auc"] for v in db_out.values())), D4)
    check("best TPR at 1% FPR: LR 1.34%, DistilBERT 0.92% (stated in percent)", (1.34, 0.92),
          (100 * max(all_tpr), 100 * max(v["tpr_1pct"] for v in db_out.values())), 0.005)
    check("LR strongest held-out AUC from 0.5106 to 0.5309; TPR at 1% FPR between 0.0074 and 0.0134",
          (.5106, .5309, .0074, .0134),
          (min(max(lr_out[(c, a)]["test_auc"] for a in PRIMARY) for c in C_VALUES),
           max(max(lr_out[(c, a)]["test_auc"] for a in PRIMARY) for c in C_VALUES), min(all_tpr), max(all_tpr)), D4)

    # ======================================================== III-F: bundle hashes
    section("Section III-F")
    text_free = {}
    with open(REPO / "data_splits" / "sst2_text_free_files.csv", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            text_free[row["path"]] = row
    rebuilt, rebuilt_bytes = {}, {}
    if args.with_sst2_text:
        import restore_sst2_text as restore
        sst2 = restore.load_sst2(args.parquet_dir)
        for entry in restore.read_manifest():
            data = (REPO / entry["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() == entry["text_free_sha256"]:
                data = restore.rebuild(entry, sst2, data)
            rebuilt[entry["path"]] = hashlib.sha256(data).hexdigest()
            rebuilt_bytes[entry["path"]] = data

    def file_checks(name, entries):
        """entries: (repository path, recorded sha256). Returns (direct, text_free_ok, restored_ok, text_free_count)."""
        direct = tf_ok = restored = tf_count = 0
        for path, recorded in entries:
            actual = sha256_file(REPO / path)
            if path in text_free:
                tf_count += 1
                tf_ok += actual in (text_free[path]["text_free_sha256"], recorded) and text_free[path]["original_sha256"] == recorded
                restored += rebuilt.get(path) == recorded or actual == recorded
            else:
                direct += actual == recorded
        return direct, tf_ok, restored, tf_count

    def named_bundle(inventory):
        with open(inventory, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        material = "\n".join(r["artifact_name"] + ":" + r["sha256"] for r in sorted(rows, key=lambda r: r["artifact_name"]))
        entries = [("/".join(r["relative_path"].split("\\")[1:]), r["sha256"]) for r in rows]
        return hashlib.sha256(material.encode("utf-8")).hexdigest(), entries

    def path_bundle(manifest_path):
        manifest = load_json(manifest_path)
        digest = hashlib.sha256()
        for f in manifest["files"]:
            digest.update(f["relative_path"].encode("utf-8") + b"\0" + f["sha256"].encode("ascii") + b"\n")
        base = manifest_path.parent.relative_to(REPO).as_posix()
        entries = [(f"{base}/" + "/".join(f["relative_path"].split("\\")), f["sha256"]) for f in manifest["files"]]
        return digest.hexdigest(), entries, manifest["bundle_sha256"]

    printed = [("corrected split bundle", "6029ce64", "8163796a9", 21, named_bundle(SPLITS / "sst2_split_file_checksums.csv")),
               ("final Logistic Regression bundle", "0222bbc9", "e1e6fca9", 37, named_bundle(LR / "sst2_lr_artifact_checksums.csv")),
               ("held-out DistilBERT privacy bundle", "f6d8447a", "307a408d", 8, path_bundle(DB / "attack_test_seed42" / "artifact_manifest.json")),
               ("threshold-selection sensitivity bundle", "b666f48a", "904125e5", 4, path_bundle(THRESH / "artifact_manifest.json"))]
    for label, head, tail, count, result in printed:
        digest, entries = result[0], result[1]
        check(f"{label}: SHA-256 recomputed from the released inventory matches the printed {head}...{tail}",
              (head, tail, count), (digest[:len(head)], digest[-len(tail):], len(entries)))
        if len(result) == 3:
            check(f"{label}: equals the bundle hash recorded in its manifest", result[2], digest)
        direct, tf_ok, restored, tf_count = file_checks(label, entries)
        check(f"{label}: files released byte for byte match their recorded SHA-256", count - tf_count, direct)
        if tf_count:
            check(f"{label}: text-free files match the release manifest and their recorded original SHA-256", tf_count, tf_ok)
            if args.with_sst2_text:
                check(f"{label}: text-free files rebuilt from SST-2 match their recorded SHA-256", tf_count, restored)
    split_meta = load_json(SPLITS / "sst2_split_checksum_metadata.json")
    lr_meta = load_json(LR / "sst2_lr_checksum_metadata.json")
    check("split and LR metadata record the same bundle hashes", (printed[0][4][0], printed[1][4][0]),
          (split_meta["bundle_sha256"], lr_meta["experiment_bundle_sha256"]))
    lr_report = read(LR / "sst2_lr_final_validation_report.csv")
    check("all 31 final Logistic Regression validation checks pass", (31, True),
          (len(lr_report), bool(lr_report["passed"].all()) and lr_meta["final_validation_check_count"] == 31))

    # ======================================================== every other manifest in the release
    section("Release inventory")
    other_manifests = sorted(DB.glob("runs/*/artifact_manifest.json")) + [
        DB / "model_validation_comparison" / "sst2_distilbert_step5_manifest.json",
        DB / "final_utility_seed42" / "artifact_manifest.json",
        DB / "attack_calibration_seed42" / "artifact_manifest.json",
        DB / "attack_calibration_analysis_seed42" / "artifact_manifest.json"]
    covered = set()
    for _, _, _, _, result in printed:
        covered |= {path for path, _ in result[1]}
    weights, not_released = [], []
    for manifest_path in other_manifests:
        digest, entries, recorded = path_bundle(manifest_path)
        weights += [(path, sha) for path, sha in entries if path.endswith("final_model/model.safetensors")]
        covered |= {path for path, _ in weights}
        entries = [(path, sha) for path, sha in entries if not path.endswith("final_model/model.safetensors")]
        present = [(path, sha) for path, sha in entries if (REPO / path).exists()]
        not_released += [path for path, _ in entries if not (REPO / path).exists()]
        covered |= {path for path, _ in entries}
        direct, tf_ok, restored, tf_count = file_checks(manifest_path.parent.name, present)
        label = manifest_path.relative_to(DB).as_posix()
        check(f"{label}: bundle hash recomputes from its file list, and the {len(present)} released files match",
              (recorded, len(present)), (digest, direct + tf_ok))
        if args.with_sst2_text and tf_count:
            check(f"{label}: text-free files rebuilt from SST-2 match their recorded SHA-256", tf_count, restored)
    check("the run manifests list 3 weight files (archived on Zenodo) and 6 checkpoints that are not in the repository",
          (3, 6, 6), (len(weights), len(not_released), sum("/checkpoints/" in path for path in not_released)))
    recovery = next(DB.glob("recovery_records/*.json"))
    plan_record = load_json(DB / "model_validation_comparison" / "sst2_distilbert_frozen_evaluation_plan_seed42.json")
    check("the recovery record is the one whose SHA-256 the frozen evaluation plan records",
          True, sha256_file(recovery) in json.dumps(plan_record))
    provenance = (THRESH / "reviewer1_threshold_selection_provenance.json").read_text(encoding="utf-8")
    check("the LR checksum metadata is the file whose SHA-256 the threshold-comparison provenance records",
          True, sha256_file(LR / "sst2_lr_checksum_metadata.json") in provenance)
    records = {"data_splits/README.md", "data_splits/sst2_text_free_files.csv",
               "data_splits/sst2_corrected_seed42/sst2_split_file_checksums.csv",
               "data_splits/sst2_corrected_seed42/sst2_split_checksum_metadata.json",
               "data_splits/sst2_corrected_seed42/sst2_split_validation_report.csv",
               "results/sst2_lr/sst2_lr_artifact_checksums.csv", "results/sst2_lr/sst2_lr_checksum_metadata.json",
               "results/sst2_distilbert/sst2_distilbert_environment.json", recovery.relative_to(REPO).as_posix()}
    records |= {p.relative_to(REPO).as_posix() for p in DB.glob("launch_records/*.json")}
    records |= {p.relative_to(REPO).as_posix() for p in other_manifests + [DB / "attack_test_seed42" / "artifact_manifest.json",
                                                                            THRESH / "artifact_manifest.json"]}
    released = {p.relative_to(REPO).as_posix() for folder in ("data_splits", "results")
                for p in (REPO / folder).rglob("*") if p.is_file()}
    unaccounted = sorted(released - covered - records)
    check("every file in data_splits/ and results/ is listed in an inventory or manifest, or is one of the run records",
          [], unaccounted)
    present_weights = [(path, sha) for path, sha in weights if (REPO / path).exists()]
    for path, recorded in present_weights:
        check(f"{path} (from Zenodo) matches the SHA-256 in its run manifest", recorded, sha256_file(REPO / path))
    if not present_weights:
        print("The DistilBERT weight files are not in the repository (they are archived on Zenodo); not checked.")

    # ======================================================== code and settings
    section("Code provenance and config.yaml")
    record = load_json(DB / "attack_test_seed42" / "sst2_distilbert_attack_test_evaluation_record.json")["frozen_inputs"]
    check("src/attack_scores.py and src/attack_metrics.py are the modules frozen for the DistilBERT evaluation",
          (record["attack_scores_module_sha256"], record["attack_metrics_module_sha256"]),
          (sha256_file(REPO / "src" / "attack_scores.py"), sha256_file(REPO / "src" / "attack_metrics.py")))
    for script, status_dir in (("evaluate_sst2_distilbert_final_utility.py", "final_utility_seed42"),
                               ("evaluate_sst2_distilbert_attack_calibration.py", "attack_calibration_seed42")):
        recorded = (DB / status_dir / "evaluation_status.json").read_text(encoding="utf-8")
        check(f"src/{script} is the script whose SHA-256 is recorded in {status_dir}/evaluation_status.json",
              True, sha256_file(REPO / "src" / script) in recorded)
    try:
        import yaml
    except ImportError:
        yaml = None
    if yaml is not None:
        cfg = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
        partition = load_json(SPLITS / "sst2_corrected_partition_config.json")
        members = load_json(SPLITS / "sst2_attack_member_selection_config.json")
        sp = cfg["splits"]
        check("config.yaml splits match the recorded partition and member-selection configurations",
              (partition["split_seed"], partition["attack_member_seed"], partition["model_validation_size"],
               partition["attack_calibration_nonmember_size"], partition["attack_test_nonmember_size"],
               members["calibration_member_count"], members["test_member_count"],
               [members["class_targets_per_member_pool"]["0"], members["class_targets_per_member_pool"]["1"]], partition["grouping_key"],
               partition["dataset_name"], partition["dataset_configuration"]),
              (sp["split_seed"], sp["attack_member_seed"], sp["model_validation_size"], sp["attack_calibration_nonmember_size"],
               sp["attack_test_nonmember_size"], sp["member_pool_size"], sp["member_pool_size"],
               [sp["class_counts_per_pool"]["negative"], sp["class_counts_per_pool"]["positive"]], sp["grouping_key"],
               cfg["dataset"]["name"], cfg["dataset"]["configuration"]))
        tf, lrc = cfg["tfidf"], cfg["logistic_regression"]
        check("config.yaml TF-IDF and Logistic Regression settings match the recorded experiment configuration",
              (settings["lowercase"], settings["stop_words"], settings["ngram_range"], settings["min_df"], settings["max_features"],
               lrs["solver"], lrs["max_iter"], lrs["random_state"], lr_config["c_values"], lr_config["bootstrap_iterations"],
               lr_config["attack_score_names"], lr_config["fpr_targets"], lr_config["top_risk_fractions"]),
              (tf["lowercase"], tf["stop_words"], tf["ngram_range"], tf["min_df"], tf["max_features"],
               lrc["solver"], lrc["max_iter"], lrc["random_state"], lrc["c_values"], lrc["bootstrap_iterations"],
               cfg["attacks"]["primary"], cfg["attacks"]["fpr_targets"], cfg["attacks"]["top_risk_fractions"]))
        db = cfg["distilbert"]
        for e, st in statuses.items():
            c = st["configuration"]
            check(f"config.yaml DistilBERT settings match the {e}-epoch run record",
                  (c["model_name"], c["model_revision"], c["max_length"], c["tokenizer_padding"], c["tokenizer_truncation"],
                   c["global_train_batch_size"], c["learning_rate"], c["weight_decay"], c["scheduler_name"], c["warmup_steps"],
                   c["max_gradient_norm"], st["precision"], c["seed"], c["selected_gpu_ids"], e in db["epochs"]),
                  (db["model_name"], db["model_revision"], db["max_length"], db["padding"], db["truncation"],
                   db["global_batch_size"], db["learning_rate"], db["weight_decay"], db["scheduler"], db["warmup_steps"],
                   db["max_gradient_norm"], db["precision"], db["seed"], db["gpus"], True))
        boot = load_json(DB / "attack_test_seed42" / "sst2_distilbert_attack_test_evaluation_record.json")["bootstrap"]
        check("config.yaml DistilBERT bootstrap settings match the evaluation record",
              (boot["iterations"], boot["random_seed"], boot["confidence_level"]),
              (db["bootstrap_iterations"], db["bootstrap_seed"], cfg["attacks"]["confidence_level"]))
        import attack_scores
        freeze = load_json(DB / "attack_calibration_analysis_seed42" / "sst2_distilbert_attack_protocol_freeze_seed42.json")
        roles = {role: [a["attack_name"] for a in freeze["attack_definitions"] if a["analysis_role"] == role]
                 for role in ("primary", "diagnostic")}
        check("config.yaml attack names, FPR targets, and top-risk fractions match the frozen DistilBERT protocol",
              (roles["primary"], roles["diagnostic"], [freeze["threshold_selection_policies"][k]["target_fpr"]
               for k in ("calibration_fpr_at_most_1pct", "calibration_fpr_at_most_0_1pct")], freeze["top_risk_precision_fractions"]),
              (cfg["attacks"]["primary"], cfg["attacks"]["diagnostic"], cfg["attacks"]["fpr_targets"], cfg["attacks"]["top_risk_fractions"]))
        check("config.yaml class-conditional scale floor is the one in src/attack_scores.py; official split sizes match the manifests",
              (attack_scores.DEFAULT_MINIMUM_SCALE, len(official_train), len(official_val)),
              (cfg["attacks"]["class_conditional_minimum_scale"], cfg["dataset"]["official_train_records"], cfg["dataset"]["official_validation_records"]))
        source_meta = load_json(SOURCE / "sst2_source_metadata.json")
        check("config.yaml dataset name and configuration match the source metadata",
              (source_meta["dataset_name"], source_meta["dataset_configuration"]), (cfg["dataset"]["name"], cfg["dataset"]["configuration"]))
    else:
        print("PyYAML is not installed; config.yaml was not checked.")

    # ======================================================== released LR models (needs the SST-2 text)
    if args.with_sst2_text:
        section("Table II from the released models")
        import io
        import joblib   # the .joblib files are pickles written by this study; load them only from this repository

        def text_frame(relative):
            return pd.read_csv(io.BytesIO(rebuilt_bytes[relative]))

        vectorizer = joblib.load(LR / "model_artifacts" / "sst2_tfidf_vectorizer.joblib")
        sets = {"train": text_frame("data_splits/sst2_corrected_seed42/sst2_target_train.csv"),
                "validation": text_frame("data_splits/sst2_corrected_seed42/sst2_model_validation.csv"),
                "final_test": text_frame("data_splits/sst2_corrected_seed42/sst2_final_utility_test.csv")}
        stages = {"calibration": text_frame("data_splits/sst2_corrected_seed42/sst2_attack_calibration_manifest.csv"),
                  "test": text_frame("data_splits/sst2_corrected_seed42/sst2_attack_test_manifest.csv")}
        features = {k: vectorizer.transform(v["sentence"].astype(str).tolist()) for k, v in {**sets, **stages}.items()}
        from sklearn.metrics import log_loss
        for c in C_VALUES:
            model = joblib.load(LR / "model_artifacts" / f"sst2_lr_{C_TAGS[c]}_seed42.joblib")
            r = util.loc[c]
            got, want = [], []
            for name in ("train", "validation", "final_test"):
                y = sets[name]["label"].to_numpy()
                predicted = model.predict(features[name])
                proba = model.predict_proba(features[name])
                got += [accuracy_score(y, predicted), f1_score(y, predicted, average="macro"), log_loss(y, proba, labels=[0, 1])]
                want += [r[f"{name}_accuracy"], r[f"{name}_macro_f1"], r[f"{name}_cross_entropy_loss"]]
            check(f"LR C={c:g}: accuracy, macro F1, and cross-entropy on train, validation, and final test recomputed from the released model",
                  tuple(want), tuple(got), 1e-9)
            worst = 0.0
            for stage, frame in stages.items():
                stored = lr_scores(c, stage).set_index("record_id").loc[frame["record_id"]]
                proba = model.predict_proba(features[stage])
                worst = max(worst, float(np.abs(proba - stored[["prob_class_0", "prob_class_1"]].to_numpy()).max()))
            check(f"LR C={c:g}: the released model reproduces the stored calibration and test probabilities (max abs difference below 1e-12)",
                  True, worst < 1e-12)

    # ---------------------------------------------------------------- report
    width = max(len(c[2]) for c in CHECKS)
    failed = 0
    current = None
    for passed, sec, description, shown_printed, shown_computed in CHECKS:
        if sec != current:
            print(f"\n[{sec}]")
            current = sec
        failed += not passed
        print(f"{'PASS' if passed else 'FAIL'}  {description.ljust(width)}  expected: {shown_printed}  found: {shown_computed}")
    note = "" if bootstrap else " (bootstrap reruns skipped)"
    if not args.with_sst2_text:
        note += " (text-free files checked against the release manifest; add --with-sst2-text to check them from SST-2)"
    print(f"\n{len(CHECKS) - failed} of {len(CHECKS)} checks passed{note}. {time.time() - started:.0f} s.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
