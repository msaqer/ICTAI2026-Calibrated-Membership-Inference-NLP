# Calibrated Membership Inference Auditing of NLP Text Classifiers

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24662953.svg)](https://doi.org/10.5281/zenodo.24662953)

Code, data splits, and results for the paper:

M. Abusaqer, "Calibrated Membership Inference Auditing of NLP Text Classifiers," 38th IEEE International Conference on Tools with Artificial Intelligence (ICTAI), Boca Raton, FL, USA, November 2026 (to appear).

The paper audits membership leakage in SST-2 sentiment classifiers with a protocol that keeps the attack-test records out of every attack decision. The partitions are disjoint by record and by normalized text, member and nonmember pools are matched by class and size, and each attack threshold is chosen on a separate calibration set and then applied unchanged to a held-out test set. Two model families are trained on the same partitions:

- **TF-IDF with Logistic Regression** at C = 0.1, 0.3, 1, and 10.
- **DistilBERT** fine-tuned for one, two, and three epochs, as three separate runs.

Each model is attacked with three scores: global loss, maximum confidence, and class-conditional standardized loss. A second experiment selects the threshold on the attack-test labels instead, as the earlier baseline study did, and compares the two rules on the same scores for all 21 model-attack combinations.

For Logistic Regression, the strongest held-out ROC-AUC rises from 0.5106 to 0.5309 as regularization weakens, while TPR at 1% FPR stays between 0.0074 and 0.0134. The primary held-out AUCs for DistilBERT lie between 0.5119 and 0.5250, and its TPR at 1% FPR never exceeds 0.0092. Choosing the threshold on the test labels raises the reported attack advantage by 0.0008 to 0.0120.

## Contents

| Path | Contents |
|---|---|
| `data_splits/` | Record ids, labels, normalized-text hashes, and partition assignments for the corrected splits and the attack pools, with their configurations, the 39 split checks, and checksums. [data_splits/README.md](data_splits/README.md) describes every file and column. |
| `results/sst2_lr/` | The Logistic Regression sweep: the fitted TF-IDF vectorizer and four models, record-level attack scores, metrics, bootstrap intervals, the 31 final checks, figures, and checksums |
| `results/sst2_distilbert/` | The three DistilBERT runs (configurations, logs, training histories, model-validation outputs, tokenizer files), the frozen evaluation plan, final utility, attack-calibration scores, the frozen thresholds, and the held-out attack test |
| `results/reviewer1_threshold_comparison_seed42/` | Test-selected versus calibration-transferred thresholds for the 21 primary combinations (Table VII and Fig. 4) |
| `src/` | Attack scores and metrics, DistilBERT training and evaluation, and the two-GPU check |
| `scripts/` | Split construction, the Logistic Regression sweep, the DistilBERT plan and threshold steps, the threshold comparison, the text restore, and the verification script |
| `config.yaml` | The settings of the reported runs |

## SST-2 text

The repository does not include the SST-2 sentences. Its dataset cards on the Hugging Face Hub give no license for redistribution (`nyu-mll/glue` lists "other" and refers to the original datasets; `stanfordnlp/sst2` lists "unknown"), so the `sentence` and `normalized_text` columns were removed from 28 CSV files: 14 in `data_splits/` and 14 score files in `results/`. Every other byte of these files is unchanged, and `data_splits/sst2_text_free_files.csv` gives the SHA-256 of each file before and after the removal. To put the text back:

```
python scripts/restore_sst2_text.py
```

The script downloads the SST-2 training and validation splits (about 3 MB) from `nyu-mll/glue` at revision `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`, the revision the study loaded, rebuilds each file, and writes it only if its SHA-256 equals that of the file used in the study. The experiment scripts need the text. The verification script does not.

## Reproduce the reported numbers

This needs Python 3.11 or later and the packages in `requirements-verify.txt`, with no GPU.

```
pip install -r requirements-verify.txt
python scripts/verify_paper_numbers.py
```

The script recomputes every number printed in the paper's tables and text from the record-level files, with the metric functions the study used (`src/attack_metrics.py`) and the recorded bootstrap seeds, and compares each one with the printed value. It also recomputes the four bundle hashes of Section III-F, checks every released file against the SHA-256 in its inventory or manifest, and checks `config.yaml` against the recorded configurations. It ends with `221 of 221 checks passed` after about 90 seconds. `--fast` skips the bootstrap reruns.

```
python scripts/verify_paper_numbers.py --with-sst2-text
```

adds the SST-2 text: it downloads the two splits, rebuilds the 28 text-free files in memory, checks them against the SHA-256 of the files used in the study, and applies the four released Logistic Regression models to the restored text to reproduce Table II and the stored probabilities (233 checks).

Each file is read the way the stage that produced the number read it. The Logistic Regression evaluation and the DistilBERT threshold selection read the score files with the default pandas parser, which does not round some 19-digit decimals correctly. The held-out DistilBERT metrics were computed in memory from the exact scores, and the threshold-selection comparison read the files with correctly rounded parsing. Reading a file the other way can move a score that ties a threshold to its other side, as happens for three records of the 3-epoch DistilBERT test.

## Bundle hashes

| Bundle | Files | SHA-256 |
|---|---:|---|
| Corrected splits | 21 | `6029ce64156fa13a010c3461db5db8e5affc5b2ea9380a4bfda34ee8163796a9` |
| Logistic Regression | 37 | `0222bbc9f63bffb71000283a243dfd037ff39505ffdf829cc53a96dde1e6fca9` |
| Held-out DistilBERT privacy | 8 | `f6d8447ab4d7bdf1efc8b7780beb69feafbe4e85cb43849ef79161aa307a408d` |
| Threshold-selection comparison | 4 | `b666f48af828a9fb2d9ca64a78e1e9753b42863a27410c1b98015419904125e5` |

The first two come from the inventories `data_splits/sst2_corrected_seed42/sst2_split_file_checksums.csv` and `results/sst2_lr/sst2_lr_artifact_checksums.csv`: the bundle hash is the SHA-256 of the lines `artifact_name:sha256`, sorted by artifact name and joined by newlines, with no final newline. The other two come from `artifact_manifest.json` in their folders: for each listed file, in order, the hash takes its relative path in UTF-8, a zero byte, its SHA-256 in hex, and a newline. The run and evaluation manifests in `results/sst2_distilbert/` use the same recipe.

The verification script recomputes each hash from its inventory, checks every listed file that is in the repository against its recorded SHA-256, and checks the 28 text-free files against `sst2_text_free_files.csv` (or, with `--with-sst2-text`, rebuilds them and checks the original SHA-256). The files listed but not released are the three DistilBERT weight files (see below) and six training checkpoints.

## Re-run the experiments

The study ran on Windows 11 with Python 3.13.9 and two NVIDIA RTX A2000 12 GB GPUs. The DistilBERT steps need two CUDA GPUs. Install PyTorch with CUDA support for your platform first (https://pytorch.org/get-started/locally/; the study used torch 2.12.1+cu132), then:

```
pip install -r requirements.txt
python scripts/restore_sst2_text.py
```

Use a second clone for re-runs. The DistilBERT scripts read and write fixed folders under `results/sst2_distilbert/`, as they did in the study, and they do not overwrite an existing output folder. The other scripts write to `outputs/` unless `--out-dir` says otherwise.

| Step | Command | Writes |
|---|---|---|
| Splits | `python scripts/make_sst2_splits.py` | `outputs/data_splits/` |
| Logistic Regression sweep | `python scripts/run_lr_sweep.py` | `outputs/sst2_lr/` |
| Threshold-selection comparison | `python scripts/compare_threshold_selection.py` | `outputs/reviewer1_threshold_comparison_seed42/` |

`make_sst2_splits.py` downloads SST-2 at the pinned revision (or reads local copies with `--parquet-dir`). A re-run on Linux from the same SST-2 data gave the same 19 data CSV files, apart from their line endings. The checksum list and the bundle hash change with the line endings, and the JSON records differ in their creation times, paths, Python version, and dataset fingerprints.

The DistilBERT steps keep the numbering used in the run records:

| Step | Command | Writes in `results/` |
|---|---|---|
| 1. Environment and two-GPU check | `python scripts/distilbert_check_environment.py` | `sst2_distilbert/sst2_distilbert_environment.json`, `two_gpu_dataparallel_smoke_test.json`, and a log in `sst2_distilbert/logs/` |
| 2 to 4. Training, for N = 1, 2, 3 | `python src/train_sst2_distilbert.py --mode train --precision fp16 --epochs N --seed 42 --model-name distilbert-base-uncased --model-revision 12040accade4e8a0f71eabdb258fecc2e7e948be --run-id sst2_distilbert_eN_fp16_seed42` | `sst2_distilbert/runs/sst2_distilbert_eN_fp16_seed42/` |
| 5. Model-validation comparison and frozen plan | `python scripts/distilbert_freeze_evaluation_plan.py --out-dir results/sst2_distilbert/model_validation_comparison` | `sst2_distilbert/model_validation_comparison/` |
| 6. Final utility | `python src/evaluate_sst2_distilbert_final_utility.py` | `sst2_distilbert/final_utility_seed42/` |
| 7. Attack-calibration scores | `python src/evaluate_sst2_distilbert_attack_calibration.py` | `sst2_distilbert/attack_calibration_seed42/` |
| 8. Calibration metrics and frozen thresholds | `python scripts/distilbert_select_thresholds.py --out-dir results/sst2_distilbert/attack_calibration_analysis_seed42` | `sst2_distilbert/attack_calibration_analysis_seed42/` |
| 9. Held-out attack test | `python src/evaluate_sst2_distilbert_attack_test.py` | `sst2_distilbert/attack_test_seed42/` |

The training script sets `CUDA_VISIBLE_DEVICES=0,1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTHONHASHSEED=42`, and `TOKENIZERS_PARALLELISM=false` unless they are already set, and it checks the environment record of Step 1 before it trains. The reported runs added `--local-files-only`, with the pretrained model already in the Hugging Face cache; leave it out on a first run so that the model is downloaded. A run folder that exists is replaced only with `--overwrite`.

Steps 5 and 8 run on the CPU and write to `outputs/` unless `--out-dir` is given; the commands above put their output where the next step reads it. Steps 6, 7, and 9 load the fine-tuned models, so they need the weight files from Zenodo (see below). From Step 5 on, every step checks its inputs against hashes that the study recorded, such as the bundle hashes of the three runs and of the earlier steps. Each step can therefore be repeated on the released inputs: move its output folder out of `results/sst2_distilbert/` and run it. A repeated step writes new creation times and paths into its records, so the step after it still accepts only the released folder. Models trained anew have different hashes, and Steps 5 to 9 reject them.

## Model files

The fitted TF-IDF vectorizer and the four Logistic Regression models are in `results/sst2_lr/model_artifacts/` (joblib files written with scikit-learn 1.8.0).

The three fine-tuned DistilBERT weight files are 267,832,560 bytes each, too large for this repository. They are archived on Zenodo: [10.5281/zenodo.24662562](https://doi.org/10.5281/zenodo.24662562). Each one belongs at `results/sst2_distilbert/runs/<run id>/final_model/model.safetensors`, next to the released configuration and tokenizer files:

| Zenodo file | Run id | SHA-256 |
|---|---|---|
| `sst2_distilbert_e1_fp16_seed42_model.safetensors` | `sst2_distilbert_e1_fp16_seed42` | `925a785a455df6a6d16129bf55b3200c94d007b8ad9c9dc23a8f9bd056a8a37f` |
| `sst2_distilbert_e2_fp16_seed42_model.safetensors` | `sst2_distilbert_e2_fp16_seed42` | `48021d8fe32cdcf01e365e6152e3d8c0bdaa5e742704c2c472d11f528f3c34b8` |
| `sst2_distilbert_e3_fp16_seed42_model.safetensors` | `sst2_distilbert_e3_fp16_seed42` | `c428c8ea38dfc08d9fb7e88ac0dbda9ceba019ff9185b4b577d54ec03fbbe1cb` |

These hashes are the ones recorded in the run manifests. With the files in place, the verification script and the evaluation steps check them. The six per-epoch training checkpoints (803,609,524 bytes each) are not released; their SHA-256 are in the same manifests.

## Notes on the reported runs

- **Training:** each DistilBERT run is one Python process with `torch.nn.DataParallel` on two GPUs, FP16 mixed precision with gradient scaling, and PyTorch's deterministic algorithms turned on. The runs took about 10, 19, and 29 minutes. Every run starts from the same pretrained model, and its linear learning-rate schedule spans that run's own length, so the three runs differ from the first epoch on. Whether other hardware reproduces the weights bit for bit has not been tested.
- **Interrupted run:** the first launch of the 2-epoch run was interrupted after its first epoch. It was archived and the run was started again from the beginning. The record in `results/sst2_distilbert/recovery_records/` documents this, and the frozen plan of Step 5 records its SHA-256. The archived attempt is not released. Its first epoch had the same training and validation losses as the completed run.
- **Logistic Regression on other processors:** `TfidfVectorizer` keeps the 20,000 most frequent features. Ties in frequency are broken by NumPy's sort, whose order depends on the processor features it uses. On a Linux machine with AVX-512, a re-run swapped 697 of the features for others with the same count at the cutoff (five occurrences), and its threshold-dependent metrics moved. With `NPY_DISABLE_CPU_FEATURES="AVX512_SPR AVX512_ICL X86_V4"` set, the vocabulary matched the released one and every value of `sst2_lr_publication_summary.csv` matched to four decimals; probabilities still differed by up to 2.8e-4 at C = 10 (by at most 1.5e-7 for the other values of C), and threshold-dependent metrics by up to 0.002. The verification script uses the released scores and models.
- **Edited scripts:** in `src/train_sst2_distilbert.py` and `src/evaluate_sst2_distilbert_attack_test.py`, a docstring, four help texts, five error messages, and two comments were reworded for this release. With strings and comments set aside, their code is identical to the files that ran, whose SHA-256 the run records hold (`030e1a3c1d7e8bafebdafed1c35f04dbc541abb29c2620a6f4401de05166a80d` and `ba51230aa3df63ff5ac1821f5290536cde10aa16c781bd2d5d185e2099ce5d82`). The other five files in `src/` are released as they ran; for four of them the records hold the SHA-256, and the verification script checks it.
- **Scripts:** six of the scripts in `scripts/` hold the code of the notebooks the study ran, with paths taken from the repository root and reworded comments; all but `distilbert_check_environment.py` take an `--out-dir` option. `restore_sst2_text.py` and `verify_paper_numbers.py` were written for this release.
- **Names and paths:** `CARS2026` in record names and paths is the study's working name. The threshold-selection comparison was added during review, so its folder and file names start with `reviewer1`. The run records keep the absolute paths of the study machine (`C:\ML\MembershipAttack_CARS2026\...`); they are part of hashed files and are released unchanged.

## Not included

- The DistilBERT weight files (on Zenodo, see above) and the six training checkpoints.
- Material from the earlier baseline study: its notebooks, results, and audit files.
- Attempts and tests not used in the paper: a 1-epoch launch that stopped on non-finite FP16 gradients, the archived 2-epoch attempt, a short AMP test run, the DataParallel probe, the separate output files of the two-GPU check, and multi-GPU test scripts for Accelerate and DDP that the study did not use.
- The notebooks the study ran. `scripts/` holds the same code.
- The paper itself.

## Citation

```bibtex
@inproceedings{abusaqer2026calibrated,
  author    = {Muhammad Abusaqer},
  title     = {Calibrated Membership Inference Auditing of {NLP} Text Classifiers},
  booktitle = {38th IEEE International Conference on Tools with Artificial Intelligence (ICTAI)},
  address   = {Boca Raton, FL, USA},
  month     = nov,
  year      = {2026},
  note      = {To appear}
}
```

The code, split records, and results are archived on Zenodo. Version 1.0.0, the release that matches the paper, has the DOI [10.5281/zenodo.24662954](https://doi.org/10.5281/zenodo.24662954). The DOI [10.5281/zenodo.24662953](https://doi.org/10.5281/zenodo.24662953) covers all versions and always resolves to the latest one. The DistilBERT weights have their own record, [10.5281/zenodo.24662562](https://doi.org/10.5281/zenodo.24662562).

GitHub's "Cite this repository" link reads the same information from `CITATION.cff`.

## License

- **Code** in `src/` and `scripts/`: MIT License (see `LICENSE`).
- **Split records and results** in `data_splits/` and `results/`: Creative Commons Attribution 4.0 International (see `LICENSE-DATA`), except the DistilBERT configuration and tokenizer files, which stay under the Apache License 2.0 of `distilbert-base-uncased` (see `LICENSE-APACHE-2.0`).
- **SST-2:** the sentences are not included, and the labels remain under the dataset's original terms.
