# Data

The corrected SST-2 partitions and attack pools used in the paper. All files are UTF-8 CSV or JSON with CRLF line endings, as written in the study. Record ids, labels, and assignments are exactly those used for every reported number.

## The SST-2 text is not included

SST-2 comes from the Stanford Sentiment Treebank (sentences from Rotten Tomatoes reviews) as distributed in GLUE. Its dataset cards give no license for redistribution, so the `sentence` and `normalized_text` columns were removed from 14 files here and from 14 score files in `results/`. Every other byte of those files is unchanged.

`sst2_text_free_files.csv` lists the 28 files, the positions of the removed columns, and the size and SHA-256 of each file before and after the removal. To put the text back:

```
python scripts/restore_sst2_text.py
```

The script reads the SST-2 training and validation splits from the Hugging Face Hub (dataset `nyu-mll/glue`, configuration `sst2`, revision `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`, the revision the study loaded), rebuilds each file, and writes it only if its SHA-256 equals the recorded one. `--check-only` compares without writing, and `--undo` returns the files to their released form.

`normalized_text` is derived from `sentence`: NFKC normalization, trimming, lowercasing, and collapsing whitespace. `text_sha256` is the SHA-256 of `normalized_text` in UTF-8. It is used only to keep duplicate texts in one partition.

## Partitions

| Partition | Records | Negative | Positive | Source |
|---|---:|---:|---:|---|
| Target training | 52,349 | 23,147 | 29,202 | official training split |
| Model validation | 5,000 | 2,211 | 2,789 | official training split |
| Attack-calibration nonmembers | 5,000 | 2,211 | 2,789 | official training split |
| Attack-test nonmembers | 5,000 | 2,211 | 2,789 | official training split |
| Final utility test | 872 | 428 | 444 | official validation split |
| Attack-calibration members | 5,000 | 2,211 | 2,789 | drawn from target training |
| Attack-test members | 5,000 | 2,211 | 2,789 | drawn from target training |

The five primary partitions are disjoint by record id and by `text_sha256`. Records that share a normalized text were assigned together. The five normalized-text groups with conflicting labels (ten records) were forced into target training and excluded from both member pools. The two member pools are disjoint, and each attack stage holds 5,000 members and 5,000 nonmembers with identical class counts. The 39 checks of `sst2_corrected_seed42/sst2_split_validation_report.csv` cover these properties.

## Files

`sst2_source_manifests/`

| File | Rows | Contents |
|---|---:|---|
| `sst2_official_train_manifest.csv` | 67,349 | Every record of the official training split |
| `sst2_official_validation_manifest.csv` | 872 | Every record of the official validation split |
| `sst2_conflicting_label_groups.csv` | 5 | Normalized-text groups whose records carry both labels |
| `sst2_conflicting_label_records.csv` | 10 | The records of those groups |
| `sst2_source_summary.csv` | 2 | Sizes, class counts, and duplicate counts per source split |
| `sst2_source_metadata.json` | | Dataset name, seeds, pool sizes, package versions, dataset fingerprints |

`sst2_corrected_seed42/`

| File | Rows | Contents |
|---|---:|---|
| `sst2_internal_partition_manifest.csv` | 67,349 | Partition assignment of every official training record |
| `sst2_target_train.csv`, `sst2_model_validation.csv` | 52,349, 5,000 | Training and model-validation partitions |
| `sst2_attack_calibration_nonmembers.csv`, `sst2_attack_test_nonmembers.csv` | 5,000 each | Nonmember pools |
| `sst2_final_utility_test.csv` | 872 | The official validation split, used once for final utility |
| `sst2_attack_calibration_members.csv`, `sst2_attack_test_members.csv` | 5,000 each | Member pools drawn from target training |
| `sst2_attack_member_group_assignments.csv` | 9,945 | Normalized-text groups selected for each member pool |
| `sst2_attack_calibration_manifest.csv`, `sst2_attack_test_manifest.csv` | 10,000 each | The two attack stages, members and nonmembers together |
| `sst2_corrected_partition_summary.csv`, `sst2_attack_pool_summary.csv` | 5, 4 | Sizes, class counts, and duplicate statistics |
| `sst2_corrected_partition_config.json`, `sst2_attack_member_selection_config.json` | | Seeds, sizes, and policies of the two sampling stages |
| `sst2_split_validation_report.csv` | 39 | The automated checks and their evidence |
| `sst2_split_file_checksums.csv` | 21 | SHA-256 of the 21 files in the split bundle |
| `sst2_split_checksum_metadata.json` | | The split bundle hash (`6029ce64...8163796a9`) |

## Columns

| Column | Meaning |
|---|---|
| `record_id` | `sst2_train_NNNNNN` or `sst2_validation_NNNNNN`, from the official split and index |
| `source_split` | `train` or `validation` (the official SST-2 split) |
| `original_idx` | The record's `idx` in the official split |
| `label` | Sentiment label: 0 negative, 1 positive |
| `text_sha256` | SHA-256 of the normalized text |
| `group_size` | Number of records in the partition that share this normalized text |
| `assigned_partition` | `target_train`, `model_validation`, `attack_calibration_nonmember`, `attack_test_nonmember`, or `final_utility_test` |
| `attack_member_role` | `attack_calibration_member` or `attack_test_member` |
| `attack_stage`, `attack_role`, `membership_label` | `calibration` or `test`; `member` or `nonmember`; 1 for members, 0 for nonmembers |

Removed columns, restored by the script: `sentence` (the SST-2 sentence as distributed) and `normalized_text`.

## Seeds

The holdout pools were drawn with seed 42 and the member pools with seed 142. Both are recorded in `sst2_corrected_partition_config.json` and `sst2_attack_member_selection_config.json`. `scripts/make_sst2_splits.py` rebuilds every file of this folder from the public dataset.

## Paths inside the records

Some JSON records hold the absolute path of the original project folder (`C:\ML\MembershipAttack_CARS2026\...`). They are part of hashed bundles and are released unchanged.

## License

The split records are released under CC BY 4.0 (see `../LICENSE-DATA`). The SST-2 sentences and labels remain under their original terms.
