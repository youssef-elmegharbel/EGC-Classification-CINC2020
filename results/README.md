# results/

All generated artifacts. Code reads and writes these through the constants in `src/loaders.py`
(`DATA_DIR`, `MODELS_DIR`, `FIG_DIR`), so paths are never hard-coded.

## data/  (frozen inputs shared by all members)
| File | Content |
|---|---|
| `records_meta.parquet` | header metadata for all 43,101 records (source, fs, length, age, sex, dx codes) |
| `labels.parquet` | task table: `record_id, label, source` (6,541 records) |
| `splits.json` | `train_ids`, `test_ids`, 5 `folds`; do not regenerate |
| `subsample_ids.json` | 2,000 stratified training ids for shared 2D plots |
| `features.parquet` | 6,541 x 131 hand-crafted features (index `record_id`) |
| `data_dictionary.csv` | feature name, group, description, unit |
| `extraction_diag.parquet`, `feature_failures.csv` | per-record QC and delineation failure rates |
| `selected_features.json` | M3's set (c): RFECV (LogReg), k = 59; method, nested-CV score, feature list |

## models/  (experiment outputs)
| File | Content |
|---|---|
| `baselines.csv` | dummy baselines (stratified, most-frequent), 5-fold |
| `grid_results_<set>.csv` | every grid point: CV and train scores, flag, runtime (`round` r1 / r2) |
| `model_comparison.csv` | best configuration per model and feature set |
| `best_params.json` | best parameters per `model|set[|r2]` (round-1 / round-2 keys) |
| `oof_<set>_<model>[_r2].parquet` | pooled out-of-fold predictions and probabilities |
| `test_log.csv` | guard log: one row per model scored on the 20% test set (never repeated) |
| `test_results.csv`, `per_class_final.csv` | test metrics (all models) and per-class table of the final model |
| `learning_curves.csv`, `validation_curves.csv`, `table_cv_set_a.csv`, `table_cv_test_sets_abc.csv` | diagnostics and report tables |
| `m2/` | M2: `best_reducer.json` (LDA, 5 dims = set b), `downstream_cv.csv`, `embeddings.parquet`, `embedding_scores*.csv`, `pca_*.csv`, `svd_vs_pca.csv`, `sne_kl.csv`, `sweeps.csv` |
| `m3/` | M3: `subsets/<method>.json` (16 selectors), `nested/<method>.csv`, `subsets_cv.csv`, `comparison.csv`, `feature_votes.csv`, `group_votes.csv`, `jaccard.csv`, `filter_scores.csv`, `related_work.csv` |
| `m3_fixedk/` | M3 at a common K = 65 for all 16 methods: `common_k.json`, `subsets/`, `subsets_cv.csv`, `summary.csv` (not used for set c) |
| `p2/` | Phase 2, see below |

### models/p2/
| File | Content |
|---|---|
| `final_cv.csv`, `p2_a_oof.parquet` | 5-fold CV of the 13 Phase 2 models, and their out-of-fold predictions |
| `test_results.csv`, `test_predictions.parquet` | the one-time test scores and predictions |
| `learning_curves.csv`, `elman_grid.csv`, `rbf_setting_curves.csv`, `lvq_setting_curves.csv`, `lvq_default_cv.csv` | diagnostics for RBF, Elman, LVQ and ANFIS |
| `tuning_evals.parquet`, `tuning_winners.csv`, `tuning_stats.csv`, `tuned_settings.json` | every tuning evaluation, the winner of each run, the statistical tests, the final settings |
| `clustering_*` | cluster labels, comparison table and per-method sweeps |
| `anfis_*` | ANFIS CV scores, training history, membership functions, rules, out-of-fold predictions |
| `related_work.csv` | studies cited in report section 15 |
| `TRACK_B_NOTES.md` | Track B notes |

Feature sets: `a` all 131, `b` M2's LDA(5) reducer, `c` M3's 59 selected features; `_r2` = round 2 of the grid.

## figures/
`NN_name.png`: 01-07 EDA, 08-09 model comparison (set a; sets a/b/c), 10 final evaluation, 11 learning and validation curves, 20-29 M2 (reduction, embeddings, clustering, downstream), 30-38 M3 (selection methods, overlap, votes).
Phase 2: 40-47 clustering, 48-49 ANFIS, 50-54 RBF, Elman, learning curves and CV evaluation, 55-57 test evaluation, 60-63 LVQ and tuning.

## logs/  (git-ignored)   cache/  (git-ignored)
Run logs, and the per-record feature cache `cache/features_v<VERSION>/` (resumable; bump `VERSION` in `src/features.py`
when feature definitions change).
