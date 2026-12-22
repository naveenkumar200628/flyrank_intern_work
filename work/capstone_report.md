# Capstone Report — SEO Page Failure & Refresh Priority Classifier

- **Author:** G Naveen Kumar
- **Lane:** Refresh / Content Opportunity Scoring (Page Decay & Refresh Priority)
- **Repo:** `d:\SEO_Recovery_Project` (warehouse source: `FlyRank/internship-warehouse`)
- **Date:** 2026-12-22

---

## 1. Problem framing

**Decision supported:** Out of tens of thousands of active published pages, which pages should an SEO analyst inspect and refresh **first**?

- **Unit of analysis:** One unique published content item `(client_hash_id, content_hash_id)` with at least `100` prior-30-day GSC impressions (`n = 76,297` pages across `35` eligible clients).
- **Output:** A calibrated decay-risk probability `P(fail_next_30d)` and two ranked triage queues:
  1. Pure decay risk (`seo_priority_queue_by_risk.csv`)
  2. Traffic-impact priority (`expected_imp_at_risk = P(fail) × imp_prior_30d`, `seo_priority_queue_by_impact.csv`)
  accompanied by human-readable `top_drivers`.
- **Action taken:** An SEO analyst reviews the top-$K$ pages each week to diagnose decay and decide whether to refresh content, update targeting, or consolidate.
- **Cost of a wrong call:**
  - *False Negative (missed decline):* A high-visibility page continues losing organic impressions unnoticed.
  - *False Positive (false alarm):* Limited editorial hours are spent auditing a healthy page.
- **Why ML helps:** Hand-written rules (e.g., *"flag if impressions dropped >20%"*) get fooled by low-volume noise, miss non-linear rank-tier fragility, and cannot weigh interactions between late-month run-rate, ranking slippage, content age, and prior traffic volume.

---

## 2. Data safety

We queried the gated Hugging Face warehouse `FlyRank/internship-warehouse` via **DuckDB** (`hf://` remote Parquet reads, scanning only `month IN ('2026-04', '2026-05', '2026-06')` and caching `76,297` aggregated rows locally to `data/processed/page_decay_dataset.parquet`).

- **Strict non-overlapping windows:**
  - **Feature window:** `2026-04-02` to `2026-05-31` (`early_30d`: `2026-04-02`–`2026-05-01`; `prior_30d`: `2026-05-02`–`2026-05-31`; `last_7d_prior`: `2026-05-25`–`2026-05-31`).
  - **Target window:** `2026-06-01` to `2026-06-30` (strictly after the `2026-05-31` cutoff).
- **Deliberately excluded columns (and why):**
  - `fact_content_query_90d` (`2026-04-02`–`2026-06-30`): excluded entirely because its 90-day window overlaps the June target window.
  - `dim_content.is_deleted`, `dim_content.optimization_eligible_date`: export-date (`2026-07-03`) state; excluded.
  - `dim_content.content_updated_date`, `dim_content.last_optimized_date`: masked to `NULL` if `> 2026-05-31`.
  - `client_hash_id`, `content_hash_id`: pseudonymous IDs used **only** for `StratifiedGroupKFold` grouping and analyst queue output—never as model features.
  - Daily grain deduplication: `fact_daily_sample` contained `6,390` duplicated `(report_date, client_hash_id, content_hash_id)` pairs (e.g., on `2026-06-18`), so our SQL deduplicates to 1 row per page-day before aggregating.
  - Structured missingness: `has_keyword_data`, `has_word_count`, and `has_backlinks` flags were added rather than blindly zero-filling.
- **Privacy confirmation:** Nothing client-identifying appears anywhere in `work/` or `outputs/`.

---

## 3. Baseline

Before fitting any ML model, we froze a transparent, unfitted **Rule Baseline** (`rule_baseline_score_and_reasons`):

- **Plain-English rule:** Assign risk points if the late-May 7-day run-rate is cooling (`late_vs_prior_runrate < 0.90`, `+2` if `< 0.70`), average position is outside top 10 (`avg_pos_prior_30d > 10`, `+1`), content is `>= 180` days old (`+1`), or recent 7-day position is slipping (`pos_change_last7d_vs_prior > 0.5`, `+1`), tie-broken by cooling severity.
- **Fair comparison:** Evaluated on the exact same `76,297` pages and `y_fail` label as all ML models, alongside `DummyClassifier(strategy="most_frequent")`:
  - `Dummy (Majority)` (base rate `52.21%`): ROC-AUC `0.4582`, PR-AUC `0.5023`, Accuracy `0.4688`, `P@50 = 0.320`.
  - `Rule Baseline (Frozen)`: ROC-AUC `0.6869`, PR-AUC `0.6878`, Accuracy `0.6160`, F1 `0.5964`, Brier `0.2454`, `P@50 = 0.700`, `P@200 = 0.725`, `P@500 = 0.772`, `P@1000 = 0.776`.

---

## 4. Model / analysis

- **Target definition (one sentence):** `y_fail = 1` if a page's observed June 2026 GSC impressions (`2026-06-01`–`2026-06-30`) dropped by **$\ge 30\%$** compared to its May 2026 impressions (`2026-05-02`–`2026-05-31`), else `0` (observed base rate: `52.21%`, `39,833 / 76,297`).
- **Models compared:**
  1. **Logistic Regression** (`log1p` on heavy-tailed counts, median imputation + missingness indicators, `StandardScaler`, `OneHotEncoder`)
  2. **Random Forest Classifier** (`200` trees, `max_depth=12`, `min_samples_leaf=50`)
  3. **LightGBM Classifier** (`350` trees, `learning_rate=0.04`, `num_leaves=31`, `max_depth=6`, `min_child_samples=60`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=2.0`)
- **Feature groups (`53` features):**
  - *Content & keyword metadata:* `content_type`, `main_intent`, `competition_level`, `provider_used`, `model_used`, `word_count`, `char_count`, `url_char_count`, `content_age_days`, `days_since_update_cutoff`, `days_since_optimized_cutoff`, `has_*` flags.
  - *Prior & early GSC signals:* `imp_prior_30d`, `imp_early_30d`, `clicks_*`, `ctr_*`, `avg_pos_*`, `active_days_*`, `imp_std_prior_30d`, `imp_last_7d_prior`, `late_vs_prior_runrate`, `within_month_7d_ratio`, `imp_momentum_pct`, `pos_change_*`.
  - *GA4 engagement (guarded by `ga4_data_available`):* `has_ga4_in_window`, `ga4_sessions_60d`, `ga4_engagement_rate_60d`, `scroll_rate_60d`, `sessions_ai_60d`.

---

## 5. Evaluation

- **Validation split:** **5-fold `StratifiedGroupKFold` grouped by `client_hash_id`** (`35` clients). Because client fail rates range from `5.6%` to `78.2%`, a random split leaks client fingerprints (`0.8423` random CV ROC-AUC vs. `0.7521` client-grouped CV ROC-AUC — a **`+0.0901` memorization gap**).

| Model | Base Rate | ROC-AUC | PR-AUC | Accuracy | F1 | Brier | P@50 | P@200 | P@500 | P@1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (Majority) | 0.5221 | 0.4582 | 0.5023 | 0.4688 | 0.5788 | 0.5312 | 0.320 | 0.305 | 0.284 | 0.287 |
| Rule Baseline (Frozen) | 0.5221 | 0.6869 | 0.6878 | 0.6160 | 0.5964 | 0.2454 | 0.700 | 0.725 | 0.772 | 0.776 |
| Logistic Regression | 0.5221 | 0.7071 | 0.7157 | 0.6468 | 0.6394 | 0.2243 | 0.780 | 0.890 | 0.916 | 0.912 |
| Random Forest | 0.5221 | 0.7400 | 0.7388 | 0.6735 | 0.6665 | 0.2085 | 0.940 | 0.930 | 0.888 | 0.877 |
| **LightGBM** | **0.5221** | **0.7521** | **0.7574** | **0.6854** | **0.6831** | **0.2057** | **0.980** | **0.955** | **0.952** | **0.942** |

- **Overfitting & leakage checks:**
  - *Train vs. Val gap:* Baseline LightGBM showed `0.8747` train vs. `0.7560` mean fold val (`+0.1187` gap); tightening regularization (`max_depth=4`, `num_leaves=15`, `min_child_samples=200`) + `1/sqrt(n)` client weights reduced the gap to **`+0.0742`** (`0.8257` train vs. `0.7515` val).
  - *Snapshot ablation:* Dropping snapshot keyword/backlink fields (`search_volume`, `competition`, `cpc`, `backlinks`) yielded **`0.7542`** OOF ROC-AUC, confirming no reliance on export-date metadata.
  - *Deliberate leak check:* Injecting `pct_change_target_vs_prior` pushed OOF ROC-AUC to **`1.0000`**.
  - *Within-client generalization:* Median within-client OOF ROC-AUC across 23 clients (`n >= 100`) is **`0.755`**.
- **Error analysis:**
  - *False Positives (`p_fail ~ 0.97`, `y_fail = 0`):* Pages cooling sharply at the end of May (`late_vs_prior_runrate = 0.21–0.51`) that stabilized or missed the `-30%` cliff (e.g., `-26.4%`).
  - *False Negatives (`p_fail ~ 0.02`, `y_fail = 1`):* Pages surging `1.87x–2.00x` in the last week of May that reverted `-48.8%` to `-56.0%` in June.

---

## 6. Interpretation

- **Top permutation importances (OOF ROC-AUC drop):**
  1. `late_vs_prior_runrate` (`0.0995` AUC drop; Spearman $r = -0.3568$) — pages whose final 7 days in May already fell below their 30-day May average were most likely to decline in June (`75.1%` fail rate for `<0.70` vs. `25.1%` for `>1.30`).
  2. `imp_prior_30d` (`0.0337`)
  3. `avg_pos_last_7d_prior` (`0.0205`)
  4. `days_since_optimized_cutoff` (`0.0119`)
  5. `ctr_prior_30d` (`0.0092`)
- **Non-linear & surprising findings:**
  - *Position tier:* Top-3 pages (`avg_pos 1–3`, `n=602`) had only a `20.4%` fail rate, whereas striking-distance (`10–20`: `55.7%`) and pages 3–5 (`20–50`: `57.7%`) were most fragile.
  - *Word count (negative/confounded result):* Longer `3500+` word articles showed a `64.5%` fail rate vs. `42.7%` for `1000–2000` words, likely driven by client mix rather than length causing decay.

---

## 7. Recommendation

- **How an analyst uses this tomorrow (decision-support):**
  1. Open `outputs/seo_priority_queue_by_impact.csv` (or `seo_priority_queue_by_risk.csv` for pure risk).
  2. Review the **Top 50–200 pages** (`98.0%`–`95.5%` observed precision in OOF validation) along with `top_drivers` (e.g., `late7d_runrate=0.58x; pos_slip=+2.9; age=528d`).
  3. Prioritize content refreshes for pages showing sustained cooling or rank slippage, while treating late-month spike reversions cautiously.
- **Confidence & limits:**
  - Strongest for **human-in-the-loop triage** on active pages (`imp_prior_30d >= 100`, age $\ge 59$ days).
  - Validated on one target month (`2026-06`, `52.21%` base fail rate); earlier cached cohorts (`2026-04`: `38.50%`, `2026-05`: `41.86%`) show that monthly base rates shift, so multi-month temporal validation is recommended before any automated triggers.
  - Results are **observed / directional / decision-support** and do not establish causal refresh ROI.

---

## 8. Reproducibility

- **Random seed:** `RANDOM_SEED = 42` across all splits and models.
- **Environment:** Python `3.10.11` with `duckdb>=1.0`, `huggingface_hub>=0.24`, `pandas>=2.2`, `numpy>=1.26`, `pyarrow>=15.0`, `scikit-learn>=1.4`, `lightgbm>=4.3`, `matplotlib>=3.8`, `seaborn>=0.13`, `python-dotenv>=1.0`.
- **Exact commands (from `d:\SEO_Recovery_Project`):**
  ```powershell
  .\venv\Scripts\python.exe -u src\03_extract_features.py
  .\venv\Scripts\python.exe src\04_signal_audit.py
  .\venv\Scripts\python.exe -u src\05_train_and_evaluate.py
  .\venv\Scripts\python.exe src\06_predict_priority_queue.py --top-k 200
  ```
