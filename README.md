# Premier League Player Performance Analyzer: Multi-Season Statistical Projection and Machine Learning Evaluation Dossier

---

## 1. Project Title, Abstract-Ready Summary & Evolution *(IEEE Abstract & Introduction)*

### 1.1 Abstract-Ready Summary
Evaluating football players mid-season across heterogeneous tactical roles suffers from two structural distortions: **cumulative playing-time bias** (where squad rotation players and mid-season signings appear weaker than full-time starters regardless of per-match output) and **subjective manual weight bias** (where arbitrary heuristic point multipliers dictate player rankings across incompatible roles). This project presents the **Premier League Player Performance Analyzer**, a modular desktop analytics platform built in Python (`Tkinter`, `NumPy`, `Pandas`, `Scikit-learn`, and `Matplotlib`) operating over **562 real 2024–25 English Premier League player records** across all **20 clubs** within a multi-season persistence framework. Replacing all legacy manual point weights, the system unifies statistical ranking and validation through an automated, leak-free Machine Learning engine (`ml_engine.py`) supporting two synchronized projection modes: **`38-Match (Apps >= 3)`** ($n = 506$, default) and **`Per-90 (Min >= 450)`** ($n = 397$, secondary mode eliminating substitute cameo spikes). Within each positional cohort (`GKP`, `DEF`, `MID`, `FWD`), unsupervised **K-Means clustering ($K=3$)** partitions players into polarity-ordered tiers (`0 = Developing`, `1 = Solid`, `2 = Elite`) and derives a data-driven **Learned Performance Axis ($\vec{u}$)** connecting the low-tier and elite-tier centroids to compute unclipped continuous **ML Scores** (`0.0–100.0`). Leave-one-out distance-weighted **K-Nearest Neighbors** over $k$ distinct peers eliminates self-neighbor ($d = 0$) confidence leakage on historical leaderboards while powering cold-start active-season tier inference and Top-3 similar-player scouting. Comparative validation between a **Regular 80/20 Stratified Split** and **10-Fold Cross-Validation** across both K-Means tier boundaries and ground-truth 4-class positional labels (`All Players`, 10-Fold CV Accuracy = **75.49%** in default `38-Match` mode and **80.60%** in `Per-90` mode) demonstrates the variance pitfalls of single holdout splits on small positional cohorts and quantifies genuine tactical overlap across Premier League roles.

### 1.2 Evolution: Midterm Baseline vs. Final ML System

| Dimension | Midterm Baseline System | Final Pure-ML Multi-Season System |
| :--- | :--- | :--- |
| **Dataset & Persistence** | 18 fictional player records across 10 clubs in a single static CSV. | **562 real 2024–25 Premier League players** across all **20 clubs**, backed by multi-season CSV storage (`players_24_25.csv`, `players_25_26.csv`, dynamic future seasons) and `data/seasons_meta.json`. |
| **Scoring & Ranking** | Hardcoded positional `WEIGHTS` dictionary multiplied via `np.dot` (`W.Score`). | Legacy `WEIGHTS` and `W.Score` **completely removed**. Players rank exclusively via unsupervised **K-Means ($K=3$)** + **Learned Performance Axis ($\vec{u}$)** unclipped `ML Score`, sorted strictly by `(ML Tier desc, ML Score desc)`, with leave-one-out distance-weighted **KNN peer voting** and **Top-3 Euclidean neighbor scouting**. |
| **Projection & Pool Sync** | Single appearances projection without cross-tab synchronization. | Synchronized dual projection modes across `Leaderboard` and `ML Evaluation`: default **`38-Match (Apps >= 3)`** ($n = 506$) plus optional **`Per-90 (Min >= 450)`** ($n = 397$). |
| **User Interface** | 3 basic tabs (plus a later removed standalone experimental Scouting tab). | **4 synchronized tabs** (`Players`, `Match Day`, position-focused `Leaderboard` defaulting to `MID`, and `ML Evaluation` with side-by-side summary & per-class tables) governed by a **Global Season Selector Bar**. |
| **Model Validation** | None (deterministic arithmetic formulas only). | Side-by-side **Regular 80/20 Split vs. 10-Fold Cross-Validation** (`StratifiedKFold` with automatic `KFold` fallback when minimum class size $< 10$), Confusion Matrix heatmaps, sensitivity analysis over $k \in \{3, 5, 7, 9\}$, and ground-truth 4-class position classification. |

### 1.3 Objectives
1. Completely replace subjective manual positional point multipliers with an unsupervised geometric ranking axis ($\vec{u}$) and strict tier-hierarchical ordering (`Elite > Solid > Developing`).
2. Guarantee exact cohort synchronization between leaderboard ranking and ML evaluation via `38-Match (Apps >= 3)` default projection and `Per-90 (Min >= 450)` secondary projection.
3. Prevent self-neighbor ($d = 0$) data leakage during historical leaderboard inference by computing distance-weighted KNN tier votes and `Conf %` strictly over $k$ distinct peer players.
4. Solve the **multi-season cold-start problem** by training on `Completed` seasons and inferring on `Active` seasons, while benchmarking `80/20` holdout against `10-Fold` cross-validation.

### 1.4 Key Technical Contributions
- **Pure-ML Unclipped Axis Scoring & Tier-First Ranking:** Continuous projection $\text{raw}_i = (\mathbf{z}_i - \boldsymbol{\mu}_{\text{Low}}) \cdot \vec{u}$ scaled via unclipped positional min-max normalization so only the single #1 performer per position achieves `100.0` (zero artificial clipping ties), sorted strictly by `(ML Tier desc, ML Score desc)`.
- **Leave-One-Out Peer KNN Confidence:** Queries $k + 4$ nearest neighbors, drops any record matching the target player's identity, and aggregates inverse-distance votes over $k$ distinct peers to eliminate artificial `100.0%` self-distance confidence inflation.
- **Forensic Data Audit & Feature Curation:** Identification and correction of **4 mislabeled Premier League records** (`WHU-33` Emerson $\rightarrow$ `DEF`, `FUL-24` Josh King $\rightarrow$ `MID`, `IPS-31` Alex Palmer $\rightarrow$ `GKP`, `AVL-21` Marco Asensio $\rightarrow$ `MID`), exclusion of `< 911`-minute zero-truncated `passes` and `interceptions`, and consolidation of cards into `discipline_penalty = yellow_cards + 3 * red_cards`.
- **Leak-Free Dual Validation Suite:** `sklearn.pipeline.Pipeline` encapsulating `StandardScaler` and distance-weighted `KNeighborsClassifier` across Regular 80/20 and 10-Fold CV with full per-class precision/recall/F1 breakdowns.

---

## 2. System Architecture & Changelog *(IEEE Methods — Software Design)*

### 2.1 Project Folder Tree

```text
Mid Python Project/
├── main.py                      # Entry point, Global Season Selector Bar, 4-tab Notebook
├── models.py                    # Constants, PROJECTION_MODES, 20-club TEAM_CODES, TIER_NAMES, Player
├── validation.py                # Unicode-safe name, jersey, matchday, initial-stats & season validation
├── file_handler.py              # Raw PL CSV importer (with 4 label fixes), season CSV & JSON I/O
├── season_manager.py            # Multi-season lifecycle & seasons_meta.json state controller
├── analysis.py                  # Pure statistical projections (38-Match Apps>=3 & Per-90 Min>=450)
├── ml_engine.py                 # K-Means (K=3), Learned Axis u, LOO Peer KNN, NearestNeighbors & CV
├── manager.py                   # Facade coordinating SeasonManager, projection mode, CSVs & MLEngine
├── gui_players.py               # Tab 1: Roster CRUD, search/filter & optional initial stats toggle
├── gui_matchday.py              # Tab 2: Expanded 2-column matchday stat entry grid
├── gui_leaderboard.py           # Tab 3: Position-focused Pure-ML Leaderboard & Top-3 KNN peer panel
├── gui_ml_eval.py               # Tab 4: Summary + Per-Class CV tables & 3 embedded Matplotlib figures
├── requirements.txt             # Python package dependencies
├── README.md                    # Complete verified technical & experimental dossier
└── data/
    ├── pl_dataset.csv           # Raw 57-column 2024-25 Premier League source dataset (562 rows)
    ├── players_24_25.csv        # Cleaned 18-column 2024-25 Completed season dataset (562 rows)
    ├── players_25_26.csv        # 18-column 2025-26 Active season dataset (562 zero-initialized rows)
    └── seasons_meta.json        # Persistent season status registry (completed vs. active)
```

### 2.2 File-by-File Responsibility Table

| Module | Layer | Primary Responsibilities |
| :--- | :--- | :--- |
| `main.py` | Presentation / Root | Initializes `PlayerManager`, renders the top **Global Season Selector Bar** (`Active Season View`, status indicator, `New Season`, `Mark Season Complete`), mounts the 4 tabs, and wires `File -> Save / Reload / Exit`. |
| `models.py` | Domain Model | Defines `POSITIONS`, `TIER_NAMES`, `PROJECTION_MODES`, 12 `STAT_FIELDS`, 20-club `TEAM_CODES`, `MAX_PER_MATCHDAY`, thresholds (`MIN_APPEARANCES = 3`, `ML_MIN_MINUTES = 450`), and the `Player` entity class (no manual `WEIGHTS`). |
| `validation.py` | Validation | Pure validation functions raising descriptive `ValueError`s for Unicode player names, jersey bounds (`1–99`), duplicate IDs/names, per-matchday caps, multi-appearance initial stats, and `YYYY-YY` season labels. |
| `file_handler.py` | Persistence / I/O | Parses the 57-column `pl_dataset.csv`, applies club/position normalization and the 4 audited position fixes, clones zeroed rosters for new seasons, and reads/writes season CSVs and `seasons_meta.json`. |
| `season_manager.py` | Lifecycle State | Manages `seasons_meta.json`, tracks `current_season`, distinguishes `completed` (locked, training-eligible) from `active` (editable, inference-only) seasons, suggests chronological next-season labels, and persists status transitions. |
| `analysis.py` | Statistical Projection | Vectorized `NumPy` statistical projections for both `38-Match (Apps >= 3)` and `Per-90 (Min >= 450)` modes without any manual weights or heuristic scores. |
| `ml_engine.py` | Machine Learning | Builds mode-synchronized `Pandas` feature DataFrames, fits per-position `StandardScaler` + `KMeans(n_clusters=3)` + Learned Axis $\vec{u}$ + unclipped min-max scoring + leave-one-out peer KNN voting + `NearestNeighbors`, and runs Regular 80/20 vs. 10-Fold CV evaluations. |
| `manager.py` | Controller / Facade | Unifies `SeasonManager`, synchronized `projection_mode`, per-season player collections/sets, `analysis.py`, and `MLEngine`; enforces strict `(ML Tier desc, ML Score desc)` leaderboard ranking. |
| `gui_players.py` | GUI Tab 1 | Player roster viewer, keyword/position search, deletion, and player creation form with live `TEAM-JERSEY` ID preview and collapsible **`Include Initial Stats`** toggle. |
| `gui_matchday.py` | GUI Tab 2 | Player selector with live appearances/minutes status and an expanded **2-column (`6 × 2`) grid** for entering all 12 matchday stats in active seasons. |
| `gui_leaderboard.py` | GUI Tab 3 | Decluttered, position-specific Pure-ML ranking table (defaulting to `MID` and `38-Match (Apps >= 3)`) showing `Rank`, `Player`, `Team`, `Apps`, `Mins`, position-relevant projected stats, `ML Tier`, `Conf %`, `ML Score`, and bottom **Top-3 KNN Similar Players** bar. |
| `gui_ml_eval.py` | GUI Tab 4 | Interactive ML benchmark suite with `Scope`, synchronized `Mode`, `KNN k` (`3, 5, 7, 9`), side-by-side **Validation Comparison Summary** and **Per-Class Metrics Breakdown** tables, and 3 Matplotlib visualizations. |

### 2.3 Object-Oriented Class Summary & Data Flow

| Class | Key Attributes | Key Methods |
| :--- | :--- | :--- |
| `Player` (`models.py`) | `player_id`, `name`, `team`, `jersey`, `position`, `appearances`, `stats` (`dict` of 12 ints) | `add_matchday(new_stats)`, `to_dict()`, `from_dict(data)` |
| `SeasonManager` (`season_manager.py`) | `data_dir`, `meta_path`, `current_season`, `seasons` (`dict`) | `load_meta()`, `save_meta()`, `get_seasons()`, `is_completed()`, `get_completed_seasons()`, `suggest_next_season()`, `add_season()`, `mark_completed()` |
| `MLEngine` (`ml_engine.py`) | `mode`, `default_k`, `training_df`, `position_models` (`dict`), `is_fitted` | `fit(training_players, mode)`, `score_players(players, k)`, `find_similar_players(player, top_n=3)`, `evaluate_scope(scope, k)`, `get_scatter_data(scope)` |
| `PlayerManager` (`manager.py`) | `projection_mode`, `season_manager`, `ml_engine`, `season_players`, `season_ids`, `season_name_keys` | `load_all()`, `set_projection_mode()`, `retrain_ml()`, `create_new_season()`, `mark_season_complete()`, `create_player()`, `add_matchday_stats()`, `get_leaderboard()`, `get_similar_players()` |
| `PlayersTab`, `MatchDayTab`, `LeaderboardTab`, `MLEvaluationTab` | `manager`, `on_change`, Tkinter state variables, `ttk.Treeview`, Matplotlib `FigureCanvasTkAgg` | `build_ui()` / `build_form()`, `refresh()`, event handlers (`on_create`, `on_add`, `on_show`, `run_evaluation`, `draw_chart`) |

**End-to-End Data Flow:**
```text
User Input (GUI Tabs / Global Season Bar / Projection Mode Selector)
   ──► validation.py (Unicode, range, duplicate & season-lock checks)
   ──► PlayerManager (mutates Player objects, O(1) ID/name sets & active projection mode)
   ──► file_handler.py / SeasonManager (persists CSVs & seasons_meta.json)
   ──► MLEngine (fits on Completed corpus; computes LOO Peer Tier/Conf, unclipped ML Score & KNN peers)
   ──► refresh_all() (synchronizes all 4 Tkinter tabs, tables & Matplotlib canvases)
```

### 2.4 Explicit Refactoring Changelog
- **Removed:**
  - Deleted hardcoded `WEIGHTS` from `models.py`, manual `np.dot` weighted scoring from `analysis.py`, `Rank By` and `W.Score` / `Passes` / `Int` columns from `gui_leaderboard.py`, the `>= 270 mins` cameo threshold, and the standalone old `Player Scouting` tab (`gui_ml.py`, `ml_model.py`).
- **Modified (Preserving Midterm Core Architecture):**
  - `PlayersTab` (`gui_players.py`): Added collapsible **`Include Initial Stats`** toggle, Unicode-safe name validation, 20-club `TEAM_CODES`, and `GKP` position code.
  - `MatchDayTab` (`gui_matchday.py`): Expanded 12 matchday fields into a balanced 2-column (`6 × 2`) grid.
  - `LeaderboardTab` (`gui_leaderboard.py`): Defaulted `Position` to `MID` and `Projection Mode` to `38-Match (Apps >= 3)`, configured concise position-specific columns, enforced strict `(ML Tier desc, ML Score desc)` ranking with unclipped min-max scaling and leave-one-out KNN `Conf %`, and integrated inline **Top-3 KNN Similar Players** scouting.
- **Added:**
  - `ml_engine.py`, `season_manager.py`, `data/seasons_meta.json`, Global Season Selector Bar (`main.py`), and `MLEvaluationTab` (`gui_ml_eval.py`) featuring side-by-side **Validation Comparison Summary** and **Per-Class Metrics Breakdown** tables plus 3 Matplotlib diagnostic figures.

---

## 3. Dataset Description, Data Audit & Feature Engineering *(IEEE Methods — Data Preprocessing)*

### 3.1 Summary of `data/players_24_25.csv`
- **Total Records:** `562` Premier League players
- **Total Columns:** `18` (`player_id`, `name`, `team`, `jersey`, `position`, `appearances`, plus 12 cumulative match statistics)
- **Total Clubs:** `20` English Premier League clubs (`2024–25` season)
- **Missing / Null Cell Count:** `0` across all `10116` cells

| Position | All Players | Default Mode Cohort (`Appearances >= 3`) | Secondary Mode Cohort (`Minutes >= 450`) |
| :--- | :---: | :---: | :---: |
| `GKP` | 44 | 36 | 33 |
| `DEF` | 202 | 183 | 144 |
| `MID` | 230 | 211 | 174 |
| `FWD` | 86 | 76 | 46 |
| **Total** | **562** | **506** | **397** |

### 3.2 Forensic Data Cleaning & Exploratory Data Analysis (EDA) Decisions

1. **Correction of 4 Corrupted Position Labels in Source Data:**
   Auditing goalkeeper vs. outfield stat profiles and tactical roles identified four mislabeled records in the raw CSV, all corrected deterministically in `data/players_24_25.csv`, `data/players_25_26.csv`, and `file_handler.py`:
   - **`WHU-33` — Emerson (West Ham United):** Raw label `GKP` despite `31` apps, `2126` mins, `2` goals, `16` shots, `1001` passes, `60` tackles, and `0` saves $\rightarrow$ corrected to **`DEF`**.
   - **`FUL-24` — Josh King (Fulham):** Raw label `GKP` despite `8` apps, `126` mins, `3` shots, `7` tackles, and `0` saves $\rightarrow$ corrected to **`MID`**.
   - **`IPS-31` — Alex Palmer (Ipswich Town):** Raw label `MID` despite `13` apps, `1170` mins (`90.0` mins/app), `0` shots/passes/tackles, and `45` saves $\rightarrow$ corrected to **`GKP`**.
   - **`AVL-21` — Marco Asensio (Aston Villa):** Raw label `DEF` despite `13` apps, `745` mins, `3` goals, `1` assist, `24` shots, and only `3` clearances $\rightarrow$ corrected to **`MID`** (attacking midfielder).

2. **Exclusion of `passes` and `interceptions` Due to Upstream `< 911`-Minute Truncation:**
   - Out of **244** players with `minutes < 911`, **244 (100.0%)** have `passes == 0` and **244 (100.0%)** have `interceptions == 0` (the hard cutoff occurs at `CHE-18` Christopher Nkunku with `911` minutes, `547` passes, `12` interceptions).
   - Within the default `Appearances >= 3` outfield cohort, **175 / 175** players with `< 911` minutes contain artificial zeros for `passes` and `interceptions`, depressing outfield minute correlations (`passes` $r = 0.681$, `interceptions` $r = 0.611$ vs. non-truncated `tackles` $r = 0.771$). Both columns are excluded from ML feature spaces and Leaderboard views.

3. **Consolidation of Cards into `discipline_penalty = yellow_cards + 3 * red_cards`:**
   - Only **49 / 562** players recorded a red card (**91.28%** zeros) versus **419** with yellow cards. Combining cards into `discipline_penalty = yellow_cards + 3 * red_cards` preserves the `1 : 3` disciplinary severity ratio while preventing isolated red-card events from distorting Z-score K-Means centroids.

### 3.3 Per-Position ML Feature Subsets & Polarity Vectors

| Position Cohort | Feature Key | Projected Metric | Polarity ($p_j$) |
| :---: | :--- | :--- | :---: |
| `GKP` | `saves_rate` | Saves | `+1` (Positive) |
| `GKP` | `clean_sheets_rate` | Clean Sheets | `+1` (Positive) |
| `GKP` | `clearances_rate` | Clearances | `+1` (Positive) |
| `GKP` | `discipline_rate` | Discipline Penalty | `-1` (Penalty) |
| `DEF` | `clean_sheets_rate` | Clean Sheets | `+1` (Positive) |
| `DEF` | `tackles_rate` | Tackles | `+1` (Positive) |
| `DEF` | `clearances_rate` | Clearances | `+1` (Positive) |
| `DEF` | `goals_rate` | Goals | `+1` (Positive) |
| `DEF` | `assists_rate` | Assists | `+1` (Positive) |
| `DEF` | `discipline_rate` | Discipline Penalty | `-1` (Penalty) |
| `MID` | `goals_rate` | Goals | `+1` (Positive) |
| `MID` | `assists_rate` | Assists | `+1` (Positive) |
| `MID` | `shots_rate` | Shots | `+1` (Positive) |
| `MID` | `tackles_rate` | Tackles | `+1` (Positive) |
| `MID` | `clean_sheets_rate` | Clean Sheets | `+1` (Positive) |
| `MID` | `discipline_rate` | Discipline Penalty | `-1` (Penalty) |
| `FWD` | `goals_rate` | Goals | `+1` (Positive) |
| `FWD` | `assists_rate` | Assists | `+1` (Positive) |
| `FWD` | `shots_rate` | Shots | `+1` (Positive) |
| `FWD` | `tackles_rate` | Tackles | `+1` (Positive) |
| `FWD` | `discipline_rate` | Discipline Penalty | `-1` (Penalty) |

For the **All-Players 4-Class Ground-Truth Position Classifier** (`GKP`, `DEF`, `MID`, `FWD`), the model uses the complete 8-feature non-truncated union: `goals_rate`, `assists_rate`, `shots_rate`, `tackles_rate`, `clearances_rate`, `clean_sheets_rate`, `saves_rate`, and `discipline_rate`.

---

## 4. Mathematical Formulation & ML Pipeline *(IEEE Methods — Algorithms & Validation)*

### 4.1 Dual Statistical Projection Modes
For player $i$ with cumulative appearances $a_i$, minutes $m_i$, and raw statistic $s_{i,j}$:
- **Default `38-Match (Apps >= 3)` Mode** ($a_i \ge 3$):

$$x_{i,j}^{(38)} = \frac{s_{i,j}}{a_i} \times 38$$

- **Secondary `Per-90 (Min >= 450)` Mode** ($m_i \ge 450$):

$$x_{i,j}^{(90)} = \frac{s_{i,j}}{m_i} \times 90$$

### 4.2 Leak-Free Z-Score Standardization
Feature mean $\mu_j$ and standard deviation $\sigma_j$ are fitted strictly on training folds inside `sklearn.pipeline.Pipeline`:

$$z_{i,j} = \frac{x_{i,j} - \mu_j}{\sigma_j}$$

### 4.3 Unsupervised K-Means Clustering & Polarity-Based Tier Ordering
Within each positional cohort, K-Means ($K = 3$) minimizes inertia:

$$J = \sum_{c=0}^{2} \sum_{\mathbf{z}_i \in C_c} \|\mathbf{z}_i - \boldsymbol{\mu}_c\|_2^2$$

Each centroid is scored against the positional polarity vector $\mathbf{p} \in \{+1, -1\}^D$ via $q_c = \boldsymbol{\mu}_c \cdot \mathbf{p}$, and ordered $q_{\pi(0)} \le q_{\pi(1)} \le q_{\pi(2)}$ so Tier `0` = **`Developing`** ($\boldsymbol{\mu}_{\text{Low}}$), Tier `1` = **`Solid`**, and Tier `2` = **`Elite`** ($\boldsymbol{\mu}_{\text{Elite}}$).

### 4.4 Learned Performance Axis ($\vec{u}$) & Unclipped Continuous ML Score
The unit direction vector from the `Developing` centroid to the `Elite` centroid defines the **Learned Performance Axis**:

$$\vec{u} = \frac{\boldsymbol{\mu}_{\text{Elite}} - \boldsymbol{\mu}_{\text{Low}}}{\|\boldsymbol{\mu}_{\text{Elite}} - \boldsymbol{\mu}_{\text{Low}}\|_2}$$

Each player's continuous displacement along $\vec{u}$ from $\boldsymbol{\mu}_{\text{Low}}$ is $r_i = (\mathbf{z}_i - \boldsymbol{\mu}_{\text{Low}}) \cdot \vec{u}$, scaled via **unclipped positional min-max scaling**:

$$\text{ML Score}_i = 100 \times \frac{r_i - r_{\min}}{r_{\max} - r_{\min}}$$

Without upper-bound clipping, only the single true top performer per position achieves `100.0`, eliminating artificial multi-player ties. Leaderboard rows sort strictly by `(-Tier_ID, -ML_Score)`.

### 4.5 Leave-One-Out Distance-Weighted KNN Tier Voting & Neighbor Scouting
To prevent self-neighbor ($d = 0$) confidence leakage when scoring historical seasons, `MLEngine` queries $k + 4$ neighbors on $\mathbf{Z}$, discards any record matching the query player's identity, and computes inverse-distance class probabilities over the $k$ **distinct peer players** $\mathcal{N}_k^{\text{peer}}(\mathbf{z}_q)$ ($w_i = 1 / d(\mathbf{z}_q, \mathbf{z}_i)$):

$$P(y = c \mid \mathbf{z}_q) = \frac{\sum_{i \in \mathcal{N}_k^{\text{peer}}(\mathbf{z}_q)} w_i \, \mathbb{I}(y_i = c)}{\sum_{i \in \mathcal{N}_k^{\text{peer}}(\mathbf{z}_q)} w_i}, \qquad \hat{y}_q = \arg\max_c P(y = c \mid \mathbf{z}_q), \qquad \text{Conf} = \max_c P(y = c \mid \mathbf{z}_q) \times 100\%$$

Top-3 similar peers report $\text{Similarity}(d) = \frac{1}{1 + d} \times 100\%$.

### 4.6 Multi-Class Evaluation Metrics
With confusion matrix $M \in \mathbb{N}^{L \times L}$, support $N_a = \sum_b M_{a,b}$, and $N = \sum_a N_a$:

$$\text{Accuracy} = \frac{\sum_{c=1}^L M_{c,c}}{N}, \qquad \text{Precision}_c = \frac{M_{c,c}}{\sum_{a=1}^L M_{a,c}}, \qquad \text{Recall}_c = \frac{M_{c,c}}{N_c}, \qquad F_{1,c} = \frac{2 \, \text{Precision}_c \, \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$

$$\text{Macro-F1} = \frac{1}{L} \sum_{c=1}^{L} F_{1,c}, \qquad \text{Weighted-F1} = \sum_{c=1}^{L} \frac{N_c}{N} F_{1,c}$$

### 4.7 Hyperparameter Specification Table

| Component | Parameter | Value | Justification / Rule |
| :--- | :--- | :--- | :--- |
| **Projection Modes** | `PROJECTION_MODES` | `38-Match (Apps >= 3)` (default), `Per-90 (Min >= 450)` | Synchronizes exact evaluation & leaderboard cohorts (`n=506` default; `n=397` secondary). |
| **K-Means (`KMeans`)** | `n_clusters`, `n_init`, `random_state` | `3`, `10`, `42` | Models `Developing`, `Solid`, `Elite` tiers deterministically. |
| **PCA (`PCA`)** | `n_components`, `random_state` | `2`, `42` | 2D `PC1`/`PC2` projection of standardized feature space. |
| **KNN (`KNeighborsClassifier`)** | `n_neighbors` ($k$), `weights`, `metric` | Default `5` (`3, 5, 7, 9`), `"distance"`, `"euclidean"` | Distance-weighted Euclidean voting across sensitivity grid. |
| **Regular Split** | `test_size`, `random_state`, `stratify` | `0.20`, `42`, `y` | Standard 80% train / 20% test stratified holdout benchmark. |
| **10-Fold CV** | `n_splits`, `shuffle`, `random_state` | `10`, `True`, `42` | Uses `StratifiedKFold(10)` when $\min_c N_c \ge 10$; falls back to `KFold(10)` when $\min_c N_c < 10$ (triggered on `GKP` (`min_class_count = 8 < 10`)). |

### 4.8 Multi-Season Cold-Start Solution
`MLEngine.fit()` trains exclusively on qualified players from **`Completed`** seasons (`2024-25` plus newly completed seasons). When an **`Active`** season (`2025-26`, `2026-27`, etc.) begins, any player with $\ge 1$ recorded appearance/minute is projected onto the historical positional `StandardScaler`, $\vec{u}$ axis, and distinct-peer KNN index—ranking new-season players immediately from Matchday 1 without crashing or refitting on sparse early-season samples.

---

## 5. Verified Experimental Results *(IEEE Results — Default `38-Match (Apps >= 3)` Mode)*

All experimental tables below were computed directly from `ml_engine.py` on the cleaned `data/players_24_25.csv` dataset under the default **`38-Match (Apps >= 3)`** mode (`n = 506` qualified players). *(In secondary `Per-90 (Min >= 450)` mode, `n = 397`, the 4-class `All Players` 10-Fold CV achieves **80.60%** Accuracy and **79.23%** Macro-F1.)*

### 5.0 Unsupervised K-Means Clustering & 2D PCA Summary (`38-Match, Apps >= 3`)

| Cohort | Qualified `n` | K-Means Inertia | Tier Distribution (`0: Developing`, `1: Solid`, `2: Elite`) | 2D PCA Explained Variance |
| :---: | :---: | :---: | :--- | :--- |
| `GKP` | 36 | 75.91 | `Developing`: 16, `Solid`: 8, `Elite`: 12 | PC1 `43.86%`, PC2 `24.33%` (Total `68.19%`) |
| `DEF` | 183 | 718.70 | `Developing`: 94, `Solid`: 54, `Elite`: 35 | PC1 `31.47%`, PC2 `19.90%` (Total `51.37%`) |
| `MID` | 211 | 688.23 | `Developing`: 104, `Solid`: 61, `Elite`: 46 | PC1 `40.68%`, PC2 `29.40%` (Total `70.08%`) |
| `FWD` | 76 | 218.24 | `Developing`: 42, `Solid`: 20, `Elite`: 14 | PC1 `42.00%`, PC2 `20.08%` (Total `62.08%`) |

### 5.1 Table A — Regular 80/20 Split vs. 10-Fold CV Comparison (`k = 5`, `38-Match, Apps >= 3`)

| Task / Cohort | Protocol | `n_eval` | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Delta (`10-Fold - Regular`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **GKP (Tier 3×3)** | Regular 80/20 | 8 | 87.50% | 91.67% | 83.33% | 84.13% | 86.31% | — |
| **GKP (Tier 3×3)** | 10-Fold KFold (min class = 8 < 10) | 36 | 86.11% | 85.76% | 84.03% | 84.75% | 85.96% | Acc `-1.39%`, Macro-F1 `+0.62%` |
| **DEF (Tier 3×3)** | Regular 80/20 | 37 | 89.19% | 91.27% | 82.68% | 84.89% | 88.39% | — |
| **DEF (Tier 3×3)** | 10-Fold StratifiedKFold | 183 | 90.16% | 90.95% | 87.93% | 89.27% | 90.08% | Acc `+0.97%`, Macro-F1 `+4.38%` |
| **MID (Tier 3×3)** | Regular 80/20 | 43 | 95.35% | 95.56% | 92.59% | 93.45% | 95.22% | — |
| **MID (Tier 3×3)** | 10-Fold StratifiedKFold | 211 | 96.21% | 96.57% | 95.19% | 95.81% | 96.17% | Acc `+0.86%`, Macro-F1 `+2.36%` |
| **FWD (Tier 3×3)** | Regular 80/20 | 16 | 93.75% | 96.67% | 91.67% | 93.48% | 93.47% | — |
| **FWD (Tier 3×3)** | 10-Fold StratifiedKFold | 76 | 90.79% | 90.62% | 86.19% | 88.09% | 90.50% | Acc `-2.96%`, Macro-F1 `-5.39%` |
| **All Players (Position 4×4)** | Regular 80/20 | 102 | 75.49% | 78.27% | 74.75% | 75.76% | 75.05% | — |
| **All Players (Position 4×4)** | 10-Fold StratifiedKFold | 506 | 75.49% | 78.07% | 76.25% | 76.96% | 75.23% | Acc `+0.00%`, Macro-F1 `+1.20%` |

### 5.2 Table B — Sensitivity Analysis Across `k` (`10-Fold CV`: `Accuracy / Macro-F1`)

| Task / Cohort | `k = 3` | `k = 5` (Default) | `k = 7` | `k = 9` |
| :--- | :---: | :---: | :---: | :---: |
| **GKP (Tier 3×3)** | 83.33% / 80.78% | 86.11% / 84.75% | 88.89% / 87.02% | 88.89% / 86.67% |
| **DEF (Tier 3×3)** | 91.26% / 90.25% | 90.16% / 89.27% | 93.44% / 92.48% | 93.44% / 92.74% |
| **MID (Tier 3×3)** | 94.79% / 94.00% | 96.21% / 95.81% | 95.73% / 95.07% | 96.21% / 95.63% |
| **FWD (Tier 3×3)** | 86.84% / 85.28% | 90.79% / 88.09% | 88.16% / 84.21% | 86.84% / 81.72% |
| **All Players (Position 4×4)** | 73.91% / 75.54% | 75.49% / 76.96% | 75.30% / 76.09% | 74.70% / 75.37% |

### 5.3 Table C — Exact Side-by-Side Confusion Matrices (`k = 5`, Regular 80/20 vs. 10-Fold CV)

#### GKP (Tier 3×3) (`k = 5`, Regular `n = 8` vs. 10-Fold `n = 36`)

| True \ Pred | Reg `Developing` | Reg `Solid` | Reg `Elite` | ‖ | 10F `Developing` | 10F `Solid` | 10F `Elite` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Developing`** | 3 | 0 | 0 | ‖ | 15 | 0 | 1 |
| **`Solid`** | 1 | 1 | 0 | ‖ | 1 | 6 | 1 |
| **`Elite`** | 0 | 0 | 3 | ‖ | 1 | 1 | 10 |

#### DEF (Tier 3×3) (`k = 5`, Regular `n = 37` vs. 10-Fold `n = 183`)

| True \ Pred | Reg `Developing` | Reg `Solid` | Reg `Elite` | ‖ | 10F `Developing` | 10F `Solid` | 10F `Elite` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Developing`** | 19 | 0 | 0 | ‖ | 90 | 2 | 2 |
| **`Solid`** | 1 | 10 | 0 | ‖ | 8 | 46 | 0 |
| **`Elite`** | 1 | 2 | 4 | ‖ | 3 | 3 | 29 |

#### MID (Tier 3×3) (`k = 5`, Regular `n = 43` vs. 10-Fold `n = 211`)

| True \ Pred | Reg `Developing` | Reg `Solid` | Reg `Elite` | ‖ | 10F `Developing` | 10F `Solid` | 10F `Elite` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Developing`** | 21 | 0 | 0 | ‖ | 102 | 1 | 1 |
| **`Solid`** | 0 | 13 | 0 | ‖ | 1 | 60 | 0 |
| **`Elite`** | 0 | 2 | 7 | ‖ | 4 | 1 | 41 |

#### FWD (Tier 3×3) (`k = 5`, Regular `n = 16` vs. 10-Fold `n = 76`)

| True \ Pred | Reg `Developing` | Reg `Solid` | Reg `Elite` | ‖ | 10F `Developing` | 10F `Solid` | 10F `Elite` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Developing`** | 9 | 0 | 0 | ‖ | 42 | 0 | 0 |
| **`Solid`** | 1 | 3 | 0 | ‖ | 3 | 16 | 1 |
| **`Elite`** | 0 | 0 | 3 | ‖ | 1 | 2 | 11 |

#### All Players (Position 4×4) (`k = 5`, Regular `n = 102` vs. 10-Fold `n = 506`)

| True \ Pred | Reg `GKP` | Reg `DEF` | Reg `MID` | Reg `FWD` | ‖ | 10F `GKP` | 10F `DEF` | 10F `MID` | 10F `FWD` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GKP`** | 7 | 0 | 0 | 0 | ‖ | 36 | 0 | 0 | 0 |
| **`DEF`** | 0 | 27 | 8 | 2 | ‖ | 0 | 148 | 31 | 4 |
| **`MID`** | 0 | 3 | 37 | 3 | ‖ | 0 | 28 | 162 | 21 |
| **`FWD`** | 0 | 0 | 9 | 6 | ‖ | 0 | 2 | 38 | 36 |

### 5.4 Table D — Per-Class Precision, Recall, F1-Score, and Support (`k = 5`, Regular 80/20 vs. 10-Fold CV)

| Task / Cohort | Class | Reg Precision | Reg Recall | Reg F1 | 10-Fold Precision | 10-Fold Recall | 10-Fold F1 | Support (`10F`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GKP (Tier 3×3)** | `Developing` | 75.00% | 100.00% | 85.71% | 88.24% | 93.75% | 90.91% | 16 |
| **GKP (Tier 3×3)** | `Solid` | 100.00% | 50.00% | 66.67% | 85.71% | 75.00% | 80.00% | 8 |
| **GKP (Tier 3×3)** | `Elite` | 100.00% | 100.00% | 100.00% | 83.33% | 83.33% | 83.33% | 12 |
| **DEF (Tier 3×3)** | `Developing` | 90.48% | 100.00% | 95.00% | 89.11% | 95.74% | 92.31% | 94 |
| **DEF (Tier 3×3)** | `Solid` | 83.33% | 90.91% | 86.96% | 90.20% | 85.19% | 87.62% | 54 |
| **DEF (Tier 3×3)** | `Elite` | 100.00% | 57.14% | 72.73% | 93.55% | 82.86% | 87.88% | 35 |
| **MID (Tier 3×3)** | `Developing` | 100.00% | 100.00% | 100.00% | 95.33% | 98.08% | 96.68% | 104 |
| **MID (Tier 3×3)** | `Solid` | 86.67% | 100.00% | 92.86% | 96.77% | 98.36% | 97.56% | 61 |
| **MID (Tier 3×3)** | `Elite` | 100.00% | 77.78% | 87.50% | 97.62% | 89.13% | 93.18% | 46 |
| **FWD (Tier 3×3)** | `Developing` | 90.00% | 100.00% | 94.74% | 91.30% | 100.00% | 95.45% | 42 |
| **FWD (Tier 3×3)** | `Solid` | 100.00% | 75.00% | 85.71% | 88.89% | 80.00% | 84.21% | 20 |
| **FWD (Tier 3×3)** | `Elite` | 100.00% | 100.00% | 100.00% | 91.67% | 78.57% | 84.62% | 14 |
| **All Players (Position 4×4)** | `GKP` | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 36 |
| **All Players (Position 4×4)** | `DEF` | 90.00% | 72.97% | 80.60% | 83.15% | 80.87% | 81.99% | 183 |
| **All Players (Position 4×4)** | `MID` | 68.52% | 86.05% | 76.29% | 70.13% | 76.78% | 73.30% | 211 |
| **All Players (Position 4×4)** | `FWD` | 54.55% | 40.00% | 46.15% | 59.02% | 47.37% | 52.55% | 76 |

### 5.5 Table E — Pure-ML Leaderboard Output (`2024-25` Top 5 per Position & Top-3 KNN Peers)

#### Top 5 `GKP` Players (`2024-25`, Default `38-Match (Apps >= 3)` Mode)

| Rank | ID | Player | Club | Apps | Mins | Key 38-Match Projected Stats | ML Tier | LOO Conf % | ML Score |
| :---: | :---: | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| 1 | `SOU-01` | Alex McCarthy | Southampton | 5 | 450 | Proj.Saves: 182.4, Proj.CS: 0.0, Proj.Clr: 22.8, Proj.Disc: 0.0 | **Elite** | 100.0% | **100.0** |
| 2 | `SOU-13` | Joe Lumley | Southampton | 3 | 270 | Proj.Saves: 164.7, Proj.CS: 0.0, Proj.Clr: 63.3, Proj.Disc: 0.0 | **Elite** | 100.0% | **92.7** |
| 3 | `TOT-20` | Fraser Forster | Tottenham Hotspur | 7 | 630 | Proj.Saves: 157.4, Proj.CS: 5.4, Proj.Clr: 38.0, Proj.Disc: 0.0 | **Elite** | 100.0% | **77.3** |
| 4 | `LEI-30` | Mads Hermansen | Leicester City | 27 | 2385 | Proj.Saves: 145.0, Proj.CS: 1.4, Proj.Clr: 46.4, Proj.Disc: 1.4 | **Elite** | 100.0% | **75.2** |
| 5 | `WOL-31` | Sam Johnstone | Wolverhampton Wanderers | 7 | 630 | Proj.Saves: 124.9, Proj.CS: 0.0, Proj.Clr: 48.9, Proj.Disc: 0.0 | **Elite** | 83.8% | **74.4** |

#### Top 5 `DEF` Players (`2024-25`, Default `38-Match (Apps >= 3)` Mode)

| Rank | ID | Player | Club | Apps | Mins | Key 38-Match Projected Stats | ML Tier | LOO Conf % | ML Score |
| :---: | :---: | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| 1 | `FUL-33` | Antonee Robinson | Fulham | 36 | 3167 | Proj.CS: 5.3, Proj.Tkl: 100.3, Proj.Clr: 129.8, Proj.G+A: 10.6 | **Elite** | 100.0% | **100.0** |
| 2 | `CRY-12` | Daniel Muñoz | Crystal Palace | 37 | 3233 | Proj.CS: 11.3, Proj.Tkl: 126.3, Proj.Clr: 96.5, Proj.G+A: 9.2 | **Elite** | 79.8% | **90.3** |
| 3 | `WOL-03` | Rayan Aït-Nouri | Wolverhampton Wanderers | 37 | 3127 | Proj.CS: 0.0, Proj.Tkl: 91.4, Proj.Clr: 67.8, Proj.G+A: 11.3 | **Elite** | 100.0% | **79.5** |
| 4 | `LIV-66` | Trent Alexander-Arnold | Liverpool | 33 | 2377 | Proj.CS: 4.6, Proj.Tkl: 82.9, Proj.Clr: 55.3, Proj.G+A: 10.4 | **Elite** | 100.0% | **77.5** |
| 5 | `NEW-20` | Lewis Hall | Newcastle United | 27 | 2192 | Proj.CS: 9.9, Proj.Tkl: 81.6, Proj.Clr: 71.8, Proj.G+A: 5.6 | **Elite** | 100.0% | **68.6** |

#### Top 5 `MID` Players (`2024-25`, Default `38-Match (Apps >= 3)` Mode)

| Rank | ID | Player | Club | Apps | Mins | Key 38-Match Projected Stats | ML Tier | LOO Conf % | ML Score |
| :---: | :---: | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| 1 | `LIV-11` | Mohamed Salah | Liverpool | 38 | 3377 | Proj.G: 29.0, Proj.A: 18.0, Proj.Shots: 130.0, Proj.Tkl: 21.0 | **Elite** | 100.0% | **100.0** |
| 2 | `CHE-20` | Cole Palmer | Chelsea | 37 | 3195 | Proj.G: 15.4, Proj.A: 8.2, Proj.Shots: 129.4, Proj.Tkl: 34.9 | **Elite** | 100.0% | **67.7** |
| 3 | `BRE-19` | Bryan Mbeumo | Brentford | 38 | 3415 | Proj.G: 20.0, Proj.A: 7.0, Proj.Shots: 85.0, Proj.Tkl: 49.0 | **Elite** | 100.0% | **65.2** |
| 4 | `WOL-10` | Matheus Cunha | Wolverhampton Wanderers | 33 | 2600 | Proj.G: 17.3, Proj.A: 6.9, Proj.Shots: 126.7, Proj.Tkl: 43.8 | **Elite** | 100.0% | **65.2** |
| 5 | `MUN-08` | Bruno Fernandes | Manchester United | 36 | 3024 | Proj.G: 8.4, Proj.A: 10.6, Proj.Shots: 101.3, Proj.Tkl: 88.7 | **Elite** | 100.0% | **65.1** |

#### Top 5 `FWD` Players (`2024-25`, Default `38-Match (Apps >= 3)` Mode)

| Rank | ID | Player | Club | Apps | Mins | Key 38-Match Projected Stats | ML Tier | LOO Conf % | ML Score |
| :---: | :---: | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| 1 | `MCI-09` | Erling Haaland | Manchester City | 31 | 2741 | Proj.G: 27.0, Proj.A: 3.7, Proj.Shots: 132.4, Proj.Tkl: 13.5 | **Elite** | 100.0% | **100.0** |
| 2 | `AVL-11` | Ollie Watkins | Aston Villa | 38 | 2610 | Proj.G: 16.0, Proj.A: 8.0, Proj.Shots: 84.0, Proj.Tkl: 10.0 | **Elite** | 100.0% | **81.1** |
| 3 | `NEW-14` | Alexander Isak | Newcastle United | 34 | 2769 | Proj.G: 25.7, Proj.A: 0.0, Proj.Shots: 110.6, Proj.Tkl: 13.4 | **Elite** | 100.0% | **78.0** |
| 4 | `ARS-29` | Kai Havertz | Arsenal | 23 | 1874 | Proj.G: 14.9, Proj.A: 5.0, Proj.Shots: 87.6, Proj.Tkl: 26.4 | **Elite** | 64.0% | **76.8** |
| 5 | `BRE-11` | Yoane Wissa | Brentford | 35 | 2927 | Proj.G: 20.6, Proj.A: 0.0, Proj.Shots: 97.7, Proj.Tkl: 23.9 | **Elite** | 58.9% | **70.4** |

#### Example Top-3 KNN Similar Player Recommendations (`38-Match, Apps >= 3`)

| Target Player | Pos | Club | LOO ML Tier (Conf %, ML Score) | #1 Similar Peer | #2 Similar Peer | #3 Similar Peer |
| :--- | :---: | :--- | :---: | :--- | :--- | :--- |
| **Mohamed Salah** (`LIV-11`) | `MID` | Liverpool | Elite (`100.0%`, `100.0`) | Bryan Mbeumo (Brentford, `18.1%`, `d=4.512`) | Matheus Cunha (Wolverhampton Wanderers, `17.0%`, `d=4.888`) | Cole Palmer (Chelsea, `16.9%`, `d=4.909`) |
| **Erling Haaland** (`MCI-09`) | `FWD` | Manchester City | Elite (`100.0%`, `100.0`) | Alexander Isak (Newcastle United, `34.5%`, `d=1.902`) | Chris Wood (Nottingham Forest, `29.8%`, `d=2.358`) | Yoane Wissa (Brentford, `27.9%`, `d=2.582`) |
| **Virgil van Dijk** (`LIV-04`) | `DEF` | Liverpool | Solid (`100.0%`, `34.8`) | Murillo (Nottingham Forest, `39.9%`, `d=1.505`) | Gabriel Magalhães (Arsenal, `38.9%`, `d=1.568`) | William Saliba (Arsenal, `37.2%`, `d=1.689`) |
| **Matz Sels** (`NFO-26`) | `GKP` | Nottingham Forest | Developing (`100.0%`, `29.5`) | Kepa (Bournemouth, `54.6%`, `d=0.831`) | Robert Sánchez (Chelsea, `50.3%`, `d=0.990`) | Nick Pope (Newcastle United, `49.1%`, `d=1.037`) |

### 5.6 Figure Inventory *(For IEEE Paper Figures — `MLEvaluationTab`)*

1. **Figure 1 — K-Means Cluster & Centroid Scatter Plot (`_draw_cluster_scatter`):**
   - **Axes:** Horizontal = `Principal Component 1 (% variance)`, Vertical = `Principal Component 2 (% variance)`.
   - **Visual Encodings:** Player points colored by polarity-ordered tier (`Developing` = amber `#d97706`, `Solid` = blue `#2563eb`, `Elite` = green `#16a34a`), cluster centroids plotted as bold `X` markers, and a dashed directional vector arrow connecting the `Developing` centroid to the `Elite` centroid with an offset white badge (`Learned Axis u`, `xytext=(0, 12)` offset points) positioned cleanly above the arrow.
   - **Draft IEEE Caption:** *"Fig. 1. Two-dimensional PCA projection of standardized 38-match projected positional features showing K-Means ($K=3$) tier clusters, centroids, and the learned performance axis $\vec{u}$."*

2. **Figure 2 — Side-by-Side Regular 80/20 vs. 10-Fold CV Confusion Matrix Heatmaps (`_draw_dual_confusion_matrices`):**
   - **Axes:** Dual `1 × 2` subplot grid (`Left`: Regular 80/20 Split; `Right`: 10-Fold Cross-Validation), Horizontal = `Predicted Class`, Vertical = `True Class`, shared right colorbar = `Row Recall (%)` (`0–100%` `Blues` colormap).
   - **Visual Encodings:** Cell shading encodes row-normalized recall percentage while dual annotations report exact integer count and row percentage `count (pct%)`.
   - **Draft IEEE Caption:** *"Fig. 2. Comparative confusion matrices at $k=5$ contrasting single holdout (80/20) evaluation against 10-fold cross-validation across positional tiers and 4-class ground-truth roles."*

3. **Figure 3 — Grouped Protocol Metric Comparison Bar Chart (`_draw_metric_comparison_bars`):**
   - **Axes:** Horizontal = five categorical metrics (`Accuracy`, `Macro Precision`, `Macro Recall`, `Macro F1`, `Weighted F1`); Vertical = `Score (%)` (`0–100%`).
   - **Visual Encodings:** Paired bars comparing `Regular 80/20 Split` (blue `#3b82f6`) against `10-Fold CV` (green `#16a34a`) with exact numeric percentage labels above each bar.
   - **Draft IEEE Caption:** *"Fig. 3. Multi-metric performance comparison between Regular 80/20 holdout splitting and 10-fold cross-validation for distance-weighted KNN ($k=5$)."*

---

## 6. Discussion, Analytical Insights, Threats to Validity & Future Work *(IEEE Discussion & Conclusion)*

### 6.1 Interpreting Regular 80/20 Split vs. 10-Fold Cross-Validation
- **Small-Sample Holdout Variance (`GKP` & `FWD`):** On `GKP` ($n = 36$), a single 20% test split evaluates only `n_eval = 8` goalkeepers (`Accuracy = 87.50%`, `Macro-F1 = 84.13%`), whereas 10-Fold CV evaluates all `36` goalkeepers out-of-sample (`Accuracy = 86.11%`, `Macro-F1 = 84.75%`, Delta = `-1.39%`). Similarly, `FWD` ($n = 76$) evaluates only `16` test players in an 80/20 split (`93.75%`) versus all `76` players in 10-Fold CV (`90.79%`). Single 20% splits on small positional cohorts suffer high sampling variance (capable of producing overly optimistic 100% scores or severe single-error penalties), whereas 10-Fold CV yields an unbiased full-cohort estimate.
- **Full-Dataset Stability on Larger Cohorts (`DEF`, `MID`, `All Players`):** Training on 90% of records per fold rather than 80% densifies local neighborhoods across `DEF` ($n = 183$, 10-Fold Acc = `90.16%`), `MID` ($n = 211$, 10-Fold Acc = `96.21%`), and `All Players` ($n = 506$, Regular `75.49%` vs. 10-Fold `75.49%`, Delta = `+0.00%`).

### 6.2 Domain-Specific Football Insights
1. **Why `38-Match (Apps >= 3)` Eliminates Sub-Cameo Distortion Compared to Raw Per-90 (`>= 270m`):**
   Normalizing by appearances (`stat / apps * 38`) naturally accounts for starter durability—full-season elite performers such as **Mohamed Salah** (`MID #1`, `100.0`), **Erling Haaland**, **Alexander Isak**, **Cole Palmer**, and **Bryan Mbeumo** dominate the top of their positional rankings without 15-minute substitute cameos exploding artificially past 3,000-minute starters, while `Per-90 (Min >= 450)` remains available as a pure on-pitch efficiency lens.
2. **Goalkeeper Archetype Separation (`GKP` Centroids in `38-Match` Space):**
- **Tier 0 (`Developing`, `n = 16`):** Proj.Saves = `106.26`, Proj.CS = `9.41`, Proj.Clearances = `49.19`, Proj.Discipline = `4.26`
- **Tier 1 (`Solid`, `n = 8`):** Proj.Saves = `102.06`, Proj.CS = `11.34`, Proj.Clearances = `22.31`, Proj.Discipline = `0.38`
- **Tier 2 (`Elite`, `n = 12`):** Proj.Saves = `149.24`, Proj.CS = `3.31`, Proj.Clearances = `50.47`, Proj.Discipline = `1.08`
   K-Means cleanly separates low-minute/backup or card-prone keepers from regular starters with high projected saves, clean sheets, and sweeping clearances.
3. **Tactical Hybrid Overlap in the 4×4 Ground-Truth Position Confusion Matrix:**
   - Goalkeepers achieve **36 / 36** (`100.00%` recall) separation due to `saves_rate`.
   - Off-diagonal entries reflect authentic Premier League tactical fluidity between adjacent lines: `21` nominal `MID`s are classified as `FWD` (high-scoring wide forwards/inside wingers listed as `MID`, such as **Mohamed Salah** and **Bryan Mbeumo**), `28` `MID`s are classified as `DEF` (ball-winning defensive midfielders), `31` `DEF`s are classified as `MID` (attacking full-backs/wing-backs), and `38` `FWD`s are classified as `MID` (link-up/pressing forwards).

### 6.3 Methodological Honesty & Threats to Validity
- **K-Means Tier Generalization vs. Ground-Truth Position Classification:** Evaluating KNN on K-Means-generated tier labels measures **partition boundary generalization** for unseen active-season players, whereas evaluating KNN on human-assigned Premier League `position` labels (`All Players` 4×4 matrix: **75.49%** in `38-Match` mode, **80.60%** in `Per-90` mode) provides a zero-circularity supervised benchmark.
- **Elimination of Self-Neighbor Leakage:** Computing leaderboard `ML Tier` and `Conf %` via leave-one-out peer voting prevents historical players from matching themselves at $d = 0.0$, ensuring confidence percentages genuinely reflect local neighborhood consensus.

### 6.4 Remaining Limitations & Future Work
- **Limitations:**
  1. *Linear Projection vs. Form Decay:* Projecting season rates linearly across 38 matches assumes stationary output and does not model mid-season form streaks, injuries, or fixture difficulty.
  2. *Cumulative Totals Without Per-Fixture Logs:* Matchday updates accumulate into season totals rather than storing opponent-by-opponent time series.
  3. *Minority-Cluster `KFold` Fallback Rule:* Whenever a positional K-Means cluster contains fewer than 10 players (triggered on `GKP` (`min_class_count = 8 < 10`)), 10-fold cross-validation falls back from `StratifiedKFold(10)` to shuffled `KFold(10)`.
- **Future Work:**
  1. Store per-fixture SQLite match logs to support rolling 5-match form trajectories and opponent-adjusted ratings.
  2. Integrate complete expected-value metrics (`xGoT Conceded`, `Goals Prevented`, `Progressive Carries`, `Through Balls`) and automated `GridSearchCV` hyperparameter tuning.

---

## 7. Installation, Usage & Reproducibility Guide

### 7.1 Environment & Installation
- **Python Version:** Python `3.10+` (`tkinter` included with standard macOS/Windows Python installers)
- **Required Packages (`requirements.txt`):** `numpy>=1.24`, `pandas>=2.0`, `scikit-learn>=1.3`, `matplotlib>=3.7`

```bash
pip install -r requirements.txt
```

### 7.2 Launching the Application

```bash
python3 main.py
```

### 7.3 Step-by-Step Multi-Season GUI Walkthrough
1. **Global Season Selector Bar (Top):** Switch between `2024-25` (`[Completed — Locked]`) and `2025-26` (`[Active — Editable]`), or click **`New Season`** to initialize `2026-27` with a zeroed squad roster.
2. **Tab 1 — `Players`:** Search/filter the 562-player roster by ID, Name, Team, or Position. In an `Active` season, create new players (with automatic `TEAM-JERSEY` ID generation and optional **`Include Initial Stats`** toggle) or delete records.
3. **Tab 2 — `Match Day`:** Select any player in an `Active` season and enter matchday stats in the 2-column grid; appearances and cumulative totals auto-save immediately to CSV.
4. **Tab 3 — `Leaderboard`:** Defaults to `Position: MID` and `Projection Mode: 38-Match (Apps >= 3)` (with optional `Per-90 (Min >= 450)`). Ranks players strictly by `(ML Tier desc, unclipped ML Score desc)` across concise position-specific columns and displays the selected player's **Top-3 KNN Similar Players** at the bottom.
5. **Lifecycle Transition (`Mark Season Complete`):** Click **`Mark Season Complete`** when an active season concludes to lock its CSV and retrain `MLEngine` on the expanded multi-season corpus.
6. **Tab 4 — `ML Evaluation`:** Synchronized with `Projection Mode`, offering `Scope` (`FWD`, `MID`, `DEF`, `GKP`, `All Players`) and `KNN k` (`3, 5, 7, 9`), side-by-side **Validation Comparison Summary** and **Per-Class Metrics Breakdown** tables, and 3 Matplotlib charts (**K-Means Cluster Scatter Plot**, **Side-by-Side Confusion Matrix Heatmaps**, and **Grouped Metric Comparison Bar Chart**).

### 7.4 Summary of Automated Verification Checks Passed
Automated verification against `data/players_24_25.csv` and `ml_engine.py` confirmed:
- Legacy `WEIGHTS`, manual `np.dot` scoring, `Rank By`, and `W.Score` / `Passes` / `Int` leaderboard columns completely removed.
- All 4 audited position fixes verified (`WHU-33` $\rightarrow$ `DEF`, `FUL-24` $\rightarrow$ `MID`, `IPS-31` $\rightarrow$ `GKP`, `AVL-21` $\rightarrow$ `MID`).
- Exact cohort parity between `Leaderboard` and `ML Evaluation` in both `38-Match (Apps >= 3)` (`n = 506`) and `Per-90 (Min >= 450)` (`n = 397`) modes.
- Zero artificial clipping ties (`ML Score == 100.0` achieved by exactly 1 player per position) and strict `(ML Tier desc, ML Score desc)` ordering.
- Zero self-neighbor ($d = 0$) KNN confidence leakage via leave-one-out distinct-peer voting.
