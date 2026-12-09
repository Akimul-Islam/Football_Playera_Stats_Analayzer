# Premier League Player Performance Analyzer — Complete Technical Documentation (IEEE Report Source)

This document provides the complete architectural, mathematical, algorithmic, dataset, and GUI specification of the **Premier League Player Performance Analyzer** desktop application. It is structured so that an AI assistant or author can directly generate a formal **IEEE-format technical paper or university project report** with full fidelity to the actual codebase.

---

## 1. Project Overview & Problem Statement

### 1.1 Title
**Premier League Player Performance Analyzer: A Multi-Season Statistical Ranking and Machine Learning Scouting System**

### 1.2 Problem Statement
Evaluating football players across different tactical positions using raw cumulative statistics introduces two major biases:
1. **Playing-Time Bias:** Players with fewer appearances or minutes appear artificially weaker than full-season starters, even when their per-minute output is superior.
2. **Positional Bias:** Goalkeepers, defenders, midfielders, and forwards contribute to matches through fundamentally different statistical actions (e.g., saves and clean sheets vs. shots and goals), making single-formula comparisons inaccurate.

Additionally, traditional leaderboards only answer *"who performed best?"* and cannot answer deeper scouting questions such as *"which same-position players have a statistically similar playing profile?"*, *"what tactical archetypes exist within a position?"*, or *"how distinctly do per-appearance metrics separate nominal positions?"*

### 1.3 Objectives
1. Provide a persistent, multi-season desktop player management and matchday tracking system (`2024-25` historical baseline and `2025-26` live editable season).
2. Rank players fairly using Per-90 statistical normalization, 38-match linear projection (`3420` minutes), position-specific weighted dot-product scoring, and normalized positional ratings (`0–100`).
3. Implement a modular **Machine Learning Player Scouting** subsystem powered by `pandas` and `scikit-learn` integrating three distinct algorithms:
   - **Unsupervised K-Nearest Neighbors (`NearestNeighbors`)** for same-position player similarity scouting with user-selectable odd $K \in \{1, 3, 5, 7, 9\}$.
   - **Unsupervised K-Means Clustering (`KMeans`) with Principal Component Analysis (`PCA`)** for within-position tactical archetype discovery and 2D visualization.
   - **Supervised KNN Position Classification (`KNeighborsClassifier`)** evaluated via leak-free cross-validation to produce a $4 \times 4$ Confusion Matrix and per-position precision, recall, and F1-score metrics.
4. Present all analytical outputs in a clean, responsive **Tkinter + Matplotlib** desktop interface that prioritizes direct statistical tables and interactive visualizations over verbose explanatory text.

---

## 2. Technology Stack & Software Dependencies

| Category | Library / Module | Purpose in System |
| :--- | :--- | :--- |
| Programming Language | Python 3.10+ | Core application runtime |
| Standard Library | `os`, `csv`, `tkinter`, `tkinter.ttk`, `tkinter.messagebox` | File paths, CSV persistence, desktop GUI widgets and dialogs |
| Numerical Computing | `numpy` (`>=1.24`) | Vectorized stat arrays, dot-product weighted scoring, percentile normalization, matrix math |
| Tabular Data Analysis | `pandas` (`>=2.0`) | Per-appearance feature DataFrames, filtering, `groupby` cluster centroid profiling |
| Machine Learning | `scikit-learn` (`>=1.3`) | `StandardScaler`, `NearestNeighbors`, `KMeans`, `PCA`, `KNeighborsClassifier`, `Pipeline`, `StratifiedKFold`, `LeaveOneOut`, `cross_val_predict`, `confusion_matrix`, `accuracy_score`, `precision_recall_fscore_support` |
| Data Visualization | `matplotlib` (`>=3.7`) | Embedded Tkinter `FigureCanvasTkAgg` plots: Polar Radar Chart, 2D PCA Cluster Scatter Plot, and $4 \times 4$ Confusion Matrix Heatmap |

Dependencies are listed in `requirements.txt`.

---

## 3. System Architecture & Module Breakdown

The application follows a **layered modular architecture** separating domain models, input validation, CSV persistence, statistical projection, machine learning pipelines, application state management, and GUI presentation into 11 Python modules:

```text
+-------------------------------------------------------------------------+
|                           GUI Layer (Tkinter)                           |
|  main.py  -->  gui_players.py | gui_matchday.py | gui_leaderboard.py |  |
|                gui_ml.py (Matplotlib FigureCanvasTkAgg)                 |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                  Application Controller & ML Layer                      |
|           manager.py (PlayerManager)   |   ml_model.py (sklearn/pandas) |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                  Domain, Validation, Analysis & I/O                     |
|   models.py   |   validation.py   |   analysis.py   |   file_handler.py |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                        CSV Persistence Layer                            |
|   data/pl_dataset.csv  -->  data/players_24_25.csv & players_25_26.csv  |
+-------------------------------------------------------------------------+
```

### 3.1 Complete Module Reference

| File | Primary Responsibility | Key Classes / Functions |
| :--- | :--- | :--- |
| `main.py` | Application entry point, Tkinter root window (`1280x780`, min `1060x660`), `File` menu (`Save`, `Reload`, `Exit`), 4-tab `ttk.Notebook`, cross-tab `refresh_all()` callback. | `main()` |
| `models.py` | Domain constants (`SEASONS`, `LOCKED_SEASONS`, `POSITIONS`, `STAT_FIELDS`, `PLAYER_FIELDS`, `TEAM_CODES`, `MAX_PER_MATCHDAY`, `WEIGHTS`, `TOTAL_MATCHDAYS=38`, `SEASON_MINUTES=3420`, `MIN_MINUTES=270`) and `Player` entity class. | `Player` (`add_matchday`, `to_dict`, `from_dict`) |
| `validation.py` | Strict input validation raising `ValueError` for invalid GUI/CSV inputs. | `validate_not_empty`, `validate_name`, `validate_jersey`, `validate_choice`, `validate_no_duplicate`, `validate_existing_player_id`, `validate_appearance_limit`, `validate_stat` |
| `file_handler.py` | CSV ingestion from the 57-column raw Premier League dataset (`pl_dataset.csv`), season CSV loading/saving via `csv.DictReader` / `csv.DictWriter`, and zero-stat roster cloning for `2025-26`. | `import_pl_dataset`, `create_zeroed_copy`, `load_players`, `save_players` |
| `analysis.py` | NumPy-based Per-90 linear projection to 38 matches, position-weighted dot-product score, positional 0–100 rating, and leaderboard sorting. | `get_stat_array`, `get_weight_array`, `project_stats`, `calculate_score`, `build_leaderboard` |
| `manager.py` | Stateful multi-season manager handling CRUD operations, season locking (`2024-25` locked for edits/creation, deletion allowed; `2025-26` fully editable), duplicate prevention via `set`s, search, and auto-saving. | `PlayerManager` (`load_all`, `save_season`, `save_all`, `create_player`, `delete_player`, `search_players`, `add_matchday_stats`, `get_leaderboard`) |
| `ml_model.py` | `pandas` per-appearance feature engineering and three `scikit-learn` ML pipelines: KNN player similarity (`NearestNeighbors`), K-Means clustering + 2D PCA (`KMeans`, `PCA`), and cross-validated KNN position classification (`KNeighborsClassifier`, `confusion_matrix`). | `build_per_appearance_dataframe`, `find_similar_players_knn`, `compute_kmeans_clusters`, `compute_position_confusion_matrix` |
| `gui_players.py` | Tab 1 (`Players`): season switcher, player creation form with live `TEAM-JERSEY` ID preview, search/position filter, delete action, and roster table. | `PlayersTab` |
| `gui_matchday.py` | Tab 2 (`Match Day`): season/player selector and 12-stat matchday entry form that increments `appearances` by 1 and persists to CSV. | `MatchDayTab` |
| `gui_leaderboard.py` | Tab 3 (`Leaderboard`): season and position filters, 21-column weighted ranking table displaying raw stats, `Proj.G`, `Proj.A`, `Score`, and `Rating`. | `LeaderboardTab` |
| `gui_ml.py` | Tab 4 (`Player Scouting`): season/position/player filters, odd `K` selector (`1, 3, 5, 7, 9`), selected player summary banner, Nearest Neighbours table, synced 3-tab analytics tables (`Feature Comparison`, `K-Means Clusters`, `Classification Metrics`), and a graph dropdown switching between Polar Radar, 2D PCA Cluster Scatter, and $4 \times 4$ Confusion Matrix Heatmap. | `PlayerScoutingTab` |

### 3.2 Core Data Structures Used
- **`list`**: Ordered collections of `Player` instances (`season_players[season]`), leaderboard rows, neighbour results.
- **`tuple`**: Immutable configuration schemas (`POSITIONS`, `STAT_FIELDS`, `PLAYER_FIELDS`, `SEASONS`, `K_OPTIONS`, `POSITION_ORDER`).
- **`set`**: $O(1)$ uniqueness enforcement for `season_ids[season]` (e.g., `"ARS-07"`) and `season_name_keys[season]` (`(name.lower(), team)`).
- **`dict`**: Position weights (`WEIGHTS`), matchday bounds (`MAX_PER_MATCHDAY`), club-to-code mappings (`TEAM_CODES`), per-player `stats`, and structured ML result payloads.
- **`numpy.ndarray`**: Vectorized feature/weight arrays, scaled matrices, and $4 \times 4$ confusion matrices.
- **`pandas.DataFrame`**: Structured tabular feature matrices and `groupby` statistical aggregations for K-Means cluster profiling.

---

## 4. Dataset Description & Preprocessing

### 4.1 Source Dataset (`data/pl_dataset.csv`)
- **Records:** 562 Premier League players across 20 clubs from the 2024–25 season.
- **Raw Schema:** 57 statistical columns including player metadata (`Player Name`, `Club`, `Nationality`, `Position`, `Appearances`, `Minutes`), attacking metrics (`Goals`, `Assists`, `Shots`, `Shots On Target`, `Conversion %`, etc.), passing/carrying metrics (`Passes`, `Successful Passes`, `Crosses`, `Carries`, etc.), defensive metrics (`Clean Sheets`, `Clearances`, `Interceptions`, `Blocks`, `Tackles`, duels), discipline (`Fouls`, `Yellow Cards`, `Red Cards`), and goalkeeping metrics (`Saves`, `Saves %`, `High Claims`, `Goals Prevented`).

### 4.2 Normalization & Ingestion Rules (`file_handler.py`)
1. **Mapped Statistics (12 `STAT_FIELDS`):** `minutes`, `goals`, `assists`, `shots`, `passes`, `tackles`, `interceptions`, `clearances`, `clean_sheets`, `saves`, `yellow_cards`, `red_cards`.
2. **Label Standardization:** Club name `"Brighton"` is normalized to `"Brighton & Hove Albion"`, and position `"GK"` is normalized to `"GKP"`.
3. **Deterministic Player ID Generation:** Each player receives a unique identifier `<TEAM_CODE>-<JERSEY:02d>` (e.g., `ARS-01`, `LIV-11`) mapped from `TEAM_CODES` (20 Premier League clubs).
4. **Multi-Season Storage:**
   - `data/players_24_25.csv`: Seeded automatically from `data/pl_dataset.csv` on first launch; locked against stat edits/player creation (`LOCKED_SEASONS = ("2024-25",)`), while deletion remains supported.
   - `data/players_25_26.csv`: Automatically cloned with the same roster initialized to `appearances = 0` and all 12 stats set to `0`, fully open for creating players and recording matchday stats.
5. **Input Validation (`validation.py`):**
   - Player names: non-empty, max 40 chars, alphabetic plus spaces/periods/apostrophes/hyphens.
   - Jersey numbers: integer in `[1, 99]`, unique per club.
   - Appearances: integer in `[0, 38]` (cannot exceed `TOTAL_MATCHDAYS = 38`).
   - Per-matchday stat upper bounds (`MAX_PER_MATCHDAY`): `minutes <= 120`, `goals <= 10`, `assists <= 10`, `shots <= 20`, `passes <= 150`, `tackles <= 20`, `interceptions <= 20`, `clearances <= 30`, `clean_sheets <= 1`, `saves <= 20`, `yellow_cards <= 2`, `red_cards <= 1`.

---

## 5. Mathematical Formulations & Methodology

### 5.1 Weighted Performance Ranking & 38-Match Projection (`analysis.py`)

#### Qualification Threshold
- For `2024-25`: players must have $\text{minutes} \ge 270$ (equivalent to 3 full matches) to avoid extreme small-sample inflation.
- For `2025-26`: threshold is $\text{minutes} \ge 1$ so newly entered matchdays immediately appear on the leaderboard.

#### 38-Match Linear Projection
Given a player's 12-dimensional cumulative statistic vector $\mathbf{s} \in \mathbb{R}^{12}_{\ge 0}$ and cumulative minutes played $m > 0$, the projected full-season statistic vector $\hat{\mathbf{s}}$ over $M = 38 \times 90 = 3420$ minutes is:

$$\hat{\mathbf{s}} = \frac{\mathbf{s}}{m} \times 3420$$

*(If $m = 0$, $\hat{\mathbf{s}} = \mathbf{0}$.)* Note that this is a deterministic linear Per-90 rate projection, not a machine-learning forecast.

#### Position-Specific Weighted Score
For position $p \in \{\text{GKP}, \text{DEF}, \text{MID}, \text{FWD}\}$ with weight vector $\mathbf{w}_p \in \mathbb{R}^{12}$:

$$\text{Score} = \hat{\mathbf{s}} \cdot \mathbf{w}_p = \sum_{j=1}^{12} \hat{s}_j w_{p,j}$$

**Exact Position Weight Matrix (`WEIGHTS`):**

| Stat Field | FWD | MID | DEF | GKP |
| :--- | :---: | :---: | :---: | :---: |
| `goals` | `+5.0` | `+4.0` | `+4.0` | `0.0` |
| `assists` | `+4.0` | `+5.0` | `+3.0` | `0.0` |
| `shots` | `+0.5` | `0.0` | `0.0` | `0.0` |
| `passes` | `0.0` | `+0.05` | `0.0` | `0.0` |
| `tackles` | `0.0` | `+2.0` | `+3.0` | `0.0` |
| `interceptions` | `0.0` | `+2.0` | `+3.0` | `0.0` |
| `clearances` | `0.0` | `0.0` | `+0.5` | `0.0` |
| `clean_sheets` | `0.0` | `0.0` | `+5.0` | `+5.0` |
| `saves` | `0.0` | `0.0` | `0.0` | `+1.0` |
| `yellow_cards` | `-1.0` | `-1.0` | `-1.0` | `-1.0` |
| `red_cards` | `-3.0` | `-3.0` | `-3.0` | `-3.0` |

#### Positional Normalized Rating (0–100)
Because raw weighted score scales differ across positions, each player's rating is normalized relative to the maximum score achieved within their own position $p$:

$$\text{Rating}_i = \begin{cases} 0.0 & \text{if } \max_{j \in p} \text{Score}_j \le 0 \\ \dfrac{\text{Score}_i}{\max_{j \in p} \text{Score}_j} \times 100 & \text{otherwise} \end{cases}$$

The leaderboard sorts rows by `(-Rating, -Score)`.

---

### 5.2 Feature Engineering for Machine Learning (`ml_model.py`)

To compare playing styles independent of total matches played, all ML pipelines convert raw cumulative statistics into **per-appearance rates** in a `pandas.DataFrame` for players with $\text{appearances} \ge 3$ (`DEFAULT_MIN_APPEARANCES = 3`):

$$x_{i,j} = \frac{\text{stat}_{i,j}}{\text{appearances}_i}$$

Missing, `NaN`, infinite, or negative values are safely clamped to `0.0`.

#### Position-Specific Feature Subsets (Used by KNN Similarity & K-Means)
Players are never compared across incompatible roles (e.g., goalkeeper saves vs. striker shots):

| Position | # Features | Per-Appearance Feature Set (`POSITION_FEATURES`) |
| :--- | :---: | :--- |
| **GKP** | 5 | `saves`, `clean_sheets`, `clearances`, `minutes`, `yellow_cards` |
| **DEF** | 6 | `clean_sheets`, `tackles`, `interceptions`, `clearances`, `passes`, `assists` |
| **MID** | 6 | `goals`, `assists`, `shots`, `passes`, `tackles`, `interceptions` |
| **FWD** | 6 | `goals`, `assists`, `shots`, `passes`, `tackles`, `minutes` |

*(Note: In the Premier League dataset, goalkeepers record `0` for `goals`, `shots`, `passes`, `tackles`, and `interceptions`, so the 5 non-zero goalkeeper features avoid zero-variance axes.)*

#### Shared Feature Set (Used by KNN Position Classification)
10 per-appearance features (`CLASSIFICATION_FEATURES`): `minutes`, `goals`, `assists`, `shots`, `passes`, `tackles`, `interceptions`, `clearances`, `clean_sheets`, `saves`.

#### Z-Score Feature Standardization
Before distance computation or clustering, features are standardized via `sklearn.preprocessing.StandardScaler`:

$$z_{i,j} = \frac{x_{i,j} - \mu_j}{\sigma_j}$$

---

### 5.3 Algorithm 1: Unsupervised KNN Player Similarity (`NearestNeighbors`)

1. **Same-Position Pool & Leakage Prevention:** Filter the DataFrame strictly to qualified players matching the selected player's position. Remove the selected player from the candidate matrix $\mathbf{X}_{\text{cand}}$ prior to fitting `StandardScaler` so the target cannot match itself and cannot influence candidate scaling parameters.
2. **Distance Metric:** Fit `NearestNeighbors(n_neighbors=K, metric="euclidean")` on $\mathbf{Z}_{\text{cand}}$ and query the transformed target vector $\mathbf{z}_{\text{target}}$:

$$d(\mathbf{z}_{\text{target}}, \mathbf{z}_c) = \sqrt{\sum_{j=1}^{D} (z_{\text{target}, j} - z_{c, j})^2}$$

3. **User-Selectable Odd $K$:** Users can select $K \in \{1, 3, 5, 7, 9\}$ (default $K=3$); if fewer than $K$ peers exist, $K$ is safely clamped to $|\mathbf{X}_{\text{cand}}|$.
4. **Consistent Similarity Score:** Euclidean distance $d \ge 0$ is monotonically mapped to a percentage in $(0\%, 100\%]$:

$$S(d) = \frac{1}{1 + d} \times 100\%$$

5. **Radar Profile Normalization ($[0, 1]$):** Both the selected player's per-appearance vector and the Top-$K$ neighbour average vector are normalized against the full same-position pool column $\mathbf{c}_j$ using empirical percentile rank:

$$r(v, \mathbf{c}_j) = \frac{|\{c \in \mathbf{c}_j : c < v\}| + 0.5 \cdot |\{c \in \mathbf{c}_j : c = v\}|}{|\mathbf{c}_j|} \in [0, 1]$$

This guarantees strict monotonicity, prevents extreme outliers from collapsing radar polygons, and places the position median at $0.50$.

---

### 5.4 Algorithm 2: Unsupervised K-Means Clustering & 2D PCA (`KMeans`, `PCA`)

1. **Clustering:** On the standardized same-position feature matrix $\mathbf{Z}$, run `KMeans(n_clusters=3, random_state=42, n_init=10)` (clamped if fewer distinct profiles exist), minimizing within-cluster sum of squared distances (inertia):

$$J = \sum_{c=1}^{C} \sum_{\mathbf{z}_i \in S_c} \|\mathbf{z}_i - \boldsymbol{\mu}_c\|_2^2$$

2. **Deterministic Cluster Ordering:** Raw cluster IDs are remapped in descending order of the cluster mean of the position's primary feature (`saves` for `GKP`, `clean_sheets` for `DEF`, `goals` for `MID`/`FWD`) so `Cluster 1`, `Cluster 2`, and `Cluster 3` have consistent ordering across runs.
3. **Tabular Archetype Profiling (`pandas`):** `df.groupby("cluster")[features].mean()` and `.size()` compute exact player counts and per-appearance averages for each cluster.
4. **2D Visualization Projection (`PCA`):** `PCA(n_components=2, random_state=42)` projects both player vectors $\mathbf{Z}$ and cluster centroids $\boldsymbol{\mu}_c$ into 2D (`PC1`, `PC2`) and reports exact explained variance ratios (`explained_variance_ratio_ * 100%`).

---

### 5.5 Algorithm 3: Supervised KNN Position Classification & Confusion Matrix (`KNeighborsClassifier`)

1. **Leak-Free Pipeline:** Constructs `Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=K, metric="euclidean"))])` over the 10 shared per-appearance features (`CLASSIFICATION_FEATURES`) across all qualified players (`GKP`, `DEF`, `MID`, `FWD`).
2. **Cross-Validation:** Evaluates out-of-sample predictions via `cross_val_predict` using **5-fold Stratified Cross-Validation** (`StratifiedKFold(n_splits=min(5, min_class_count), shuffle=True, random_state=42)`), falling back automatically to `LeaveOneOut()` on very small datasets. Fitting `StandardScaler` inside each fold via `Pipeline` eliminates train/test data leakage.
3. **Odd $K$ Coupling:** Uses the same user-selected odd $K \in \{1, 3, 5, 7, 9\}$ (odd values reduce majority-vote tie ambiguity), allowing real-time inspection of how $K$ affects classification accuracy and positional confusion.
4. **Evaluation Metrics:**
   - $4 \times 4$ Confusion Matrix (`confusion_matrix` ordered `GKP, DEF, MID, FWD`).
   - Overall CV Accuracy (`accuracy_score`).
   - Per-position Precision, Recall, F1-Score, and Support (`precision_recall_fscore_support`).
   - Out-of-sample predicted position for each player (`predictions_by_id`), enabling identification of hybrid/versatile tactical profiles (e.g., attacking fullbacks `DEF` classified as `MID`).

---

## 6. User Interface & Visualization Design

The Tkinter desktop GUI (`1280x780`, resizable down to `1060x660`) organizes all workflows into four tabs:

1. **`Players` Tab (`gui_players.py`):** Season switcher (`2024-25` / `2025-26`), Create Player form (enabled in `2025-26`) with automatic `TEAM-JERSEY` ID preview, keyword/position search, player deletion, and roster table.
2. **`Match Day` Tab (`gui_matchday.py`):** Season/player dropdown and 12-stat matchday entry form (enabled in `2025-26`), auto-saving cumulative updates to CSV.
3. **`Leaderboard` Tab (`gui_leaderboard.py`):** Season and position filters (`All`, `GKP`, `DEF`, `MID`, `FWD`), 21-column sortable-display ranking table showing raw stats, 38-match projected goals (`Proj.G`) and assists (`Proj.A`), weighted `Score`, and positional `Rating`.
4. **`Player Scouting` Tab (`gui_ml.py`):**
   - **Controls Bar:** `Season`, `Position` filter, `Player` selector, and odd `K` selector (`1, 3, 5, 7, 9`).
   - **Selected Player Summary Banner:** Concise analytical readout displaying Player Name, Club, Position, Appearances, assigned **K-Means Cluster**, and **KNN Predicted Position**.
   - **Left Pane (Synced Analytical Tables):**
     - **Nearest Neighbours Table:** Shows top $K$ matches with Rank, Player, Club, Apps, Similarity `%`, and Euclidean Distance (scrollable for $K=7, 9$).
     - **Synced Sub-Notebook (3 Tables):**
       - *Feature Comparison*: Selected player vs. top matches and Top-$K$ average per-appearance values.
       - *K-Means Clusters*: `pandas.groupby` cluster counts and mean per-appearance stats (marking the selected player's cluster with `*`).
       - *Classification Metrics*: Per-position Precision, Recall, F1-Score, and player support from CV.
   - **Right Pane (Graph Dropdown — 3 Distinct Visualizations):**
     1. **`KNN Similarity Radar Chart` (Polar Projection):** Concentric polygon gridlines (`0.2–1.0`), radial spoke axes, translucent closed polygons comparing the selected player (crimson) vs. Top-$K$ average (blue), non-overlapping perimeter labels, and bottom legend.
     2. **`K-Means Cluster Scatter Plot` (2D PCA Scatter):** Color-coded same-position clusters, centroid markers (`X`), circled Top-$K$ KNN neighbours, crimson star (`*`) for the selected player, and PC1/PC2 explained variance axes.
     3. **`KNN Position Confusion Matrix` ($4 \times 4$ Heatmap):** Row-normalized recall heatmap (`Blues` colormap) with both exact counts and row percentages inside each cell, colorbar, and real CV accuracy badge.
   - Switching the graph dropdown automatically selects its matching table sub-tab on the left; confusion matrix results are cached by `(season, k, player_count)` for instant player switching.

---

## 7. Testing, Edge Cases & Verification

### 7.1 Automated Verification (`python3 ml_model.py`)
Running `ml_model.py` executes automated assertions verifying:
- Graceful error handling for empty datasets (`[]`) and zero-appearance players (`appearances = 0`).
- Valid KNN similarity output across every odd $K \in \{1, 3, 5, 7, 9\}$ on real `2024-25` Premier League data, confirming exact neighbour counts and $[0, 1]$ bounded radar values.
- Valid K-Means clustering (`n_clusters = 3`) and 3-row `pandas` cluster summary tables.
- Valid $4 \times 4$ cross-validated Confusion Matrix shape and bounded accuracy (`0.0%–100.0%`).

### 7.2 GUI & Edge-Case Handling
- **Empty/New Season (`2025-26`):** Displays clean placeholder messages in charts and tables when no players meet the appearance threshold instead of crashing.
- **Insufficient Peers:** Automatically clamps $K$ or `n_clusters` when a filtered position has fewer players than requested.
- **Locked Historical Data:** Blocks stat mutations and player creation in `2024-25` while permitting deletion and full editing in `2025-26`.
- **Duplicate Prevention:** Rejects duplicate `(team, jersey)` IDs and duplicate `(name, team)` combinations.

---

## 8. Limitations & Future Work

### 8.1 Current Limitations
1. **Historical Similarity vs. Future Prediction:** KNN similarity and K-Means clustering describe historical statistical resemblance and playing-style groupings; they do **not** predict future transfers, injuries, or upcoming match outcomes.
2. **Single-Season Sample Size & Class Imbalance:** The baseline dataset contains 562 players from one season (`2024-25`), with substantially fewer goalkeepers (`GKP`) than midfielders (`MID`) or defenders (`DEF`).
3. **Linear Projection Assumption:** The leaderboard's 38-match projection assumes constant Per-90 output across `3420` minutes and does not account for fatigue, opposition difficulty, or tactical changes.
4. **Coarse Position Labels:** Broad labels (`DEF`, `MID`, `FWD`) group distinct sub-roles (e.g., center-backs with wing-backs, defensive midfielders with wingers), which naturally causes off-diagonal entries in the position confusion matrix.

### 8.2 Potential Future Enhancements
- Incorporating advanced expected metrics already present in the raw CSV (`xGoT Conceded`, `Progressive Carries`, `Through Balls`, `Goals Prevented`) into role-specific scouting models.
- Adding granular sub-positions (CB, FB, CDM, CAM, Winger, ST) to refine classification and similarity matching.
- Integrating silhouette-score / elbow-method diagnostics for user-configurable K-Means cluster counts.
- Exporting scouting reports and charts directly to PDF or PNG.

---

## 9. Suggested IEEE Report Structure Mapping

When prompting an AI to write an **IEEE-style paper/report** from this document, map sections directly as follows:
- **Abstract:** Summarize Sections 1, 5, and 6 (~150–200 words).
- **I. Introduction:** Use Section 1 (Problem Statement & Objectives).
- **II. System Architecture & Dataset:** Use Sections 2, 3, and 4 (Architecture diagram, 11-module breakdown, `pl_dataset.csv` schema, validation rules).
- **III. Methodology:** Use Section 5 (LaTeX equations for 38-match projection, `WEIGHTS` table, Per-Appearance features, `StandardScaler`, KNN `NearestNeighbors`, K-Means + PCA, and 5-Fold Stratified CV `KNeighborsClassifier` + Confusion Matrix).
- **IV. Implementation & User Interface:** Use Section 6 (4-tab Tkinter desktop app, synced tables, odd `K` selector, Polar Radar, 2D PCA Scatter, $4 \times 4$ Confusion Matrix Heatmap).
- **V. Testing & Experimental Analysis:** Use Section 7 (plus actual accuracy/screenshots obtained when running `python3 ml_model.py` and `python3 main.py`).
- **VI. Limitations & Future Work:** Use Section 8.
- **VII. Conclusion:** Synthesize achievements and practical scouting utility.
