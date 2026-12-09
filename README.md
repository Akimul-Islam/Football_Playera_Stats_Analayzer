# Premier League Player Performance Analyzer

A desktop Python application built with **Tkinter**, **NumPy**, **Pandas**, **Scikit-learn**, and **Matplotlib**. It manages Premier League player records across seasons (`2024-25` and `2025-26`), tracks match-day statistics, ranks players on a position-weighted 38-match Leaderboard, and provides a **Player Scouting** workspace combining **KNN Similarity**, **K-Means Clustering + PCA**, and a **KNN Position Confusion Matrix**.

---

## 1. Installation

Install required libraries:

```bash
pip install -r requirements.txt
```

---

## 2. How to Run & Test

Launch the desktop GUI:

```bash
python3 main.py
```

Run the ML pipeline self-tests:

```bash
python3 ml_model.py
```

---

## 3. Application Tabs

1. **Players (`gui_players.py`):** View, search, filter by position, delete players in either season, and create new players with auto-generated IDs (`TEAM-JERSEY`, e.g., `ARS-07`) in `2025-26`.
2. **Match Day (`gui_matchday.py`):** Accumulate match-day statistics in `2025-26` (auto-saved to CSV; `2024-25` historical stats remain locked).
3. **Leaderboard (`gui_leaderboard.py`):** Season and position filters, full statistics table, 38-match projections (`Proj.G` / `Proj.A`), weighted `Score`, and positional `Rating`.
4. **Player Scouting (`gui_ml.py` & `ml_model.py`):**
   - Select **Season**, **Position**, **Player**, and odd **K** (`1, 3, 5, 7, 9`).
   - **Analytical Tables:** Nearest Neighbours (`K`), Per-Appearance Feature Comparison, `pandas` K-Means Cluster Averages, and Cross-Validated Classification Metrics.
   - **Graph Dropdown (3 Visualizations):**
     1. `KNN Similarity Radar Chart` *(Polar Radar)*
     2. `K-Means Cluster Scatter Plot` *(2D PCA Scatter)*
     3. `KNN Position Confusion Matrix` *(4×4 Heatmap)*

---

## 4. Technical Documentation for Report Writing

See [`PROJECT_TECHNICAL_DOCUMENTATION.md`](PROJECT_TECHNICAL_DOCUMENTATION.md) for the complete architecture, dataset schema, mathematical equations, ML pipeline specifications, and IEEE report mapping.
