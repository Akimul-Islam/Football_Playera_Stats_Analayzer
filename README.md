# Premier League Player Performance Analyzer

A desktop Python application built using only **Tkinter**, **NumPy**, **Matplotlib**, and **Python's standard library (`os`, `csv`)**. It manages Premier League player records across seasons (`2024-25` and `2025-26`), records match-day statistics, ranks players on a position-weighted 38-match Leaderboard, and provides a dedicated **manual NumPy KNN Player Scouting** tab containing all three KNN visualizations.

---

## 1. Allowed Libraries & Installation

- **Python 3.10+** (`tkinter`, `csv`, and `os` are part of the Python standard library)
- **NumPy** and **Matplotlib**:

```bash
pip install -r requirements.txt
```

*(Strictly zero `scikit-learn` or `pandas` imports anywhere in the project.)*

---

## 2. How to Run & Test

Launch the desktop GUI:

```bash
python3 main.py
```

Run the automated NumPy KNN & data verification checks:

```bash
python3 ml_model.py
```

---

## 3. Application Tabs & Separation of Concerns

1. **Players (`gui_players.py`):** View, search, filter by position, delete players in either season, and create new players with auto-generated IDs (`TEAM-JERSEY`, e.g., `ARS-07`) in `2025-26`.
2. **Match Day (`gui_matchday.py`):** Accumulate match-day statistics in `2025-26` (auto-saved to CSV; `2024-25` historical stats remain locked).
3. **Leaderboard (`gui_leaderboard.py`):** Season and position filters, full statistics table, 38-match projections (Proj.G / Proj.A), weighted score and position rating.
4. **Player Scouting (KNN) (`gui_ml.py` & `ml_model.py`):**
   - Completely separated from weighted performance scores.
   - **Manual NumPy KNN (`K = 3`):** Compares a selected player strictly against same-position peers (`appearances >= 3`) using Z-score standardized per-appearance features and Euclidean distance (`Similarity = 1 / (1 + d) × 100%`).
   - Layout: player selection, selected player info, nearest-neighbour table, and a graph selector dropdown switching between the three KNN visualizations.
   - **Visualization 1 — KNN Similarity Radar Chart:** polar radar comparing the selected player with the average of the 3 neighbours (values 0–1, within-position percentile).
   - **Visualization 2 — KNN Neighbour Distance Bar Chart:** horizontal bars of the actual Euclidean distances to the 3 neighbours, sorted smallest first (shorter = more similar).
   - **Visualization 3 — KNN Feature Comparison:** grouped bar chart of each KNN feature for the selected player and each neighbour, normalized 0–1.
   - All three charts use the same single KNN result for the selected player.
