# Project Upgrade Report: Multi-Season (2024-25 & 2025-26) + KNN & 3 ML Visualizations

## 1. How to Run the Project
```bash
pip install numpy pandas matplotlib
python3 main.py
```
On first launch, the app automatically creates two clean season CSV files inside `data/`:
- `data/players_24_25.csv` — Imported and cleaned from `data/pl_dataset.csv` with all 2024-25 Premier League stats (**stats locked / read-only**, deleting players is allowed).
- `data/players_25_26.csv` — Copied from the 2024-25 player roster with **all appearances and stats reset to `0`** (**fully editable** via the Players and Match Day tabs).

---

## 2. Summary of Everything Changed & Added

| File | Status | What Was Changed / Added |
|---|---|---|
| `models.py` | **Updated** | Added `SEASONS = ("2024-25", "2025-26")` and `LOCKED_SEASONS = ("2024-25",)`. Keeps all 20 Premier League clubs, `POSITIONS = ("GKP", "DEF", "MID", "FWD")`, 12 `STAT_FIELDS`, and Per-90 constants (`SEASON_MINUTES = 3420`, `MIN_MINUTES = 270`). |
| `file_handler.py` | **Updated** | Uses **Pandas** to clean `data/pl_dataset.csv`, load/save per-season CSVs, compute per-90 columns (`players_to_dataframe`), and generate the zero-stat `2025-26` roster via `create_zeroed_copy()`. |
| `manager.py` | **Updated** | Manages both `data/players_24_25.csv` and `data/players_25_26.csv`. Enforces the `2024-25` lock on `create_player()` and `add_matchday_stats()`, while allowing `delete_player()` in both seasons. |
| `ml_model.py` | **Updated** | Beginner-friendly NumPy + Pandas KNN module with `find_k_nearest_performers()` (for scouting + Scatter Plot), `evaluate_knn_over_k()` (for Accuracy vs. K Line Chart), and `evaluate_knn_classifier()` + `build_confusion_matrix()` (for Confusion Matrix Heatmap). |
| `gui_ml.py` | **Updated** | Features Season/Player/`k` selectors, the K Nearest Performers table, and **3 ML KNN visualization techniques**: **Scatter Plot**, **Line Chart**, and **Confusion Matrix Heatmap**. |
| `gui_players.py` | **Updated** | Added a **Season** selector (`2024-25` / `2025-26`), displayed `Minutes`, `Goals`, and `Assists`, disabled **Create** when `2024-25` is selected, and allowed **Delete Selected** in both seasons. |
| `gui_matchday.py` | **Updated** | Added a **Season** selector (defaults to `2025-26`). Locks adding stats when `2024-25` is selected and saves new match-day stats to `data/players_25_26.csv` when `2025-26` is selected. |
| `gui_leaderboard.py` | **Updated** | Added a **Season** selector (`2024-25` / `2025-26`) and removed the Show Weights button. Shows all 12 player stats, projected goals/assists, score, and rating for the chosen season. |
| `main.py` | **Updated** | Launches the 4-tab window (`Players`, `Match Day`, `Leaderboard`, `ML & Charts`) with a clean layout (bottom status bar removed). |

---

## 3. The 3 ML Visualization Techniques for KNN (`gui_ml.py`)

Embedded directly into Tkinter using `FigureCanvasTkAgg`, the **ML & Charts** tab visualizes KNN results using three distinct ML chart types:

1. **Scatter Plot — KNN Neighborhood Map:**
   - Plots all eligible league players in light gray, marks the selected player as a red star (`★`), highlights their `k` nearest performers in blue with name labels, and draws dashed Euclidean KNN lines connecting them (`Shots/90 vs Tackles/90` for outfielders, or `Saves/90 vs Clean Sheets/90` for goalkeepers).
2. **Line Chart — KNN Accuracy vs. K:**
   - Evaluates the KNN model across `k = 1, 3, 5, 7, 9, 11, 13` using an 80/20 stratified split and plots test accuracy against `k`, highlighting the currently selected `k` value in red.
3. **Heatmap — KNN Confusion Matrix (4×4):**
   - Displays a 4×4 heatmap (`GKP`, `DEF`, `MID`, `FWD`) comparing Actual Position vs. KNN-Predicted Position with exact counts in each cell, colorbar, and overall accuracy percentage.
