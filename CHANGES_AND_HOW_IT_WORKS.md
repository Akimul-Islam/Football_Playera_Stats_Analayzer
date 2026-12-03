# Project Upgrade Report: Multi-Season (2024-25 & 2025-26) + Player-Centered KNN & 3 Visualizations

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
| `manager.py` | **Updated** | Upgraded `PlayerManager` to manage both `data/players_24_25.csv` and `data/players_25_26.csv`. Enforces the `2024-25` lock on `create_player()` and `add_matchday_stats()`, while allowing `delete_player()` in both seasons. Uses `min_minutes = 270` for `2024-25` and `min_minutes = 1` for `2025-26` so new 2025-26 entries show up immediately. |
| `ml_model.py` | **Rewritten** | Removed the KNN Position Classifier completely. Implemented beginner-friendly `find_k_nearest_performers()` using standardized per-90 stats and Euclidean distance to find the `k` closest performers around any selected player, plus their average per-90 stats. |
| `gui_ml.py` | **Rewritten** | Added a **Season** selector (`2024-25` / `2025-26`), **Player** selector, **`k`** selector (`3, 5, 7, 9`), K Nearest Performers table, and **3 Matplotlib visualizations** showing the KNN result for the selected player. |
| `gui_players.py` | **Updated** | Added a **Season** selector (`2024-25` / `2025-26`), displayed `Minutes`, `Goals`, and `Assists` in the table, disabled **Create** when `2024-25` is selected (with a clear note), and allowed **Delete Selected** in both seasons. |
| `gui_matchday.py` | **Updated** | Added a **Season** selector (defaults to `2025-26`). Locks adding stats when `2024-25` is selected and saves new match-day stats to `data/players_25_26.csv` when `2025-26` is selected. |
| `gui_leaderboard.py` | **Updated** | Added a **Season** selector (`2024-25` / `2025-26`) and **removed the Show Weights button**. Shows all 12 player stats, projected goals/assists, score, and rating for the chosen season. |
| `main.py` | **Updated** | Passes `data/` and `data/pl_dataset.csv` to `PlayerManager` and displays loaded counts for both seasons in the status bar. |

---

## 3. How the Multi-Season System & KNN Visualizations Work

### A. Multi-Season Data Flow (`2024-25` vs `2025-26`)
- **`2024-25` (`data/players_24_25.csv`):** Historical season dataset. You can view players, search, inspect the leaderboard, run KNN visualizations, and delete players—but adding match-day stats or creating new players is blocked so the historical stats stay intact.
- **`2025-26` (`data/players_25_26.csv`):** Starts with the exact same player list as `2024-25` with all stats at `0`. In the **Match Day** tab (defaulting to `2025-26`), enter a player's match stats; they accumulate and save directly to `data/players_25_26.csv`, immediately updating the **Players**, **Leaderboard**, and **ML & Charts** tabs when `2025-26` is selected.

### B. Player-Centered KNN Nearest Performers (`ml_model.py`)
1. **Standardize Features (`standardize_features`):** Converts each player's 9 per-90 stats (`goals_per90`, `assists_per90`, `shots_per90`, `passes_per90`, `tackles_per90`, `interceptions_per90`, `clearances_per90`, `clean_sheets_per90`, `saves_per90`) to Z-scores `(value - mean) / std` so all stats are on the same scale.
2. **Euclidean Distance:** Computes the distance from the chosen player to every other eligible player in that season using NumPy:
   `distances = np.sqrt(np.sum((X_scaled - target_vec) ** 2, axis=1))`
3. **Select K Nearest Neighbors:** Sorts by distance (`np.argsort`), skips the chosen player themselves, picks the `k` closest players, and converts distance into a `0–100%` match score (`100 / (1 + distance)`).

### C. The 3 Matplotlib Visualization Techniques (`gui_ml.py`)
1. **Scatter Plot — KNN Neighborhood Map:** Plots all eligible players in light gray, marks the selected player as a red star (`★`), highlights the `k` nearest performers in blue with name labels, and draws dashed KNN lines connecting the selected player to each of their `k` nearest neighbors (`Shots/90 vs Tackles/90` for outfielders, or `Saves/90 vs Clean Sheets/90` for goalkeepers).
2. **Horizontal Bar Chart — KNN Similarity Match %:** Ranks the `k` nearest performers from highest to lowest similarity percentage with exact `%` labels.
3. **Grouped Bar Chart — Player vs. K Neighbors Stats:** Compares the selected player's per-90 stats side-by-side against the average of their `k` nearest performers.
