# gui_leaderboard.py - Leaderboard tab showing season stats, Per-90 projections, scores, and ratings

import tkinter as tk
from tkinter import ttk
from models import POSITIONS, SEASONS


class LeaderboardTab(ttk.Frame):
    """GUI tab displaying ranked players by season with all stats and Per-90 projected scores."""

    # Initialize season and position filters and build the leaderboard table
    def __init__(self, parent, manager, on_change):
        super().__init__(parent, padding=10)
        self.manager = manager
        self.on_change = on_change

        self.season_var = tk.StringVar(value="2024-25")
        self.position_var = tk.StringVar(value="All")
        self.note_var = tk.StringVar()
        self.build_ui()

    # Build the season/position filter bar, scrollable Treeview table, and footer note
    def build_ui(self):
        top_frame = ttk.Frame(self)
        top_frame.pack(fill="x", pady=(0, 8))

        ttk.Label(top_frame, text="Season:").pack(side="left", padx=(0, 4))
        season_combo = ttk.Combobox(
            top_frame, textvariable=self.season_var, values=SEASONS, state="readonly", width=10
        )
        season_combo.pack(side="left", padx=(0, 12))
        season_combo.bind("<<ComboboxSelected>>", self.on_show)

        ttk.Label(top_frame, text="Position:").pack(side="left", padx=(0, 4))
        pos_combo = ttk.Combobox(
            top_frame, textvariable=self.position_var, values=("All",) + POSITIONS, state="readonly", width=10
        )
        pos_combo.pack(side="left", padx=4)
        pos_combo.bind("<<ComboboxSelected>>", self.on_show)

        ttk.Button(top_frame, text="Show", command=self.on_show).pack(side="left", padx=4)

        table_frame = ttk.Frame(self)
        table_frame.pack(fill="both", expand=True, pady=(0, 6))

        columns = (
            "rank", "name", "team", "position", "appearances", "minutes",
            "goals", "assists", "shots", "passes", "tackles", "interceptions",
            "clearances", "clean_sheets", "saves", "yellow_cards", "red_cards",
            "proj_goals", "proj_assists", "score", "rating",
        )
        headings = (
            ("rank", "Rank", 45),
            ("name", "Player", 145),
            ("team", "Team", 130),
            ("position", "Pos", 45),
            ("appearances", "Apps", 45),
            ("minutes", "Mins", 55),
            ("goals", "Goals", 48),
            ("assists", "Ast", 45),
            ("shots", "Shots", 50),
            ("passes", "Passes", 58),
            ("tackles", "Tkl", 45),
            ("interceptions", "Int", 45),
            ("clearances", "Clr", 48),
            ("clean_sheets", "CS", 42),
            ("saves", "Saves", 50),
            ("yellow_cards", "YC", 38),
            ("red_cards", "RC", 38),
            ("proj_goals", "Proj.G", 58),
            ("proj_assists", "Proj.A", 58),
            ("score", "Score", 62),
            ("rating", "Rating", 60),
        )

        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings")
        for col, title, width in headings:
            self.tree.heading(col, text=title)
            anchor = "w" if col in ("name", "team") else "center"
            self.tree.column(col, width=width, anchor=anchor)

        y_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        x_scroll = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        y_scroll.pack(side="right", fill="y")
        x_scroll.pack(side="bottom", fill="x")
        self.tree.pack(side="left", fill="both", expand=True)

        ttk.Label(self, textvariable=self.note_var).pack(anchor="w")

    # Reload the leaderboard rows for the currently selected season and position filter
    def refresh(self):
        season = self.season_var.get()
        position = self.position_var.get()
        if position != "All" and position not in POSITIONS:
            position = "All"
            self.position_var.set(position)

        min_mins = self.manager.get_min_minutes(season)
        rows = self.manager.get_leaderboard(position, season=season)

        if len(rows) == 0 and season == "2025-26":
            self.note_var.set(
                "No players with recorded minutes in 2025-26 yet. Add match day stats in the Match Day tab."
            )
        else:
            self.note_var.set(
                f"Season {season}: Projected to 38 full matches (3420 mins) using Per-90 rate (min. {min_mins} mins)."
            )

        self.tree.delete(*self.tree.get_children())
        for r in rows:
            self.tree.insert(
                "",
                "end",
                values=(
                    r["rank"], r["name"], r["team"], r["position"], r["appearances"], r["minutes"],
                    r["goals"], r["assists"], r["shots"], r["passes"], r["tackles"], r["interceptions"],
                    r["clearances"], r["clean_sheets"], r["saves"], r["yellow_cards"], r["red_cards"],
                    r["proj_goals"], r["proj_assists"], r["score"], r["rating"],
                ),
            )

    # Refresh when the user clicks Show or changes the season/position dropdown
    def on_show(self, event=None):
        self.refresh()
