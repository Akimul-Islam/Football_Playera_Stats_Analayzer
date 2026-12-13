import tkinter as tk
from tkinter import ttk
from models import (
    DEFAULT_PROJECTION_MODE,
    PROJECTION_MODES,
    PROJECTION_PER90_MINS,
)
import ml_engine

POSITION_CHOICES = ("MID", "FWD", "DEF", "GKP", "All")

FEATURE_COLUMN_MAP = {
    "goals_rate": ("proj_goals", "Proj.G", "G/90", 74),
    "assists_rate": ("proj_assists", "Proj.A", "A/90", 74),
    "shots_rate": ("proj_shots", "Proj.Shots", "Shots/90", 84),
    "tackles_rate": ("proj_tackles", "Proj.Tkl", "Tkl/90", 76),
    "clearances_rate": ("proj_clearances", "Proj.Clr", "Clr/90", 78),
    "clean_sheets_rate": ("proj_clean_sheets", "Proj.CS", "CS/90", 76),
    "saves_rate": ("proj_saves", "Proj.Saves", "Saves/90", 86),
    "discipline_rate": ("proj_discipline", "Proj.Disc", "Disc/90", 80),
}


def get_leaderboard_columns(position, mode):
    is_p90 = mode == PROJECTION_PER90_MINS

    base = [
        ("rank", "Rank", 50),
        ("name", "Player", 170),
        ("team", "Team", 180),
    ]
    if position == "All":
        base.append(("position", "Pos", 54))
    base.extend([
        ("appearances", "Apps", 54),
        ("minutes", "Mins", 64),
    ])

    if position in ml_engine.POSITION_FEATURE_SPECS:
        proj_cols = []
        for feat_key, _ in ml_engine.POSITION_FEATURE_SPECS[position]:
            col_id, lbl_38, lbl_90, width = FEATURE_COLUMN_MAP[feat_key]
            proj_cols.append((col_id, lbl_90 if is_p90 else lbl_38, width))
    else:
        all_keys = ("goals_rate", "assists_rate", "tackles_rate", "clean_sheets_rate", "saves_rate")
        proj_cols = [
            (
                FEATURE_COLUMN_MAP[k][0],
                FEATURE_COLUMN_MAP[k][2] if is_p90 else FEATURE_COLUMN_MAP[k][1],
                FEATURE_COLUMN_MAP[k][3],
            )
            for k in all_keys
        ]

    ml_cols = [
        ("ml_tier", "ML Tier", 96),
        ("ml_confidence", "Conf %", 74),
        ("ml_score", "ML Score", 82),
    ]
    return base + proj_cols + ml_cols


class LeaderboardTab(ttk.Frame):
    def __init__(self, parent, manager, on_change):
        super().__init__(parent, padding=10)
        self.manager = manager
        self.on_change = on_change

        self.position_var = tk.StringVar(value="MID")
        self.mode_var = tk.StringVar(value=DEFAULT_PROJECTION_MODE)
        self.count_var = tk.StringVar()
        self.scouting_var = tk.StringVar(value="Select a player row to view Top-3 KNN similar players.")
        self.current_rows = {}

        self.build_ui()

    def build_ui(self):
        top_frame = ttk.Frame(self)
        top_frame.pack(fill="x", pady=(0, 8))

        ttk.Label(top_frame, text="Position:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 4))
        pos_combo = ttk.Combobox(
            top_frame, textvariable=self.position_var, values=POSITION_CHOICES, state="readonly", width=8
        )
        pos_combo.pack(side="left", padx=(0, 14))
        pos_combo.bind("<<ComboboxSelected>>", self.on_show)

        ttk.Label(top_frame, text="Projection Mode:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 4))
        mode_combo = ttk.Combobox(
            top_frame,
            textvariable=self.mode_var,
            values=PROJECTION_MODES,
            state="readonly",
            width=22,
        )
        mode_combo.pack(side="left", padx=(0, 8))
        mode_combo.bind("<<ComboboxSelected>>", self._on_mode_changed)

        ttk.Button(top_frame, text="Show", command=self.on_show).pack(side="left", padx=4)
        ttk.Label(top_frame, textvariable=self.count_var, font=("Arial", 9, "bold")).pack(side="right", padx=4)

        table_frame = ttk.Frame(self)
        table_frame.pack(fill="both", expand=True, pady=(0, 8))

        self.tree = ttk.Treeview(table_frame, show="headings", selectmode="browse")
        y_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        x_scroll = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        y_scroll.pack(side="right", fill="y")
        x_scroll.pack(side="bottom", fill="x")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_row_selected)

        scout_frame = ttk.LabelFrame(self, text="KNN Similar Players (Selected Row)", padding=(10, 6))
        scout_frame.pack(fill="x")
        ttk.Label(
            scout_frame,
            textvariable=self.scouting_var,
            font=("Arial", 9, "bold"),
            justify="left",
            wraplength=1240,
        ).pack(anchor="w")

    def _on_mode_changed(self, event=None):
        chosen_mode = self.mode_var.get()
        if chosen_mode != self.manager.get_projection_mode():
            self.manager.set_projection_mode(chosen_mode)
            self.on_change()
        else:
            self.refresh()

    def _configure_columns(self, position, mode):
        col_specs = get_leaderboard_columns(position, mode)
        col_ids = [c[0] for c in col_specs]
        self.tree["columns"] = col_ids
        for col_id, heading, width in col_specs:
            self.tree.heading(col_id, text=heading)
            anchor = "w" if col_id in ("name", "team") else "center"
            self.tree.column(col_id, width=width, minwidth=46, anchor=anchor)
        return col_ids

    def refresh(self):
        season = self.manager.get_current_season()
        mode = self.manager.get_projection_mode()
        if self.mode_var.get() != mode:
            self.mode_var.set(mode)

        position = self.position_var.get()
        if position not in POSITION_CHOICES:
            position = "MID"
            self.position_var.set(position)

        self.tree.delete(*self.tree.get_children())
        col_ids = self._configure_columns(position, mode)

        rows = self.manager.get_leaderboard(position, season=season)
        self.current_rows = {r["player_id"]: r for r in rows}

        qual_txt = self.manager.get_qualification_label(season)
        if not rows:
            self.count_var.set(f"{season}  |  {mode}  |  0 qualified players")
            self.scouting_var.set(f"No qualified players ({qual_txt}) in {season}.")
            return

        pos_txt = "All Positions" if position == "All" else position
        self.count_var.set(f"{season}  |  {pos_txt}  |  {mode}  |  {len(rows)} players ({qual_txt})")

        is_p90 = mode == PROJECTION_PER90_MINS
        for r in rows:
            vals = []
            for col in col_ids:
                if col == "ml_confidence":
                    vals.append(f"{r['ml_confidence']:.1f}%")
                elif col == "ml_score":
                    vals.append(f"{r['ml_score']:.1f}")
                elif col.startswith("proj_"):
                    vals.append(f"{r[col]:.2f}" if is_p90 else f"{r[col]:.1f}")
                else:
                    vals.append(r[col])
            self.tree.insert("", "end", iid=r["player_id"], values=tuple(vals))

        first_id = rows[0]["player_id"]
        self.tree.selection_set(first_id)
        self.tree.focus(first_id)
        self._update_similar_panel(first_id)

    def _on_row_selected(self, event=None):
        sel = self.tree.selection()
        if not sel:
            return
        self._update_similar_panel(sel[0])

    def _update_similar_panel(self, player_id):
        season = self.manager.get_current_season()
        row = self.current_rows.get(player_id)
        if not row:
            return
        matches = self.manager.get_similar_players(player_id, season=season, top_n=3)
        prefix = (
            f"{row['name']} ({row['team']}, {row['position']})   |   "
            f"ML Tier: {row['ml_tier']} ({row['ml_confidence']:.1f}%)   |   "
            f"ML Score: {row['ml_score']:.1f}"
        )
        if not matches:
            self.scouting_var.set(f"{prefix}   |   No historical peers found.")
            return
        nb_parts = [
            f"#{idx} {m['name']} ({m['team']}, {m['similarity']:.1f}%, d={m['distance']:.2f})"
            for idx, m in enumerate(matches, start=1)
        ]
        self.scouting_var.set(f"{prefix}   |   Top-3 KNN Peers:   " + "     ".join(nb_parts))

    def on_show(self, event=None):
        self.refresh()
