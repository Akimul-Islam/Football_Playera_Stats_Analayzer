# gui_matchday.py - Match Day tab with Season selector (2024-25 locked, 2025-26 editable)

import tkinter as tk
from tkinter import ttk, messagebox
from models import STAT_FIELDS, SEASONS


class MatchDayTab(ttk.Frame):
    """GUI tab for entering a player's stats for a single match day in an editable season."""

    # Initialize season, player, and stat variables and build the UI
    def __init__(self, parent, manager, on_change):
        super().__init__(parent, padding=10)
        self.manager = manager
        self.on_change = on_change

        # Default to 2025-26 so the user can enter match day stats immediately
        self.season_var = tk.StringVar(value="2025-26")
        self.season_note_var = tk.StringVar()
        self.player_var = tk.StringVar()
        self.info_var = tk.StringVar(value="Select a player to see their current season appearances and minutes.")
        self.stat_vars = {}
        for field in STAT_FIELDS:
            default_val = "90" if field == "minutes" else "0"
            self.stat_vars[field] = tk.StringVar(value=default_val)

        self.build_ui()

    # Build the season selector, player dropdown, 2-column stat entry grid, and action buttons
    def build_ui(self):
        top_frame = ttk.LabelFrame(self, text="Select Season & Player", padding=8)
        top_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(top_frame, text="Season:").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        season_combo = ttk.Combobox(
            top_frame, textvariable=self.season_var, values=SEASONS, state="readonly", width=12
        )
        season_combo.grid(row=0, column=1, sticky="w", padx=4, pady=4)
        season_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh())

        ttk.Label(top_frame, textvariable=self.season_note_var).grid(
            row=0, column=2, sticky="w", padx=10, pady=4
        )

        ttk.Label(top_frame, text="Player:").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        self.player_combo = ttk.Combobox(
            top_frame, textvariable=self.player_var, state="readonly", width=36
        )
        self.player_combo.grid(row=1, column=1, columnspan=2, sticky="w", padx=4, pady=4)
        self.player_combo.bind("<<ComboboxSelected>>", self.on_player_selected)

        ttk.Label(top_frame, textvariable=self.info_var).grid(
            row=2, column=0, columnspan=3, sticky="w", padx=4, pady=4
        )

        stats_frame = ttk.LabelFrame(self, text="Enter Match Day Stats (counts as 1 appearance)", padding=8)
        stats_frame.pack(fill="x", pady=(0, 10))

        # Arrange the 12 stat fields neatly into 2 columns (6 rows each)
        for index, field in enumerate(STAT_FIELDS):
            row = index % 6
            col = (index // 6) * 2
            label_text = field.replace("_", " ").title() + ":"
            ttk.Label(stats_frame, text=label_text).grid(row=row, column=col, sticky="w", padx=8, pady=4)
            ttk.Entry(stats_frame, textvariable=self.stat_vars[field], width=10).grid(
                row=row, column=col + 1, sticky="w", padx=8, pady=4
            )

        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill="x")
        self.add_btn = ttk.Button(btn_frame, text="Add Match Day Stats", command=self.on_add)
        self.add_btn.pack(side="left", padx=4)
        ttk.Button(btn_frame, text="Reset Stats", command=self.clear_stats).pack(side="left", padx=4)

    # Refresh the player dropdown and lock status for the chosen season
    def refresh(self):
        season = self.season_var.get()
        if self.manager.is_season_locked(season):
            self.season_note_var.set(f"Season {season} is locked (read-only). Select 2025-26 to add match day stats.")
            self.add_btn.state(["disabled"])
        else:
            self.season_note_var.set(f"Season {season} is open for entering new match day stats.")
            self.add_btn.state(["!disabled"])

        labels = self.manager.get_player_labels(season)
        self.player_combo["values"] = labels
        current = self.player_var.get()
        if current not in labels:
            self.player_var.set("")
            self.info_var.set(f"Select a player from {season} to view their current appearances and minutes.")
        else:
            self.on_player_selected()

    # Display summary info for the selected player in the chosen season
    def on_player_selected(self, event=None):
        selected_text = self.player_var.get()
        if not selected_text:
            return
        season = self.season_var.get()
        player_id = selected_text.split(" | ")[0]
        player = self.manager.find_player(player_id, season=season)
        if player is not None:
            self.info_var.set(
                f"[{season}] {player.name} | {player.team} | {player.position} | "
                f"Appearances: {player.appearances} | Minutes: {player.stats['minutes']}"
            )

    # Validate and add the entered stats to the selected player in the chosen season
    def on_add(self):
        season = self.season_var.get()
        if self.manager.is_season_locked(season):
            messagebox.showerror(
                "Season Locked",
                f"Season {season} stats cannot be changed. Please select 2025-26."
            )
            return

        selected_text = self.player_var.get()
        if not selected_text:
            messagebox.showerror("No player", "Please select a player")
            return
        player_id = selected_text.split(" | ")[0]
        try:
            stat_texts = {field: var.get() for field, var in self.stat_vars.items()}
            self.manager.add_matchday_stats(player_id, stat_texts, season=season)
            messagebox.showinfo("Saved", f"Match day stats added to {season}")
            self.clear_stats()
            self.on_player_selected()
            self.on_change()
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))

    # Reset minutes to 90 and all other stat boxes to 0
    def clear_stats(self):
        for field in STAT_FIELDS:
            self.stat_vars[field].set("90" if field == "minutes" else "0")
