import tkinter as tk
from tkinter import ttk, messagebox
from models import STAT_FIELDS


class MatchDayTab(ttk.Frame):
    def __init__(self, parent, manager, on_change):
        super().__init__(parent, padding=10)
        self.manager = manager
        self.on_change = on_change

        self.season_note_var = tk.StringVar()
        self.player_var = tk.StringVar()
        self.info_var = tk.StringVar(value="Select a player to view current season appearances and minutes.")
        self.stat_vars = {}
        for field in STAT_FIELDS:
            default_val = "90" if field == "minutes" else "0"
            self.stat_vars[field] = tk.StringVar(value=default_val)

        self.build_ui()

    def build_ui(self):
        top_frame = ttk.LabelFrame(self, text="Select Player", padding=8)
        top_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(top_frame, textvariable=self.season_note_var, font=("Arial", 9, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", padx=4, pady=(0, 6)
        )

        ttk.Label(top_frame, text="Player:").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        self.player_combo = ttk.Combobox(
            top_frame, textvariable=self.player_var, state="readonly", width=40
        )
        self.player_combo.grid(row=1, column=1, columnspan=2, sticky="w", padx=4, pady=4)
        self.player_combo.bind("<<ComboboxSelected>>", self.on_player_selected)

        ttk.Label(top_frame, textvariable=self.info_var).grid(
            row=2, column=0, columnspan=3, sticky="w", padx=4, pady=4
        )

        stats_frame = ttk.LabelFrame(self, text="Match Day Statistics (2-Column Grid — Adds 1 Appearance)", padding=10)
        stats_frame.pack(fill="x", pady=(0, 10))

        for index, field in enumerate(STAT_FIELDS):
            row = index % 6
            col = (index // 6) * 2
            label_text = field.replace("_", " ").title() + ":"
            ttk.Label(stats_frame, text=label_text, width=16).grid(row=row, column=col, sticky="w", padx=10, pady=5)
            ttk.Entry(stats_frame, textvariable=self.stat_vars[field], width=12).grid(
                row=row, column=col + 1, sticky="w", padx=10, pady=5
            )

        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill="x")
        self.add_btn = ttk.Button(btn_frame, text="Add Match Day Stats", command=self.on_add)
        self.add_btn.pack(side="left", padx=4)
        ttk.Button(btn_frame, text="Reset Stats", command=self.clear_stats).pack(side="left", padx=4)

    def refresh(self):
        season = self.manager.get_current_season()
        if self.manager.is_season_locked(season):
            self.season_note_var.set(
                f"Season {season} is Completed (read-only). Switch Active Season View above to an Active season to record matchdays."
            )
            self.add_btn.state(["disabled"])
        else:
            self.season_note_var.set(f"Season {season} is Active — ready to record new match day statistics.")
            self.add_btn.state(["!disabled"])

        labels = self.manager.get_player_labels(season)
        self.player_combo["values"] = labels
        current = self.player_var.get()
        if current not in labels:
            self.player_var.set("")
            self.info_var.set(f"Select a player from {season} to view current appearances and minutes.")
        else:
            self.on_player_selected()

    def on_player_selected(self, event=None):
        selected_text = self.player_var.get()
        if not selected_text:
            return
        season = self.manager.get_current_season()
        player_id = selected_text.split(" | ")[0]
        player = self.manager.find_player(player_id, season=season)
        if player is not None:
            self.info_var.set(
                f"[{season}] {player.name} | {player.team} | {player.position} | "
                f"Appearances: {player.appearances} | Minutes: {player.stats['minutes']}"
            )

    def on_add(self):
        season = self.manager.get_current_season()
        if self.manager.is_season_locked(season):
            messagebox.showerror(
                "Season Locked",
                f"Season {season} is completed and locked. Switch to an Active season.",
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

    def clear_stats(self):
        for field in STAT_FIELDS:
            self.stat_vars[field].set("90" if field == "minutes" else "0")
