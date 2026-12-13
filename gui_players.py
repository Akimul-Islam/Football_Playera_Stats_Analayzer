import tkinter as tk
from tkinter import ttk, messagebox
from models import POSITIONS, STAT_FIELDS


class PlayersTab(ttk.Frame):
    def __init__(self, parent, manager, on_change):
        super().__init__(parent, padding=10)
        self.manager = manager
        self.on_change = on_change

        self.season_note_var = tk.StringVar()
        self.name_var = tk.StringVar()
        self.team_var = tk.StringVar()
        self.jersey_var = tk.StringVar()
        self.position_var = tk.StringVar()
        self.id_var = tk.StringVar()
        self.include_stats_var = tk.BooleanVar(value=False)
        self.init_apps_var = tk.StringVar(value="1")
        self.init_stat_vars = {
            field: tk.StringVar(value="90" if field == "minutes" else "0")
            for field in STAT_FIELDS
        }

        self.search_var = tk.StringVar()
        self.filter_var = tk.StringVar(value="All")

        self.build_form()
        self.build_table()

    def build_form(self):
        note_bar = ttk.Frame(self)
        note_bar.pack(fill="x", pady=(0, 6))
        ttk.Label(note_bar, textvariable=self.season_note_var, font=("Arial", 9, "bold")).pack(side="left")

        self.form_frame = ttk.LabelFrame(self, text="Create Player", padding=8)
        self.form_frame.pack(fill="x", pady=(0, 8))

        ttk.Label(self.form_frame, text="Player Name:").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(self.form_frame, textvariable=self.name_var, width=22).grid(row=0, column=1, sticky="w", padx=4, pady=4)

        ttk.Label(self.form_frame, text="Team:").grid(row=0, column=2, sticky="w", padx=4, pady=4)
        self.team_combo = ttk.Combobox(
            self.form_frame, textvariable=self.team_var, values=self.manager.get_team_names(), state="readonly", width=22
        )
        self.team_combo.grid(row=0, column=3, sticky="w", padx=4, pady=4)
        self.team_combo.bind("<<ComboboxSelected>>", self.update_id_preview)

        ttk.Label(self.form_frame, text="Jersey (1-99):").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(self.form_frame, textvariable=self.jersey_var, width=10).grid(row=1, column=1, sticky="w", padx=4, pady=4)
        self.jersey_var.trace_add("write", self.update_id_preview)

        ttk.Label(self.form_frame, text="Position:").grid(row=1, column=2, sticky="w", padx=4, pady=4)
        self.pos_combo = ttk.Combobox(
            self.form_frame, textvariable=self.position_var, values=POSITIONS, state="readonly", width=10
        )
        self.pos_combo.grid(row=1, column=3, sticky="w", padx=4, pady=4)

        ttk.Label(self.form_frame, text="Generated ID:").grid(row=1, column=4, sticky="w", padx=4, pady=4)
        ttk.Entry(self.form_frame, textvariable=self.id_var, state="readonly", width=12).grid(
            row=1, column=5, sticky="w", padx=4, pady=4
        )

        self.init_toggle = ttk.Checkbutton(
            self.form_frame,
            text="Include Initial Stats",
            variable=self.include_stats_var,
            command=self._toggle_initial_stats,
        )
        self.init_toggle.grid(row=0, column=4, columnspan=2, sticky="w", padx=4, pady=4)

        self.init_stats_frame = ttk.Frame(self.form_frame, padding=(4, 6, 4, 2))
        ttk.Label(self.init_stats_frame, text="Appearances:").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(self.init_stats_frame, textvariable=self.init_apps_var, width=7).grid(
            row=0, column=1, sticky="w", padx=4, pady=2
        )

        for idx, field in enumerate(STAT_FIELDS):
            r = 1 + (idx // 6)
            c = (idx % 6) * 2
            lbl = field.replace("_", " ").title() + ":"
            ttk.Label(self.init_stats_frame, text=lbl).grid(row=r, column=c, sticky="w", padx=4, pady=2)
            ttk.Entry(self.init_stats_frame, textvariable=self.init_stat_vars[field], width=7).grid(
                row=r, column=c + 1, sticky="w", padx=4, pady=2
            )

        btn_frame = ttk.Frame(self.form_frame)
        btn_frame.grid(row=3, column=0, columnspan=6, sticky="w", pady=(6, 2))
        self.create_btn = ttk.Button(btn_frame, text="Create", command=self.on_create)
        self.create_btn.pack(side="left", padx=4)
        ttk.Button(btn_frame, text="Clear Form", command=self.clear_form).pack(side="left", padx=4)
        ttk.Button(btn_frame, text="Delete Selected", command=self.on_delete).pack(side="left", padx=4)

        search_frame = ttk.Frame(self)
        search_frame.pack(fill="x", pady=(0, 8))
        ttk.Label(search_frame, text="Search (ID / Name / Team):").pack(side="left", padx=(0, 4))
        ttk.Entry(search_frame, textvariable=self.search_var, width=24).pack(side="left", padx=4)
        ttk.Label(search_frame, text="Position Filter:").pack(side="left", padx=(8, 4))
        ttk.Combobox(
            search_frame, textvariable=self.filter_var, values=("All",) + POSITIONS, state="readonly", width=8
        ).pack(side="left", padx=4)
        ttk.Button(search_frame, text="Search", command=self.on_search).pack(side="left", padx=4)
        ttk.Button(search_frame, text="Refresh", command=self.on_show_all).pack(side="left", padx=4)

    def _toggle_initial_stats(self):
        if self.include_stats_var.get():
            self.init_stats_frame.grid(row=2, column=0, columnspan=6, sticky="ew", pady=(4, 2))
        else:
            self.init_stats_frame.grid_forget()

    def build_table(self):
        table_frame = ttk.Frame(self)
        table_frame.pack(fill="both", expand=True)

        columns = ("player_id", "name", "team", "jersey", "position", "appearances", "minutes", "goals", "assists")
        headings = ("Player ID", "Name", "Team", "Jersey", "Position", "Apps", "Minutes", "Goals", "Assists")
        widths = (90, 185, 175, 65, 75, 65, 80, 65, 65)

        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings")
        for col, title, width in zip(columns, headings, widths):
            self.tree.heading(col, text=title)
            anchor = "w" if col in ("name", "team") else "center"
            self.tree.column(col, width=width, anchor=anchor)

        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)

        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def update_id_preview(self, *args):
        preview = self.manager.preview_player_id(self.team_var.get(), self.jersey_var.get())
        self.id_var.set(preview)

    def fill_table(self, player_list):
        self.tree.delete(*self.tree.get_children())
        for player in player_list:
            self.tree.insert(
                "",
                "end",
                values=(
                    player.player_id,
                    player.name,
                    player.team,
                    player.jersey,
                    player.position,
                    player.appearances,
                    player.stats["minutes"],
                    player.stats["goals"],
                    player.stats["assists"],
                ),
            )

    def refresh(self):
        season = self.manager.get_current_season()
        self.form_frame.configure(text=f"Create Player ({season})")
        if self.manager.is_season_locked(season):
            self.season_note_var.set(
                f"Season {season} is Completed (stats locked; player deletion allowed). Switch to an Active season to create players."
            )
            self.create_btn.state(["disabled"])
        else:
            self.season_note_var.set(
                f"Season {season} is Active (create players, toggle optional initial stats, search, and delete)."
            )
            self.create_btn.state(["!disabled"])

        kw = self.search_var.get().strip()
        pos_f = self.filter_var.get()
        if kw or pos_f != "All":
            self.fill_table(self.manager.search_players(kw, pos_f, season=season))
        else:
            self.fill_table(self.manager.get_all_players(season))

    def on_create(self):
        season = self.manager.get_current_season()
        try:
            stat_texts = {f: var.get() for f, var in self.init_stat_vars.items()}
            player = self.manager.create_player(
                self.name_var.get(),
                self.team_var.get(),
                self.jersey_var.get(),
                self.position_var.get(),
                season=season,
                include_initial_stats=self.include_stats_var.get(),
                appearances_text=self.init_apps_var.get(),
                stat_texts=stat_texts,
            )
            messagebox.showinfo("Success", f"Player created in {season} with ID {player.player_id}")
            self.clear_form()
            self.on_change()
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))

    def on_delete(self):
        season = self.manager.get_current_season()
        selected = self.tree.focus()
        if not selected:
            messagebox.showerror("No selection", "Please select a player in the table to delete")
            return
        values = self.tree.item(selected, "values")
        if not values:
            messagebox.showerror("No selection", "Please select a player in the table to delete")
            return
        player_id = values[0]
        if not messagebox.askyesno("Confirm Delete", f"Delete player {player_id} from season {season}?"):
            return
        try:
            self.manager.delete_player(player_id, season=season)
            messagebox.showinfo("Deleted", f"Player {player_id} was deleted from {season}")
            self.on_change()
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))

    def on_search(self):
        season = self.manager.get_current_season()
        results = self.manager.search_players(self.search_var.get(), self.filter_var.get(), season=season)
        self.fill_table(results)
        if len(results) == 0:
            messagebox.showinfo("Search", "No players found")

    def on_show_all(self):
        self.search_var.set("")
        self.filter_var.set("All")
        self.refresh()

    def clear_form(self):
        self.name_var.set("")
        self.team_var.set("")
        self.jersey_var.set("")
        self.position_var.set("")
        self.id_var.set("")
        self.init_apps_var.set("1")
        for field in STAT_FIELDS:
            self.init_stat_vars[field].set("90" if field == "minutes" else "0")
