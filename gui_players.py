# gui_players.py - Players tab with Season selector for viewing, creating (2025-26), searching, and deleting players

import tkinter as tk
from tkinter import ttk, messagebox
from models import POSITIONS, SEASONS


class PlayersTab(ttk.Frame):
    """GUI tab for managing player records across seasons."""

    # Initialize variables and build the season bar, form, and player table
    def __init__(self, parent, manager, on_change):
        super().__init__(parent, padding=10)
        self.manager = manager
        self.on_change = on_change

        self.season_var = tk.StringVar(value="2024-25")
        self.season_note_var = tk.StringVar()
        self.name_var = tk.StringVar()
        self.team_var = tk.StringVar()
        self.jersey_var = tk.StringVar()
        self.position_var = tk.StringVar()
        self.id_var = tk.StringVar()
        self.search_var = tk.StringVar()
        self.filter_var = tk.StringVar(value="All")

        self.build_form()
        self.build_table()

    # Build the Season selector, Create Player form, and search/filter bar
    def build_form(self):
        season_bar = ttk.Frame(self)
        season_bar.pack(fill="x", pady=(0, 8))
        ttk.Label(season_bar, text="Season:").pack(side="left", padx=(0, 4))
        season_combo = ttk.Combobox(
            season_bar, textvariable=self.season_var, values=SEASONS, state="readonly", width=10
        )
        season_combo.pack(side="left", padx=4)
        season_combo.bind("<<ComboboxSelected>>", lambda e: self.on_season_changed())
        ttk.Label(season_bar, textvariable=self.season_note_var).pack(side="left", padx=12)

        form_frame = ttk.LabelFrame(self, text="Create Player (2025-26 Season)", padding=8)
        form_frame.pack(fill="x", pady=(0, 8))

        ttk.Label(form_frame, text="Player Name:").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(form_frame, textvariable=self.name_var, width=22).grid(row=0, column=1, sticky="w", padx=4, pady=4)

        ttk.Label(form_frame, text="Team:").grid(row=0, column=2, sticky="w", padx=4, pady=4)
        self.team_combo = ttk.Combobox(
            form_frame, textvariable=self.team_var, values=self.manager.get_team_names(), state="readonly", width=22
        )
        self.team_combo.grid(row=0, column=3, sticky="w", padx=4, pady=4)
        self.team_combo.bind("<<ComboboxSelected>>", self.update_id_preview)

        ttk.Label(form_frame, text="Jersey (1-99):").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(form_frame, textvariable=self.jersey_var, width=10).grid(row=1, column=1, sticky="w", padx=4, pady=4)
        self.jersey_var.trace_add("write", self.update_id_preview)

        ttk.Label(form_frame, text="Position:").grid(row=1, column=2, sticky="w", padx=4, pady=4)
        self.pos_combo = ttk.Combobox(
            form_frame, textvariable=self.position_var, values=POSITIONS, state="readonly", width=10
        )
        self.pos_combo.grid(row=1, column=3, sticky="w", padx=4, pady=4)

        ttk.Label(form_frame, text="Generated ID:").grid(row=1, column=4, sticky="w", padx=4, pady=4)
        ttk.Entry(form_frame, textvariable=self.id_var, state="readonly", width=12).grid(
            row=1, column=5, sticky="w", padx=4, pady=4
        )

        btn_frame = ttk.Frame(form_frame)
        btn_frame.grid(row=2, column=0, columnspan=6, sticky="w", pady=(6, 2))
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

    # Build the Treeview table displaying all players for the selected season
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

    # Update season lock status note and refresh table when season changes
    def on_season_changed(self):
        self.search_var.set("")
        self.filter_var.set("All")
        self.refresh()

    # Update the Generated ID box live as team or jersey changes
    def update_id_preview(self, *args):
        preview = self.manager.preview_player_id(self.team_var.get(), self.jersey_var.get())
        self.id_var.set(preview)

    # Populate the table with a list of Player objects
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

    # Reload players and update the season note for the currently selected season
    def refresh(self):
        season = self.season_var.get()
        if self.manager.is_season_locked(season):
            self.season_note_var.set(
                f"Season {season} stats are locked (delete is allowed). Switch to 2025-26 to create new players."
            )
            self.create_btn.state(["disabled"])
        else:
            self.season_note_var.set(f"Season {season} is editable (create, search, delete, and add match day stats).")
            self.create_btn.state(["!disabled"])

        self.fill_table(self.manager.get_all_players(season))

    # Create a new player in the selected season (only allowed in 2025-26)
    def on_create(self):
        season = self.season_var.get()
        try:
            player = self.manager.create_player(
                self.name_var.get(),
``                self.team_var.get(),
                self.jersey_var.get(),
                self.position_var.get(),
                season=season,
            )
            messagebox.showinfo("Success", f"Player created in {season} with ID {player.player_id}")
            self.clear_form()
            self.on_change()
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))

    # Delete the currently selected player from the selected season (allowed in both seasons)
    def on_delete(self):
        season = self.season_var.get()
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

    # Filter the table by search keyword and position within the selected season
    def on_search(self):
        season = self.season_var.get()
        results = self.manager.search_players(self.search_var.get(), self.filter_var.get(), season=season)
        self.fill_table(results)
        if len(results) == 0:
            messagebox.showinfo("Search", "No players found")

    # Clear search filters and display all players in the selected season
    def on_show_all(self):
        self.search_var.set("")
        self.filter_var.set("All")
        self.refresh()

    # Reset all Create Player form fields
    def clear_form(self):
        self.name_var.set("")
        self.team_var.set("")
        self.jersey_var.set("")
        self.position_var.set("")
        self.id_var.set("")
