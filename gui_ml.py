# gui_ml.py - ML & Charts tab: pick a player and visualize their K nearest performers using KNN

import tkinter as tk
from tkinter import ttk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from models import SEASONS
import ml_model


class MLChartsTab(ttk.Frame):
    """GUI tab for finding a player's K nearest performers via KNN and visualizing them with 3 charts."""

    # Initialize variables and build the two-column layout
    def __init__(self, parent, manager, on_change):
        super().__init__(parent, padding=10)
        self.manager = manager
        self.on_change = on_change

        self.season_var = tk.StringVar(value="2024-25")
        self.player_var = tk.StringVar()
        self.k_var = tk.StringVar(value="5")
        self.chart_var = tk.StringVar(value="Scatter Plot: KNN Neighborhood Map")
        self.summary_var = tk.StringVar(value="Select a season and player to find K nearest performers.")
        self.last_result = None

        self.build_ui()

    # Build the left KNN controls/results table and right Matplotlib chart panel
    def build_ui(self):
        left_frame = ttk.Frame(self, width=380)
        left_frame.pack(side="left", fill="y", padx=(0, 10))

        # --- Controls frame ---
        ctrl_frame = ttk.LabelFrame(left_frame, text="KNN Nearest Performers", padding=8)
        ctrl_frame.pack(fill="x", pady=(0, 10))

        # Season selector
        row0 = ttk.Frame(ctrl_frame)
        row0.pack(fill="x", pady=3)
        ttk.Label(row0, text="Season:", width=11).pack(side="left")
        season_combo = ttk.Combobox(
            row0, textvariable=self.season_var, values=SEASONS, state="readonly", width=12
        )
        season_combo.pack(side="left", padx=4)
        season_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh())

        # Player selector
        row1 = ttk.Frame(ctrl_frame)
        row1.pack(fill="x", pady=3)
        ttk.Label(row1, text="Player:", width=11).pack(side="left")
        self.player_combo = ttk.Combobox(
            row1, textvariable=self.player_var, state="readonly", width=24
        )
        self.player_combo.pack(side="left", padx=4)
        self.player_combo.bind("<<ComboboxSelected>>", lambda e: self.run_knn())

        # K neighbors selector + button
        row2 = ttk.Frame(ctrl_frame)
        row2.pack(fill="x", pady=3)
        ttk.Label(row2, text="Neighbors (k):", width=11).pack(side="left")
        k_combo = ttk.Combobox(
            row2, textvariable=self.k_var, values=("3", "5", "7", "9"), state="readonly", width=6
        )
        k_combo.pack(side="left", padx=4)
        k_combo.bind("<<ComboboxSelected>>", lambda e: self.run_knn())
        ttk.Button(row2, text="Find Nearest", command=self.run_knn).pack(side="left", padx=8)

        ttk.Label(
            ctrl_frame,
            textvariable=self.summary_var,
            justify="left",
            wraplength=350,
        ).pack(anchor="w", pady=(6, 2))

        # --- K Nearest Performers Table ---
        table_frame = ttk.LabelFrame(left_frame, text="K Nearest Performers Table", padding=8)
        table_frame.pack(fill="both", expand=True)

        cols = ("rank", "name", "team", "pos", "sim")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", height=10)
        self.tree.heading("rank", text="#")
        self.tree.heading("name", text="Player")
        self.tree.heading("team", text="Team")
        self.tree.heading("pos", text="Pos")
        self.tree.heading("sim", text="Match %")

        self.tree.column("rank", width=32, anchor="center")
        self.tree.column("name", width=125, anchor="w")
        self.tree.column("team", width=110, anchor="w")
        self.tree.column("pos", width=40, anchor="center")
        self.tree.column("sim", width=58, anchor="center")
        self.tree.pack(fill="both", expand=True)

        # --- Right panel: 3 Matplotlib Visualizations ---
        right_frame = ttk.LabelFrame(self, text="KNN Result Visualizations (Matplotlib)", padding=8)
        right_frame.pack(side="right", fill="both", expand=True)

        chart_bar = ttk.Frame(right_frame)
        chart_bar.pack(fill="x", pady=(0, 6))
        ttk.Label(chart_bar, text="Visualization:").pack(side="left", padx=(0, 4))
        chart_options = (
            "Scatter Plot: KNN Neighborhood Map",
            "Bar Chart: KNN Similarity Match %",
            "Grouped Bar Chart: Player vs K Neighbors Stats",
        )
        chart_combo = ttk.Combobox(
            chart_bar, textvariable=self.chart_var, values=chart_options, state="readonly", width=42
        )
        chart_combo.pack(side="left", padx=4)
        chart_combo.bind("<<ComboboxSelected>>", lambda e: self.draw_chart())
        ttk.Button(chart_bar, text="Redraw", command=self.draw_chart).pack(side="left", padx=4)

        self.figure = Figure(figsize=(6.8, 5.2), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=right_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    # Refresh the eligible player dropdown for the chosen season and re-run KNN
    def refresh(self):
        season = self.season_var.get()
        df = self.manager.get_dataframe(season)
        min_mins = self.manager.get_min_minutes(season)

        eligible_names = sorted(df[df["minutes"] >= min_mins]["name"].tolist()) if not df.empty else []
        self.player_combo["values"] = eligible_names

        if eligible_names:
            if self.player_var.get() not in eligible_names:
                self.player_var.set(eligible_names[0])
        else:
            self.player_var.set("")

        self.run_knn()

    # Run KNN to find the K nearest performers around the selected player
    def run_knn(self):
        season = self.season_var.get()
        player_name = self.player_var.get()
        k = int(self.k_var.get())

        self.tree.delete(*self.tree.get_children())

        if not player_name:
            self.last_result = {
                "error": (
                    f"No players with recorded minutes in season {season} yet.\n"
                    "Go to Match Day tab (select 2025-26) to add player stats first."
                )
            }
            self.summary_var.set(self.last_result["error"])
            self.draw_chart()
            return

        df = self.manager.get_dataframe(season)
        min_mins = self.manager.get_min_minutes(season)
        result = ml_model.find_k_nearest_performers(df, player_name, k=k, min_minutes=min_mins)
        self.last_result = result

        if result["error"]:
            self.summary_var.set(result["error"])
        else:
            t = result["target"]
            self.summary_var.set(
                f"Season {season} | {t['name']} ({t['team']}, {t['position']})\n"
                f"Apps: {t['appearances']} | Mins: {t['minutes']} | "
                f"Goals/90: {t['goals_per90']} | Ast/90: {t['assists_per90']} | Tkl/90: {t['tackles_per90']}"
            )
            for n in result["neighbors"]:
                self.tree.insert(
                    "",
                    "end",
                    values=(n["rank"], n["name"], n["team"], n["position"], f"{n['similarity']}%"),
                )

        self.draw_chart()

    # Draw whichever of the 3 KNN visualizations is selected
    def draw_chart(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)

        if not self.last_result or self.last_result.get("error"):
            msg = self.last_result["error"] if self.last_result else "Select a player to view KNN charts."
            ax.text(0.5, 0.5, msg, ha="center", va="center", wrap=True)
            ax.axis("off")
            self.canvas.draw()
            return

        choice = self.chart_var.get()
        if choice == "Scatter Plot: KNN Neighborhood Map":
            self._plot_neighborhood_scatter(ax)
        elif choice == "Bar Chart: KNN Similarity Match %":
            self._plot_similarity_bar(ax)
        elif choice == "Grouped Bar Chart: Player vs K Neighbors Stats":
            self._plot_stat_comparison(ax)

        self.figure.tight_layout()
        self.canvas.draw()

    # Visualization 1: Scatter Plot showing the selected player connected to their K nearest neighbors
    def _plot_neighborhood_scatter(self, ax):
        target = self.last_result["target"]
        neighbors = self.last_result["neighbors"]
        eligible = self.last_result["eligible_df"]
        season = self.season_var.get()

        # Use Goalkeeper axes when a GKP is selected, otherwise Shots/90 vs Tackles/90
        if target["position"] == "GKP":
            x_col, y_col = "saves_per90", "clean_sheets_per90"
            x_label, y_label = "Saves per 90 Minutes", "Clean Sheets per 90 Minutes"
        else:
            x_col, y_col = "shots_per90", "tackles_per90"
            x_label, y_label = "Shots per 90 Minutes", "Tackles per 90 Minutes"

        # Plot all eligible players in light gray in the background
        ax.scatter(
            eligible[x_col], eligible[y_col],
            color="#cccccc", alpha=0.55, s=30, label="Other Players"
        )

        # Draw dashed KNN connection lines from selected player to each of the K nearest neighbors
        for n in neighbors:
            ax.plot(
                [target[x_col], n[x_col]],
                [target[y_col], n[y_col]],
                color="#1f77b4", linestyle="--", linewidth=1.2, alpha=0.75
            )

        # Highlight the K nearest neighbors in blue and label them
        ax.scatter(
            [n[x_col] for n in neighbors],
            [n[y_col] for n in neighbors],
            color="#1f77b4", s=85, zorder=4, label=f"{len(neighbors)} Nearest Performers"
        )
        for n in neighbors:
            ax.annotate(
                n["name"],
                (n[x_col], n[y_col]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
                color="#104e8b",
            )

        # Highlight the selected player as a red star
        ax.scatter(
            [target[x_col]], [target[y_col]],
            color="#d62728", marker="*", s=240, zorder=5, label=f"Selected: {target['name']}"
        )
        ax.annotate(
            target["name"],
            (target[x_col], target[y_col]),
            textcoords="offset points",
            xytext=(6, -12),
            fontsize=9,
            fontweight="bold",
            color="#a31515",
        )

        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(f"KNN Neighborhood Map ({season}) - {target['name']} (k={len(neighbors)})")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.35)

    # Visualization 2: Horizontal Bar Chart of Similarity Match % for the K nearest performers
    def _plot_similarity_bar(self, ax):
        target = self.last_result["target"]
        neighbors = list(reversed(self.last_result["neighbors"]))
        season = self.season_var.get()

        labels = [f"{n['name']} ({n['position']})" for n in neighbors]
        sims = [n["similarity"] for n in neighbors]

        bars = ax.barh(labels, sims, color="#2b7bba", height=0.55)
        ax.set_xlim(0, 112)
        ax.set_xlabel("KNN Similarity Match (%)")
        ax.set_title(f"Top {len(neighbors)} Nearest Performers to {target['name']} ({season})")
        ax.grid(axis="x", linestyle="--", alpha=0.4)

        for bar, val in zip(bars, sims):
            ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val}%", va="center", fontweight="bold")

    # Visualization 3: Grouped Bar Chart comparing Selected Player vs Average of K Nearest Neighbors
    def _plot_stat_comparison(self, ax):
        target = self.last_result["target"]
        avg_stats = self.last_result["avg_neighbor_stats"]
        k = len(self.last_result["neighbors"])
        season = self.season_var.get()

        if target["position"] == "GKP":
            compare_fields = [
                ("saves_per90", "Saves/90"),
                ("clean_sheets_per90", "CS/90"),
                ("clearances_per90", "Clr/90"),
                ("tackles_per90", "Tkl/90"),
            ]
        else:
            compare_fields = [
                ("goals_per90", "Goals/90"),
                ("assists_per90", "Ast/90"),
                ("shots_per90", "Shots/90"),
                ("tackles_per90", "Tackles/90"),
                ("interceptions_per90", "Int/90"),
            ]

        labels = [lbl for _, lbl in compare_fields]
        player_vals = [target[f] for f, _ in compare_fields]
        neighbor_vals = [avg_stats[f] for f, _ in compare_fields]

        x = np.arange(len(labels))
        width = 0.36

        bars1 = ax.bar(x - width / 2, player_vals, width, label=target["name"], color="#d62728")
        bars2 = ax.bar(x + width / 2, neighbor_vals, width, label=f"Avg of {k} Nearest Neighbors", color="#1f77b4")

        for bar in bars1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
        for bar in bars2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Per-90 Minutes Average")
        ax.set_title(f"Per-90 Stats: {target['name']} vs {k} Nearest Performers ({season})")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
