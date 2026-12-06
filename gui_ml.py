# gui_ml.py - ML & Charts tab: KNN Nearest Performers + Scatter, Line, and Confusion Matrix Heatmap

import tkinter as tk
from tkinter import ttk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from models import POSITIONS, SEASONS
import ml_model


class MLChartsTab(ttk.Frame):
    """GUI tab for KNN nearest performers and 3 ML visualizations (Scatter, Line, Confusion Matrix Heatmap)."""

    # Initialize variables and build the two-column layout
    def __init__(self, parent, manager, on_change):
        super().__init__(parent, padding=10)
        self.manager = manager
        self.on_change = on_change

        self.season_var = tk.StringVar(value="2024-25")
        self.player_var = tk.StringVar()
        self.k_var = tk.StringVar(value="5")
        self.chart_var = tk.StringVar(value="Scatter Plot: KNN Neighborhood Map")
        self.summary_var = tk.StringVar(value="Select a season and player to view KNN results.")
        self.last_neighbor_result = None
        self.last_eval_result = None

        self.build_ui()

    # Build the left KNN controls/results table and right Matplotlib chart panel
    def build_ui(self):
        left_frame = ttk.Frame(self, width=380)
        left_frame.pack(side="left", fill="y", padx=(0, 10))

        # --- Controls frame ---
        ctrl_frame = ttk.LabelFrame(left_frame, text="KNN Nearest Performers", padding=8)
        ctrl_frame.pack(fill="x", pady=(0, 10))

        row0 = ttk.Frame(ctrl_frame)
        row0.pack(fill="x", pady=3)
        ttk.Label(row0, text="Season:", width=11).pack(side="left")
        season_combo = ttk.Combobox(
            row0, textvariable=self.season_var, values=SEASONS, state="readonly", width=12
        )
        season_combo.pack(side="left", padx=4)
        season_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh())

        row1 = ttk.Frame(ctrl_frame)
        row1.pack(fill="x", pady=3)
        ttk.Label(row1, text="Player:", width=11).pack(side="left")
        self.player_combo = ttk.Combobox(
            row1, textvariable=self.player_var, state="readonly", width=24
        )
        self.player_combo.pack(side="left", padx=4)
        self.player_combo.bind("<<ComboboxSelected>>", lambda e: self.run_knn())

        row2 = ttk.Frame(ctrl_frame)
        row2.pack(fill="x", pady=3)
        ttk.Label(row2, text="Neighbors (k):", width=11).pack(side="left")
        k_combo = ttk.Combobox(
            row2, textvariable=self.k_var, values=("1", "3", "5", "7", "9", "11", "13"), state="readonly", width=6
        )
        k_combo.pack(side="left", padx=4)
        k_combo.bind("<<ComboboxSelected>>", lambda e: self.run_knn())
        ttk.Button(row2, text="Run KNN", command=self.run_knn).pack(side="left", padx=8)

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

        # --- Right panel: 3 ML Visualizations (Scatter, Line, Confusion Matrix Heatmap) ---
        right_frame = ttk.LabelFrame(self, text="KNN Result Visualizations (Matplotlib)", padding=8)
        right_frame.pack(side="right", fill="both", expand=True)

        chart_bar = ttk.Frame(right_frame)
        chart_bar.pack(fill="x", pady=(0, 6))
        ttk.Label(chart_bar, text="Visualization:").pack(side="left", padx=(0, 4))
        chart_options = (
            "Scatter Plot: KNN Neighborhood Map",
            "Line Chart: KNN Accuracy vs K",
            "Heatmap: KNN Confusion Matrix",
        )
        chart_combo = ttk.Combobox(
            chart_bar, textvariable=self.chart_var, values=chart_options, state="readonly", width=36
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

    # Run KNN nearest performers and KNN evaluation for the selected season and k
    def run_knn(self):
        season = self.season_var.get()
        player_name = self.player_var.get()
        k = int(self.k_var.get())

        self.tree.delete(*self.tree.get_children())

        df = self.manager.get_dataframe(season)
        min_mins = self.manager.get_min_minutes(season)

        self.last_eval_result = ml_model.evaluate_knn_classifier(df, k=k, min_minutes=min_mins)

        if not player_name:
            self.last_neighbor_result = {
                "error": (
                    f"No players with recorded minutes in season {season} yet.\n"
                    "Go to Match Day tab (select 2025-26) to add player stats first."
                )
            }
            self.summary_var.set(self.last_neighbor_result["error"])
            self.draw_chart()
            return

        result = ml_model.find_k_nearest_performers(df, player_name, k=k, min_minutes=min_mins)
        self.last_neighbor_result = result

        if result["error"]:
            self.summary_var.set(result["error"])
        else:
            t = result["target"]
            acc_line = ""
            if self.last_eval_result and not self.last_eval_result.get("error"):
                acc_line = f"\nKNN Model Accuracy (k={k}): {self.last_eval_result['accuracy']}%"

            self.summary_var.set(
                f"Season {season} | {t['name']} ({t['team']}, {t['position']})\n"
                f"Apps: {t['appearances']} | Mins: {t['minutes']} | "
                f"Goals/90: {t['goals_per90']} | Ast/90: {t['assists_per90']}{acc_line}"
            )
            for n in result["neighbors"]:
                self.tree.insert(
                    "",
                    "end",
                    values=(n["rank"], n["name"], n["team"], n["position"], f"{n['similarity']}%"),
                )

        self.draw_chart()

    # Draw whichever of the 3 ML visualizations (Scatter, Line, Confusion Matrix Heatmap) is selected
    def draw_chart(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        choice = self.chart_var.get()

        if choice == "Scatter Plot: KNN Neighborhood Map":
            self._plot_neighborhood_scatter(ax)
        elif choice == "Line Chart: KNN Accuracy vs K":
            self._plot_accuracy_vs_k(ax)
        elif choice == "Heatmap: KNN Confusion Matrix":
            self._plot_confusion_matrix(ax)

        self.figure.tight_layout()
        self.canvas.draw()

    # Visualization 1: Scatter Plot showing the selected player connected to their K nearest neighbors
    def _plot_neighborhood_scatter(self, ax):
        if not self.last_neighbor_result or self.last_neighbor_result.get("error"):
            msg = self.last_neighbor_result["error"] if self.last_neighbor_result else "Select a player."
            ax.text(0.5, 0.5, msg, ha="center", va="center", wrap=True)
            ax.axis("off")
            return

        target = self.last_neighbor_result["target"]
        neighbors = self.last_neighbor_result["neighbors"]
        eligible = self.last_neighbor_result["eligible_df"]
        season = self.season_var.get()

        if target["position"] == "GKP":
            x_col, y_col = "saves_per90", "clean_sheets_per90"
            x_label, y_label = "Saves per 90 Minutes", "Clean Sheets per 90 Minutes"
        else:
            x_col, y_col = "shots_per90", "tackles_per90"
            x_label, y_label = "Shots per 90 Minutes", "Tackles per 90 Minutes"

        ax.scatter(
            eligible[x_col], eligible[y_col],
            color="#cccccc", alpha=0.55, s=30, label="Other Players"
        )

        # Draw dashed KNN connection lines from selected player to each nearest neighbor
        for n in neighbors:
            ax.plot(
                [target[x_col], n[x_col]],
                [target[y_col], n[y_col]],
                color="#1f77b4", linestyle="--", linewidth=1.2, alpha=0.75
            )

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

    # Visualization 2: Line Chart of KNN Accuracy across K = 1, 3, 5, 7, 9, 11, 13
    def _plot_accuracy_vs_k(self, ax):
        season = self.season_var.get()
        df = self.manager.get_dataframe(season)
        min_mins = self.manager.get_min_minutes(season)

        k_vals, acc_vals = ml_model.evaluate_knn_over_k(
            df, k_values=(1, 3, 5, 7, 9, 11, 13), min_minutes=min_mins
        )
        if not k_vals:
            ax.text(
                0.5, 0.5,
                f"Need at least 10 players with recorded minutes in {season}\nto plot KNN Accuracy vs K.",
                ha="center", va="center", wrap=True
            )
            ax.axis("off")
            return

        selected_k = int(self.k_var.get())
        ax.plot(k_vals, acc_vals, marker="o", linewidth=2.2, color="#2b7bba", label="KNN Accuracy")

        if selected_k in k_vals:
            idx = k_vals.index(selected_k)
            ax.scatter([selected_k], [acc_vals[idx]], color="#d62728", s=110, zorder=5, label=f"Selected k={selected_k}")

        for k_val, acc in zip(k_vals, acc_vals):
            ax.text(k_val, acc + 1.2, f"{acc}%", ha="center", va="bottom", fontsize=9)

        ax.set_xticks(k_vals)
        ax.set_ylim(max(0, min(acc_vals) - 10), min(105, max(acc_vals) + 10))
        ax.set_xlabel("Number of Neighbors (k)")
        ax.set_ylabel("KNN Test Accuracy (%)")
        ax.set_title(f"KNN Accuracy vs. Number of Neighbors ({season})")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)

    # Visualization 3: 4x4 Confusion Matrix Heatmap (Actual vs KNN-Predicted Position)
    def _plot_confusion_matrix(self, ax):
        if not self.last_eval_result or self.last_eval_result.get("error"):
            msg = self.last_eval_result["error"] if self.last_eval_result else "Not enough data."
            ax.text(0.5, 0.5, msg, ha="center", va="center", wrap=True)
            ax.axis("off")
            return

        matrix = self.last_eval_result["matrix"]
        acc = self.last_eval_result["accuracy"]
        k = self.k_var.get()
        season = self.season_var.get()

        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(np.arange(len(POSITIONS)))
        ax.set_yticks(np.arange(len(POSITIONS)))
        ax.set_xticklabels(POSITIONS)
        ax.set_yticklabels(POSITIONS)
        ax.set_xlabel("Predicted Position")
        ax.set_ylabel("Actual Position")
        ax.set_title(f"KNN Confusion Matrix Heatmap ({season} | k={k}, Accuracy={acc}%)")

        max_val = matrix.max() if matrix.size > 0 else 1
        for i in range(len(POSITIONS)):
            for j in range(len(POSITIONS)):
                val = matrix[i, j]
                color = "white" if val > max_val * 0.5 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=11, fontweight="bold")

        self.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
