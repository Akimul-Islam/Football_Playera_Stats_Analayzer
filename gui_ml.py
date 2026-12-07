import tkinter as tk
from tkinter import ttk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from models import POSITIONS, SEASONS
import ml_model

SELECTED_COLOR = "#dc2626"
NEIGHBOUR_COLORS = ("#2563eb", "#16a34a", "#d97706")

CHART_OPTIONS = (
    "KNN Player Similarity Radar Chart",
    "KNN Neighbour Distance Bar Chart",
    "KNN Statistical Feature Comparison",
)

CHART_CAPTIONS = {
    "KNN Player Similarity Radar Chart": (
        "Selected player's profile vs. the average profile of the three nearest neighbours. "
        "Scale 0.0 - 1.0 is the within-position percentile (0.5 = position median)."
    ),
    "KNN Neighbour Distance Bar Chart": (
        "Euclidean distance (in standardized feature space) from the selected player to each neighbour. "
        "A shorter bar means a more similar player."
    ),
    "KNN Statistical Feature Comparison": (
        "Each KNN feature (per appearance) for the selected player and each neighbour, normalized 0 - 1 "
        "against the same-position pool. Bars of similar height show where the players match."
    ),
}


class PlayerScoutingTab(ttk.Frame):

    def __init__(self, parent, manager, on_change):
        super().__init__(parent, padding=10)
        self.manager = manager
        self.on_change = on_change

        self.season_var = tk.StringVar(value="2024-25")
        self.pos_filter_var = tk.StringVar(value="All")
        self.player_var = tk.StringVar()
        self.chart_var = tk.StringVar(value=CHART_OPTIONS[0])
        self.header_var = tk.StringVar(value="Select a player to view their three nearest statistical neighbours.")
        self.caption_var = tk.StringVar(value=CHART_CAPTIONS[CHART_OPTIONS[0]])

        self.label_to_id = {}
        self.last_knn_result = None

        self.build_ui()

    def build_ui(self):
        top_bar = ttk.Frame(self)
        top_bar.pack(fill="x", pady=(0, 8))

        ttk.Label(top_bar, text="Season:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 4))
        season_cb = ttk.Combobox(
            top_bar, textvariable=self.season_var, values=SEASONS, state="readonly", width=10
        )
        season_cb.pack(side="left", padx=(0, 14))
        season_cb.bind("<<ComboboxSelected>>", lambda e: self.refresh())

        ttk.Label(top_bar, text="Filter Position:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 4))
        pos_cb = ttk.Combobox(
            top_bar, textvariable=self.pos_filter_var, values=("All",) + POSITIONS, state="readonly", width=8
        )
        pos_cb.pack(side="left", padx=(0, 14))
        pos_cb.bind("<<ComboboxSelected>>", lambda e: self._populate_player_dropdown())

        ttk.Label(top_bar, text="Select Player:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 4))
        self.player_cb = ttk.Combobox(top_bar, textvariable=self.player_var, state="readonly", width=40)
        self.player_cb.pack(side="left", padx=(0, 8))
        self.player_cb.bind("<<ComboboxSelected>>", lambda e: self.run_knn_analysis())

        banner_frame = ttk.LabelFrame(self, text="Selected Player", padding=(10, 6))
        banner_frame.pack(fill="x", pady=(0, 8))
        ttk.Label(
            banner_frame,
            textvariable=self.header_var,
            font=("Arial", 10, "bold"),
            justify="left",
            wraplength=1000,
        ).pack(anchor="w")

        nb_frame = ttk.LabelFrame(self, text="Three Nearest Statistical Neighbours (K = 3)", padding=6)
        nb_frame.pack(fill="x", pady=(0, 8))

        nb_cols = ("rank", "name", "team", "apps", "similarity", "distance")
        self.nb_tree = ttk.Treeview(nb_frame, columns=nb_cols, show="headings", height=3)
        nb_specs = (
            ("rank", "#", 40, "center"),
            ("name", "Player", 200, "w"),
            ("team", "Club", 190, "w"),
            ("apps", "Apps", 60, "center"),
            ("similarity", "Similarity", 100, "center"),
            ("distance", "Euclidean Distance", 130, "center"),
        )
        for col, title, width, anchor in nb_specs:
            self.nb_tree.heading(col, text=title)
            self.nb_tree.column(col, width=width, minwidth=40, anchor=anchor)
        self.nb_tree.pack(fill="x")

        chart_frame = ttk.LabelFrame(self, text="KNN Visualization", padding=8)
        chart_frame.pack(fill="both", expand=True)

        chart_bar = ttk.Frame(chart_frame)
        chart_bar.pack(fill="x", pady=(0, 4))

        ttk.Label(chart_bar, text="Select Graph:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 6))
        chart_cb = ttk.Combobox(
            chart_bar, textvariable=self.chart_var, values=CHART_OPTIONS, state="readonly", width=36
        )
        chart_cb.pack(side="left", padx=(0, 14))
        chart_cb.bind("<<ComboboxSelected>>", lambda e: self.draw_selected_chart())

        ttk.Label(
            chart_bar,
            textvariable=self.caption_var,
            font=("Arial", 9),
            justify="left",
            wraplength=680,
        ).pack(side="left", fill="x", expand=True)

        self.figure = Figure(figsize=(8.0, 4.8), dpi=100, facecolor="#ffffff")
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def refresh(self):
        self._populate_player_dropdown()

    def _populate_player_dropdown(self):
        season = self.season_var.get()
        pos_filter = self.pos_filter_var.get()
        players = self.manager.get_all_players(season)
        eligible = ml_model.get_eligible_players(
            players, min_appearances=ml_model.DEFAULT_MIN_APPEARANCES, position=pos_filter
        )
        eligible.sort(key=lambda p: (p.name.lower(), p.team.lower()))

        self.label_to_id = {}
        labels = []
        for p in eligible:
            label = f"{p.name} - {p.team} ({p.position})"
            if label in self.label_to_id:
                label = f"{p.name} - {p.team} ({p.position}, {p.player_id})"
            self.label_to_id[label] = p.player_id
            labels.append(label)

        self.player_cb["values"] = labels
        if labels:
            if self.player_var.get() not in self.label_to_id:
                self.player_var.set(labels[0])
        else:
            self.player_var.set("")

        self.run_knn_analysis()

    def run_knn_analysis(self):
        season = self.season_var.get()
        players = self.manager.get_all_players(season)
        selected_id = self.label_to_id.get(self.player_var.get())

        self.nb_tree.delete(*self.nb_tree.get_children())

        if not selected_id:
            msg = (
                f"No players with at least {ml_model.DEFAULT_MIN_APPEARANCES} appearances "
                f"found in {season} for the selected filter."
            )
            self._show_error(msg)
            return

        result = ml_model.find_similar_players_knn(
            players,
            selected_player_id=selected_id,
            k=ml_model.DEFAULT_K,
            min_appearances=ml_model.DEFAULT_MIN_APPEARANCES,
        )

        if result["error"]:
            self._show_error(result["error"])
            return

        self.last_knn_result = result
        t = result["target"]
        header = (
            f"{t['name']}   |   Position: {result['position_full']}   |   "
            f"Club: {t['team']}   |   Appearances: {t['appearances']}   |   "
            f"Compared against {result['pool_size'] - 1} other qualified {result['position']} player(s)"
        )
        if result["warning"]:
            header += f"\nNote: {result['warning']}"
        self.header_var.set(header)

        for nb in result["neighbors"]:
            self.nb_tree.insert(
                "",
                "end",
                values=(
                    f"#{nb['rank']}",
                    nb["name"],
                    nb["team"],
                    nb["appearances"],
                    f"{nb['similarity']:.1f}%",
                    f"{nb['distance']:.2f}",
                ),
            )

        self.draw_selected_chart()

    def _show_error(self, msg):
        self.last_knn_result = {"error": msg}
        self.header_var.set(msg)
        self.draw_selected_chart()

    def draw_selected_chart(self):
        selected = self.chart_var.get()
        self.caption_var.set(CHART_CAPTIONS.get(selected, ""))

        if not self._has_result():
            self._draw_placeholder()
            return

        if selected == CHART_OPTIONS[0]:
            self.draw_radar_chart()
        elif selected == CHART_OPTIONS[1]:
            self.draw_distance_chart()
        else:
            self.draw_feature_comparison_chart()

    def _draw_placeholder(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        msg = "Select a player to view this chart."
        if self.last_knn_result and self.last_knn_result.get("error"):
            msg = self.last_knn_result["error"]
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=10, color="#52606d", wrap=True)
        ax.axis("off")
        self.canvas.draw()

    def _has_result(self):
        return bool(self.last_knn_result) and not self.last_knn_result.get("error")

    def draw_radar_chart(self):
        fig = self.figure
        fig.clear()
        res = self.last_knn_result
        labels = res["feature_labels"]
        target_vals = res["radar_target"]
        avg_vals = res["radar_neighbors_avg"]
        n_vars = len(labels)

        ax = fig.add_subplot(111, projection="polar")
        ax.set_facecolor("#ffffff")
        ax.set_theta_offset(np.pi / 2.0)
        ax.set_theta_direction(-1)
        ax.grid(False)
        ax.spines["polar"].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

        angles = np.linspace(0.0, 2.0 * np.pi, n_vars, endpoint=False).tolist()
        angles_closed = angles + [angles[0]]
        target_closed = list(target_vals) + [target_vals[0]]
        avg_closed = list(avg_vals) + [avg_vals[0]]

        levels = (0.2, 0.4, 0.6, 0.8, 1.0)
        mid_angle = (angles[0] + angles[1]) / 2.0
        cos_half = float(np.cos(np.pi / n_vars))
        for level in levels:
            is_outer = level == 1.0
            ax.plot(
                angles_closed,
                [level] * len(angles_closed),
                color="#94a3b8" if is_outer else "#cbd5e1",
                linewidth=1.2 if is_outer else 0.8,
                linestyle="-" if is_outer else "--",
                zorder=1,
            )
            ax.text(
                mid_angle,
                level * cos_half + 0.025,
                f"{level:.1f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="#64748b",
                zorder=2,
            )

        for angle in angles:
            ax.plot([angle, angle], [0.0, 1.0], color="#cbd5e1", linewidth=0.9, zorder=1)

        k_count = len(res["neighbors"])
        ax.plot(
            angles_closed,
            avg_closed,
            color="#1d4ed8",
            linewidth=2.1,
            linestyle="--",
            marker="o",
            markersize=5,
            label=f"Average of {k_count} nearest {res['position']} neighbours",
            zorder=3,
        )
        ax.fill(angles_closed, avg_closed, color="#3b82f6", alpha=0.18, zorder=2)

        target_name = res["target"]["name"]
        ax.plot(
            angles_closed,
            target_closed,
            color=SELECTED_COLOR,
            linewidth=2.5,
            marker="o",
            markersize=6,
            label=f"{target_name} (selected)",
            zorder=4,
        )
        ax.fill(angles_closed, target_closed, color="#ef4444", alpha=0.24, zorder=3)

        for angle, label in zip(angles, labels):
            x_dir = float(np.sin(angle))
            y_dir = float(np.cos(angle))
            if abs(x_dir) < 0.15:
                ha = "center"
            elif x_dir > 0:
                ha = "left"
            else:
                ha = "right"
            if y_dir > 0.75:
                va = "bottom"
            elif y_dir < -0.75:
                va = "top"
            else:
                va = "center"
            ax.text(angle, 1.09, label, ha=ha, va=va, fontsize=9, fontweight="bold", color="#1e293b", zorder=5)

        ax.set_ylim(0.0, 1.22)
        ax.set_title(
            f"{target_name} vs. Average of Top-{k_count} Similar {res['position']}s ({self.season_var.get()})",
            fontsize=11,
            fontweight="bold",
            pad=22,
            color="#0f172a",
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8.5, frameon=True)
        fig.subplots_adjust(top=0.86, bottom=0.14, left=0.1, right=0.9)
        self.canvas.draw()

    def draw_distance_chart(self):
        fig = self.figure
        fig.clear()
        ax = fig.add_subplot(111)
        res = self.last_knn_result
        neighbors = sorted(res["neighbors"], key=lambda nb: nb["distance"])

        names = [f"#{nb['rank']}  {nb['name']} ({nb['team']})" for nb in neighbors]
        distances = [nb["distance"] for nb in neighbors]
        colors = [NEIGHBOUR_COLORS[(nb["rank"] - 1) % len(NEIGHBOUR_COLORS)] for nb in neighbors]

        y_pos = np.arange(len(neighbors))
        bars = ax.barh(y_pos, distances, color=colors, height=0.55, edgecolor="#1f2933", linewidth=0.4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=9)
        ax.invert_yaxis()

        max_d = max(distances) if distances else 1.0
        ax.set_xlim(0, max_d * 1.35 if max_d > 0 else 1.0)
        for bar, nb in zip(bars, neighbors):
            ax.text(
                bar.get_width() + max(max_d, 0.01) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"d = {nb['distance']:.2f}   ({nb['similarity']:.1f}% similar)",
                va="center",
                fontsize=8.5,
                color="#1f2933",
            )

        ax.set_xlabel("Euclidean distance (standardized per-appearance features)  -  shorter = more similar", fontsize=9)
        ax.set_title(
            f"Nearest Neighbours of {res['target']['name']} (sorted by distance)",
            fontsize=11,
            fontweight="bold",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        fig.tight_layout(pad=1.2)
        self.canvas.draw()

    def draw_feature_comparison_chart(self):
        fig = self.figure
        fig.clear()
        ax = fig.add_subplot(111)
        res = self.last_knn_result
        features = res["features"]
        labels = [lbl.replace(" / App", "\n/ App") for lbl in res["feature_labels"]]
        neighbors = res["neighbors"]

        series = [(
            f"{res['target']['name']} (selected)",
            res["radar_target"],
            SELECTED_COLOR,
        )]
        for nb in neighbors:
            series.append((
                f"#{nb['rank']} {nb['name']}",
                nb["normalized"],
                NEIGHBOUR_COLORS[(nb["rank"] - 1) % len(NEIGHBOUR_COLORS)],
            ))

        x = np.arange(len(features))
        n_series = len(series)
        width = 0.8 / n_series
        for i, (name, norm_vals, color) in enumerate(series):
            offsets = x - 0.4 + width * (i + 0.5)
            ax.bar(offsets, norm_vals, width=width * 0.92, color=color, alpha=0.85, label=name,
                   edgecolor="#ffffff", linewidth=0.4)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("Normalized value (0 - 1)", fontsize=9)
        ax.set_title(
            f"Per-Appearance Feature Comparison: {res['target']['name']} vs. 3 Nearest Neighbours",
            fontsize=11,
            fontweight="bold",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=min(n_series, 4), fontsize=8.5, frameon=True)
        fig.subplots_adjust(top=0.9, bottom=0.26, left=0.08, right=0.98)
        self.canvas.draw()


MLChartsTab = PlayerScoutingTab
