import tkinter as tk
from tkinter import ttk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from models import POSITIONS, SEASONS
import ml_model

SELECTED_COLOR = "#dc2626"
CLUSTER_COLORS = ("#2563eb", "#16a34a", "#d97706", "#7c3aed")

CHART_OPTIONS = (
    "K-Means Cluster Scatter Plot",
    "KNN Similarity Radar Chart",
    "KNN Position Confusion Matrix",
)


class PlayerScoutingTab(ttk.Frame):

    def __init__(self, parent, manager, on_change):
        super().__init__(parent, padding=10)
        self.manager = manager
        self.on_change = on_change

        self.season_var = tk.StringVar(value="2024-25")
        self.pos_filter_var = tk.StringVar(value="All")
        self.player_var = tk.StringVar()
        self.k_var = tk.StringVar(value=str(ml_model.DEFAULT_K))
        self.chart_var = tk.StringVar(value=CHART_OPTIONS[0])
        self.header_var = tk.StringVar(value="Select a player.")
        self.metric_badge_var = tk.StringVar()

        self.label_to_id = {}
        self.last_knn_result = None
        self.last_kmeans_result = None
        self.last_cm_result = None
        self._cm_cache = {}

        self.build_ui()

    def build_ui(self):
        top_bar = ttk.Frame(self)
        top_bar.pack(fill="x", pady=(0, 8))

        ttk.Label(top_bar, text="Season:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 4))
        season_cb = ttk.Combobox(
            top_bar, textvariable=self.season_var, values=SEASONS, state="readonly", width=10
        )
        season_cb.pack(side="left", padx=(0, 12))
        season_cb.bind("<<ComboboxSelected>>", lambda e: self.refresh())

        ttk.Label(top_bar, text="Position:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 4))
        pos_cb = ttk.Combobox(
            top_bar, textvariable=self.pos_filter_var, values=("All",) + POSITIONS, state="readonly", width=8
        )
        pos_cb.pack(side="left", padx=(0, 12))
        pos_cb.bind("<<ComboboxSelected>>", lambda e: self._populate_player_dropdown())

        ttk.Label(top_bar, text="Player:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 4))
        self.player_cb = ttk.Combobox(top_bar, textvariable=self.player_var, state="readonly", width=36)
        self.player_cb.pack(side="left", padx=(0, 12))
        self.player_cb.bind("<<ComboboxSelected>>", lambda e: self.run_analysis())

        ttk.Label(top_bar, text="K:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 4))
        k_cb = ttk.Combobox(
            top_bar,
            textvariable=self.k_var,
            values=tuple(str(v) for v in ml_model.K_OPTIONS),
            state="readonly",
            width=4,
        )
        k_cb.pack(side="left")
        k_cb.bind("<<ComboboxSelected>>", lambda e: self.run_analysis())

        banner_frame = ttk.LabelFrame(self, text="Selected Player", padding=(10, 6))
        banner_frame.pack(fill="x", pady=(0, 8))
        ttk.Label(
            banner_frame,
            textvariable=self.header_var,
            font=("Arial", 10, "bold"),
            justify="left",
            wraplength=1180,
        ).pack(anchor="w")

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True)

        left_pane = ttk.Frame(paned, padding=(0, 0, 6, 0))
        right_pane = ttk.LabelFrame(paned, text="Visualization", padding=8)
        paned.add(left_pane, weight=5)
        paned.add(right_pane, weight=6)

        self.nb_frame = ttk.LabelFrame(left_pane, text="Nearest Neighbours (K = 3)", padding=6)
        self.nb_frame.pack(fill="x", pady=(0, 8))

        nb_table_box = ttk.Frame(self.nb_frame)
        nb_table_box.pack(fill="x")

        nb_cols = ("rank", "name", "team", "apps", "similarity", "distance")
        self.nb_tree = ttk.Treeview(nb_table_box, columns=nb_cols, show="headings", height=5)
        nb_specs = (
            ("rank", "#", 34, "center"),
            ("name", "Player", 145, "w"),
            ("team", "Club", 130, "w"),
            ("apps", "Apps", 46, "center"),
            ("similarity", "Similarity", 78, "center"),
            ("distance", "Distance", 70, "center"),
        )
        for col, title, width, anchor in nb_specs:
            self.nb_tree.heading(col, text=title)
            self.nb_tree.column(col, width=width, minwidth=34, anchor=anchor)

        nb_y_scroll = ttk.Scrollbar(nb_table_box, orient="vertical", command=self.nb_tree.yview)
        self.nb_tree.configure(yscrollcommand=nb_y_scroll.set)
        nb_y_scroll.pack(side="right", fill="y")
        self.nb_tree.pack(side="left", fill="x", expand=True)

        self.tables_nb = ttk.Notebook(left_pane)
        self.tables_nb.pack(fill="both", expand=True)

        comp_tab = ttk.Frame(self.tables_nb, padding=6)
        cluster_tab = ttk.Frame(self.tables_nb, padding=6)
        cm_tab = ttk.Frame(self.tables_nb, padding=6)

        self.tables_nb.add(comp_tab, text="Feature Comparison")
        self.tables_nb.add(cluster_tab, text="K-Means Clusters")
        self.tables_nb.add(cm_tab, text="Classification Metrics")
        self.tables_nb.select(1)

        self.comp_tree = ttk.Treeview(comp_tab, show="headings", height=6)
        comp_x = ttk.Scrollbar(comp_tab, orient="horizontal", command=self.comp_tree.xview)
        self.comp_tree.configure(xscrollcommand=comp_x.set)
        comp_x.pack(side="bottom", fill="x")
        self.comp_tree.pack(fill="both", expand=True)

        self.cluster_tree = ttk.Treeview(cluster_tab, show="headings", height=5)
        cluster_x = ttk.Scrollbar(cluster_tab, orient="horizontal", command=self.cluster_tree.xview)
        self.cluster_tree.configure(xscrollcommand=cluster_x.set)
        cluster_x.pack(side="bottom", fill="x")
        self.cluster_tree.pack(fill="both", expand=True)

        cm_cols = ("position", "precision", "recall", "f1", "support")
        self.cm_tree = ttk.Treeview(cm_tab, columns=cm_cols, show="headings", height=5)
        cm_specs = (
            ("position", "Position", 80, "center"),
            ("precision", "Precision", 95, "center"),
            ("recall", "Recall", 95, "center"),
            ("f1", "F1-Score", 95, "center"),
            ("support", "Players", 80, "center"),
        )
        for col, title, width, anchor in cm_specs:
            self.cm_tree.heading(col, text=title)
            self.cm_tree.column(col, width=width, minwidth=60, anchor=anchor)
        self.cm_tree.pack(fill="both", expand=True)

        chart_bar = ttk.Frame(right_pane)
        chart_bar.pack(fill="x", pady=(0, 6))

        ttk.Label(chart_bar, text="Graph:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 6))
        chart_cb = ttk.Combobox(
            chart_bar, textvariable=self.chart_var, values=CHART_OPTIONS, state="readonly", width=30
        )
        chart_cb.pack(side="left", padx=(0, 10))
        chart_cb.bind("<<ComboboxSelected>>", self._on_chart_changed)

        ttk.Label(chart_bar, textvariable=self.metric_badge_var, font=("Arial", 9, "bold")).pack(side="right")

        self.figure = Figure(figsize=(6.2, 5.2), dpi=100, facecolor="#ffffff")
        self.canvas = FigureCanvasTkAgg(self.figure, master=right_pane)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _get_k(self):
        try:
            k_val = int(self.k_var.get())
            return k_val if k_val in ml_model.K_OPTIONS else ml_model.DEFAULT_K
        except ValueError:
            return ml_model.DEFAULT_K

    @staticmethod
    def _short_name(full_name, limit=12):
        if len(full_name) <= limit:
            return full_name
        parts = full_name.strip().split()
        if len(parts) >= 2 and len(parts[-1]) <= limit:
            return parts[-1]
        return full_name[: limit - 1] + "."

    def refresh(self):
        self._cm_cache.clear()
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

        self.run_analysis()

    def _get_confusion_matrix_result(self, players, season, k_val):
        cache_key = (season, k_val, len(players))
        if cache_key not in self._cm_cache:
            self._cm_cache[cache_key] = ml_model.compute_position_confusion_matrix(
                players, k=k_val, min_appearances=ml_model.DEFAULT_MIN_APPEARANCES
            )
        return self._cm_cache[cache_key]

    def run_analysis(self):
        season = self.season_var.get()
        k_val = self._get_k()
        players = self.manager.get_all_players(season)
        selected_id = self.label_to_id.get(self.player_var.get())

        self.nb_frame.configure(text=f"Nearest Neighbours (K = {k_val})")
        self.nb_tree.delete(*self.nb_tree.get_children())
        self.comp_tree.delete(*self.comp_tree.get_children())
        self.cluster_tree.delete(*self.cluster_tree.get_children())
        self.cm_tree.delete(*self.cm_tree.get_children())

        cm_res = self._get_confusion_matrix_result(players, season, k_val)
        self.last_cm_result = cm_res
        self._fill_cm_table(cm_res)

        if not selected_id:
            msg = f"No eligible players in {season} for the selected filter."
            self.last_knn_result = {"error": msg}
            self.last_kmeans_result = {"error": msg}
            self.header_var.set(msg)
            self.draw_selected_chart()
            return

        knn_res = ml_model.find_similar_players_knn(
            players,
            selected_player_id=selected_id,
            k=k_val,
            min_appearances=ml_model.DEFAULT_MIN_APPEARANCES,
        )
        km_res = ml_model.compute_kmeans_clusters(
            players,
            selected_player_id=selected_id,
            n_clusters=ml_model.DEFAULT_CLUSTERS,
            min_appearances=ml_model.DEFAULT_MIN_APPEARANCES,
        )

        self.last_knn_result = knn_res
        self.last_kmeans_result = km_res

        if knn_res["error"]:
            self.header_var.set(knn_res["error"])
            self.draw_selected_chart()
            return

        t = knn_res["target"]
        parts = [
            t["name"],
            t["team"],
            knn_res["position_full"],
            f"Apps: {t['appearances']}",
        ]
        if not km_res["error"]:
            parts.append(f"K-Means: {km_res['selected_cluster_label']}")
        if not cm_res["error"] and t["player_id"] in cm_res["predictions_by_id"]:
            parts.append(f"KNN Predicted: {cm_res['predictions_by_id'][t['player_id']]}")

        header = "   |   ".join(parts)
        if knn_res["warning"]:
            header += f"\n{knn_res['warning']}"
        self.header_var.set(header)

        for nb in knn_res["neighbors"]:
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

        self._fill_comparison_table(knn_res)
        self._fill_cluster_table(km_res)
        self.draw_selected_chart()

    def _fill_comparison_table(self, knn_res):
        neighbors = knn_res["neighbors"]
        t = knn_res["target"]
        k_used = knn_res["k_used"]
        shown_nbs = neighbors[:3]

        col_specs = [
            ("stat", "Metric", 118, "w"),
            ("selected", self._short_name(t["name"]), 78, "center"),
        ]
        for idx, nb in enumerate(shown_nbs, start=1):
            col_specs.append((f"n{idx}", f"#{idx} {self._short_name(nb['name'], 9)}", 84, "center"))
        if k_used > 1:
            col_specs.append(("avg", f"Top-{k_used} Avg", 76, "center"))

        self.comp_tree["columns"] = [c[0] for c in col_specs]
        for col, title, width, anchor in col_specs:
            self.comp_tree.heading(col, text=title)
            self.comp_tree.column(col, width=width, minwidth=55, anchor=anchor)

        for feat, label in zip(knn_res["features"], knn_res["feature_labels"]):
            vals = [label, f"{t['per_app'][feat]:.2f}"]
            for nb in shown_nbs:
                vals.append(f"{nb['per_app'][feat]:.2f}")
            if k_used > 1:
                vals.append(f"{knn_res['neighbor_avg_per_app'][feat]:.2f}")
            self.comp_tree.insert("", "end", values=tuple(vals))

    def _fill_cluster_table(self, km_res):
        if km_res["error"]:
            return

        col_specs = [
            ("cluster", "Cluster", 76, "center"),
            ("count", "Players", 56, "center"),
        ]
        for feat, short_lbl in zip(km_res["features"], km_res["short_labels"]):
            col_specs.append((feat, short_lbl, 66, "center"))

        self.cluster_tree["columns"] = [c[0] for c in col_specs]
        for col, title, width, anchor in col_specs:
            self.cluster_tree.heading(col, text=title)
            self.cluster_tree.column(col, width=width, minwidth=50, anchor=anchor)

        for summary in km_res["cluster_summaries"]:
            label = summary["label"]
            if summary["cluster_id"] == km_res["selected_cluster"]:
                label = f"* {label}"
            vals = [label, summary["count"]]
            for feat in km_res["features"]:
                vals.append(f"{summary['means'][feat]:.2f}")
            self.cluster_tree.insert("", "end", values=tuple(vals))

    def _fill_cm_table(self, cm_res):
        if cm_res["error"]:
            return
        for row in cm_res["per_class"]:
            self.cm_tree.insert(
                "",
                "end",
                values=(
                    row["position"],
                    f"{row['precision']:.1f}%",
                    f"{row['recall']:.1f}%",
                    f"{row['f1']:.1f}%",
                    row["support"],
                ),
            )

    def _on_chart_changed(self, event=None):
        selected = self.chart_var.get()
        if selected == "KNN Similarity Radar Chart":
            self.tables_nb.select(0)
        elif selected == "K-Means Cluster Scatter Plot":
            self.tables_nb.select(1)
        else:
            self.tables_nb.select(2)
        self.draw_selected_chart()

    def _draw_placeholder(self, msg):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=10, color="#52606d", wrap=True)
        ax.axis("off")
        self.canvas.draw()

    def draw_selected_chart(self):
        selected = self.chart_var.get()
        if selected == "KNN Similarity Radar Chart":
            self.draw_radar_chart()
        elif selected == "K-Means Cluster Scatter Plot":
            self.draw_kmeans_scatter()
        else:
            self.draw_confusion_matrix()

    def draw_radar_chart(self):
        if not self.last_knn_result or self.last_knn_result.get("error"):
            self.metric_badge_var.set("")
            msg = self.last_knn_result["error"] if self.last_knn_result else "Select a player."
            self._draw_placeholder(msg)
            return

        res = self.last_knn_result
        self.metric_badge_var.set(f"K = {res['k_used']}   |   Pool: {res['pool_size']} {res['position']}")

        fig = self.figure
        fig.clear()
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

        k_count = res["k_used"]
        ax.plot(
            angles_closed,
            avg_closed,
            color="#1d4ed8",
            linewidth=2.1,
            linestyle="--",
            marker="o",
            markersize=5,
            label=f"Top-{k_count} {res['position']} Avg",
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
            label=f"{target_name} ({res['target']['team']})",
            zorder=4,
        )
        ax.fill(angles_closed, target_closed, color="#ef4444", alpha=0.24, zorder=3)

        for angle, label in zip(angles, labels):
            display_label = (
                label.replace(" / ", "\n/ ") if len(label) > 13 and " / " in label else label
            )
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
            ax.text(
                angle,
                1.09,
                display_label,
                ha=ha,
                va=va,
                fontsize=8.8,
                fontweight="bold",
                color="#1e293b",
                zorder=5,
            )

        ax.set_ylim(0.0, 1.22)
        ax.set_title(
            f"{target_name} vs. Top-{k_count} {res['position']} Average ({self.season_var.get()})",
            fontsize=11,
            fontweight="bold",
            pad=18,
            color="#0f172a",
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2, fontsize=8.5, frameon=True)
        fig.subplots_adjust(top=0.86, bottom=0.14, left=0.14, right=0.86)
        self.canvas.draw()

    def draw_kmeans_scatter(self):
        if not self.last_kmeans_result or self.last_kmeans_result.get("error"):
            self.metric_badge_var.set("")
            msg = self.last_kmeans_result["error"] if self.last_kmeans_result else "Select a player."
            self._draw_placeholder(msg)
            return

        km = self.last_kmeans_result
        knn = self.last_knn_result if self.last_knn_result and not self.last_knn_result.get("error") else None
        ev = km["explained_variance"]
        self.metric_badge_var.set(
            f"{km['n_clusters']} Clusters   |   PCA: {ev[0] + ev[1]:.1f}% var"
        )

        fig = self.figure
        fig.clear()
        ax = fig.add_subplot(111)

        selected_id = knn["target"]["player_id"] if knn else None
        nb_ranks = {nb["player_id"]: nb["rank"] for nb in knn["neighbors"]} if knn else {}

        for c_id in range(km["n_clusters"]):
            subset = [pt for pt in km["points"] if pt["cluster"] == c_id]
            if not subset:
                continue
            color = CLUSTER_COLORS[c_id % len(CLUSTER_COLORS)]
            ax.scatter(
                [pt["pc1"] for pt in subset],
                [pt["pc2"] for pt in subset],
                color=color,
                alpha=0.72,
                s=48,
                edgecolors="#ffffff",
                linewidths=0.5,
                label=f"Cluster {c_id + 1}",
                zorder=2,
            )

        ax.scatter(
            [c["pc1"] for c in km["centroids"]],
            [c["pc2"] for c in km["centroids"]],
            color="#0f172a",
            marker="X",
            s=130,
            edgecolors="#ffffff",
            linewidths=0.8,
            label="Centroid",
            zorder=4,
        )

        nb_points = [pt for pt in km["points"] if pt["player_id"] in nb_ranks]
        if nb_points:
            ax.scatter(
                [pt["pc1"] for pt in nb_points],
                [pt["pc2"] for pt in nb_points],
                facecolors="none",
                edgecolors="#0f172a",
                linewidths=1.8,
                s=115,
                label=f"Top-{len(nb_points)} KNN",
                zorder=5,
            )
            for pt in nb_points:
                rank = nb_ranks[pt["player_id"]]
                if rank <= 3:
                    ax.annotate(
                        f"#{rank} {self._short_name(pt['name'], 14)}",
                        (pt["pc1"], pt["pc2"]),
                        textcoords="offset points",
                        xytext=(6, 4),
                        fontsize=8,
                        color="#1f2933",
                        zorder=6,
                    )

        sel_pt = next((pt for pt in km["points"] if pt["player_id"] == selected_id), None)
        if sel_pt is not None:
            ax.scatter(
                [sel_pt["pc1"]],
                [sel_pt["pc2"]],
                color=SELECTED_COLOR,
                marker="*",
                s=240,
                edgecolors="#ffffff",
                linewidths=0.6,
                label=self._short_name(sel_pt["name"], 16),
                zorder=7,
            )
            ax.annotate(
                sel_pt["name"],
                (sel_pt["pc1"], sel_pt["pc2"]),
                textcoords="offset points",
                xytext=(7, 6),
                fontsize=8.5,
                fontweight="bold",
                color="#991b1b",
                zorder=8,
            )

        ax.set_xlabel(f"PC1 ({ev[0]:.1f}%)", fontsize=9.5)
        ax.set_ylabel(f"PC2 ({ev[1]:.1f}%)", fontsize=9.5)
        ax.set_title(
            f"K-Means Clusters — {km['position']} ({self.season_var.get()})",
            fontsize=11,
            fontweight="bold",
            pad=10,
            color="#0f172a",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8, frameon=True)
        fig.subplots_adjust(top=0.90, bottom=0.22, left=0.11, right=0.96)
        self.canvas.draw()

    def draw_confusion_matrix(self):
        if not self.last_cm_result or self.last_cm_result.get("error"):
            self.metric_badge_var.set("")
            msg = self.last_cm_result["error"] if self.last_cm_result else "Insufficient data."
            self._draw_placeholder(msg)
            return

        cm_res = self.last_cm_result
        self.metric_badge_var.set(
            f"Accuracy: {cm_res['accuracy']:.1f}%   |   {cm_res['cv_label']} (K = {cm_res['k_used']})"
        )

        fig = self.figure
        fig.clear()
        ax = fig.add_subplot(111)

        cm = cm_res["matrix"]
        labels = cm_res["labels"]
        row_sums = cm.sum(axis=1, keepdims=True)
        row_pct = np.divide(
            cm.astype(float),
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums > 0,
        ) * 100.0

        im = ax.imshow(row_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Row Recall (%)", fontsize=8.5)
        cbar.ax.tick_params(labelsize=8)

        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
        ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Predicted Position", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Actual Position", fontsize=9.5, fontweight="bold")
        ax.set_title(
            f"KNN Position Confusion Matrix (K = {cm_res['k_used']}, {self.season_var.get()})",
            fontsize=11,
            fontweight="bold",
            pad=12,
            color="#0f172a",
        )

        for i in range(len(labels)):
            for j in range(len(labels)):
                count = int(cm[i, j])
                pct = float(row_pct[i, j])
                text_color = "#ffffff" if pct >= 55.0 else "#0f172a"
                ax.text(
                    j,
                    i,
                    f"{count}\n({pct:.0f}%)",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold" if i == j else "normal",
                    color=text_color,
                )

        fig.tight_layout(pad=1.4)
        self.canvas.draw()


MLChartsTab = PlayerScoutingTab
