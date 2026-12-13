import tkinter as tk
from tkinter import ttk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from models import DEFAULT_PROJECTION_MODE, PROJECTION_MODES
import ml_engine

SCOPE_OPTIONS = ("FWD", "MID", "DEF", "GKP", "All Players")

CHART_OPTIONS = (
    "K-Means Cluster & Centroid Scatter Plot",
    "Regular 80/20 vs. 10-Fold CV Confusion Matrices",
    "Regular 80/20 vs. 10-Fold CV Metric Comparison",
)

TIER_COLORS = {
    0: "#d97706",
    1: "#2563eb",
    2: "#16a34a",
}

POS_COLORS = {
    "GKP": "#7c3aed",
    "DEF": "#2563eb",
    "MID": "#16a34a",
    "FWD": "#dc2626",
}


class MLEvaluationTab(ttk.Frame):
    def __init__(self, parent, manager, on_change):
        super().__init__(parent, padding=10)
        self.manager = manager
        self.on_change = on_change

        self.scope_var = tk.StringVar(value=SCOPE_OPTIONS[0])
        self.mode_var = tk.StringVar(value=DEFAULT_PROJECTION_MODE)
        self.k_var = tk.StringVar(value=str(ml_engine.DEFAULT_KNN_K))
        self.chart_var = tk.StringVar(value=CHART_OPTIONS[0])
        self.badge_var = tk.StringVar()

        self.last_eval = None
        self._eval_cache = {}

        self.build_ui()

    def build_ui(self):
        ctrl_bar = ttk.Frame(self)
        ctrl_bar.pack(fill="x", pady=(0, 8))

        ttk.Label(ctrl_bar, text="Scope:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 4))
        scope_cb = ttk.Combobox(
            ctrl_bar, textvariable=self.scope_var, values=SCOPE_OPTIONS, state="readonly", width=12
        )
        scope_cb.pack(side="left", padx=(0, 12))
        scope_cb.bind("<<ComboboxSelected>>", lambda e: self.run_evaluation())

        ttk.Label(ctrl_bar, text="Mode:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 4))
        mode_cb = ttk.Combobox(
            ctrl_bar, textvariable=self.mode_var, values=PROJECTION_MODES, state="readonly", width=21
        )
        mode_cb.pack(side="left", padx=(0, 12))
        mode_cb.bind("<<ComboboxSelected>>", self._on_mode_changed)

        ttk.Label(ctrl_bar, text="KNN k:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 4))
        k_cb = ttk.Combobox(
            ctrl_bar,
            textvariable=self.k_var,
            values=tuple(str(v) for v in ml_engine.K_EVAL_OPTIONS),
            state="readonly",
            width=4,
        )
        k_cb.pack(side="left", padx=(0, 12))
        k_cb.bind("<<ComboboxSelected>>", lambda e: self.run_evaluation())

        ttk.Label(ctrl_bar, text="Chart:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 4))
        chart_cb = ttk.Combobox(
            ctrl_bar, textvariable=self.chart_var, values=CHART_OPTIONS, state="readonly", width=38
        )
        chart_cb.pack(side="left", padx=(0, 10))
        chart_cb.bind("<<ComboboxSelected>>", lambda e: self.draw_chart())

        ttk.Label(ctrl_bar, textvariable=self.badge_var, font=("Arial", 9, "bold")).pack(side="right")

        tables_row = ttk.Frame(self)
        tables_row.pack(fill="x", pady=(0, 8))
        tables_row.columnconfigure(0, weight=5)
        tables_row.columnconfigure(1, weight=6)

        summary_frame = ttk.LabelFrame(
            tables_row,
            text="Validation Comparison Summary (Regular 80/20 vs. 10-Fold CV)",
            padding=6,
        )
        summary_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))

        sum_cols = ("protocol", "n_eval", "accuracy", "macro_p", "macro_r", "macro_f1", "weighted_f1")
        self.summary_tree = ttk.Treeview(summary_frame, columns=sum_cols, show="headings", height=4)
        sum_specs = (
            ("protocol", "Protocol", 155, "w"),
            ("n_eval", "n_eval", 52, "center"),
            ("accuracy", "Acc", 68, "center"),
            ("macro_p", "Macro P", 72, "center"),
            ("macro_r", "Macro R", 72, "center"),
            ("macro_f1", "Macro F1", 72, "center"),
            ("weighted_f1", "Wt. F1", 68, "center"),
        )
        for col, title, width, anchor in sum_specs:
            self.summary_tree.heading(col, text=title)
            self.summary_tree.column(col, width=width, minwidth=48, anchor=anchor)
        self.summary_tree.pack(fill="both", expand=True)

        per_class_frame = ttk.LabelFrame(
            tables_row,
            text="Per-Class Metrics Breakdown (Regular 80/20 vs. 10-Fold CV)",
            padding=6,
        )
        per_class_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        pc_cols = ("cls", "reg_p", "reg_r", "reg_f1", "cv_p", "cv_r", "cv_f1", "support")
        self.per_class_tree = ttk.Treeview(per_class_frame, columns=pc_cols, show="headings", height=4)
        pc_specs = (
            ("cls", "Class", 90, "center"),
            ("reg_p", "Reg Prec", 74, "center"),
            ("reg_r", "Reg Rec", 72, "center"),
            ("reg_f1", "Reg F1", 70, "center"),
            ("cv_p", "10-Fold Prec", 88, "center"),
            ("cv_r", "10-Fold Rec", 84, "center"),
            ("cv_f1", "10-Fold F1", 80, "center"),
            ("support", "Support", 62, "center"),
        )
        for col, title, width, anchor in pc_specs:
            self.per_class_tree.heading(col, text=title)
            self.per_class_tree.column(col, width=width, minwidth=50, anchor=anchor)
        self.per_class_tree.pack(fill="both", expand=True)

        chart_frame = ttk.LabelFrame(self, text="ML Evaluation Visualization", padding=8)
        chart_frame.pack(fill="both", expand=True)

        self.figure = Figure(figsize=(9.2, 4.9), dpi=100, facecolor="#ffffff")
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _on_mode_changed(self, event=None):
        chosen_mode = self.mode_var.get()
        if chosen_mode != self.manager.get_projection_mode():
            self.manager.set_projection_mode(chosen_mode)
            self.on_change()
        else:
            self.run_evaluation()

    def refresh(self):
        mode = self.manager.get_projection_mode()
        if self.mode_var.get() != mode:
            self.mode_var.set(mode)
        self._eval_cache.clear()
        self.run_evaluation()

    def _get_k(self):
        try:
            val = int(self.k_var.get())
            return val if val in ml_engine.K_EVAL_OPTIONS else ml_engine.DEFAULT_KNN_K
        except ValueError:
            return ml_engine.DEFAULT_KNN_K

    def run_evaluation(self):
        scope = self.scope_var.get()
        k_val = self._get_k()
        mode = self.manager.get_projection_mode()
        corpus_count = len(self.manager.ml_engine.training_df)
        cache_key = (mode, scope, k_val, corpus_count)

        if cache_key not in self._eval_cache:
            self._eval_cache[cache_key] = self.manager.ml_engine.evaluate_scope(scope=scope, k=k_val)
        res = self._eval_cache[cache_key]
        self.last_eval = res

        self.summary_tree.delete(*self.summary_tree.get_children())
        self.per_class_tree.delete(*self.per_class_tree.get_children())

        if res.get("error"):
            self.badge_var.set(res["error"])
            self.draw_chart()
            return

        completed = ", ".join(self.manager.season_manager.get_completed_seasons()) or "None"
        self.badge_var.set(f"Corpus: {completed} (n={res['n_total']})  |  {res['cv_method']}")

        reg = res["regular"]
        cv10 = res["cv10"]
        dlt = res["deltas"]

        self.summary_tree.insert(
            "",
            "end",
            values=(
                "Regular 80/20 Split",
                reg["n_eval"],
                f"{reg['accuracy']:.2f}%",
                f"{reg['macro_precision']:.2f}%",
                f"{reg['macro_recall']:.2f}%",
                f"{reg['macro_f1']:.2f}%",
                f"{reg['weighted_f1']:.2f}%",
            ),
        )
        self.summary_tree.insert(
            "",
            "end",
            values=(
                res["cv_method"],
                cv10["n_eval"],
                f"{cv10['accuracy']:.2f}%",
                f"{cv10['macro_precision']:.2f}%",
                f"{cv10['macro_recall']:.2f}%",
                f"{cv10['macro_f1']:.2f}%",
                f"{cv10['weighted_f1']:.2f}%",
            ),
        )
        self.summary_tree.insert(
            "",
            "end",
            values=(
                "Delta (10-Fold - Reg)",
                "-",
                f"{dlt['accuracy']:+.2f}%",
                f"{dlt['macro_precision']:+.2f}%",
                f"{dlt['macro_recall']:+.2f}%",
                f"{dlt['macro_f1']:+.2f}%",
                f"{dlt['weighted_f1']:+.2f}%",
            ),
        )

        for pc_reg, pc_cv in zip(reg["per_class"], cv10["per_class"]):
            self.per_class_tree.insert(
                "",
                "end",
                values=(
                    pc_cv["class_name"],
                    f"{pc_reg['precision']:.2f}%",
                    f"{pc_reg['recall']:.2f}%",
                    f"{pc_reg['f1']:.2f}%",
                    f"{pc_cv['precision']:.2f}%",
                    f"{pc_cv['recall']:.2f}%",
                    f"{pc_cv['f1']:.2f}%",
                    pc_cv["support"],
                ),
            )

        self.draw_chart()

    def draw_chart(self):
        self.figure.clear()
        if not self.last_eval or self.last_eval.get("error"):
            ax = self.figure.add_subplot(111)
            msg = self.last_eval["error"] if self.last_eval else "No evaluation data."
            ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=10, color="#52606d")
            ax.axis("off")
            self.canvas.draw()
            return

        chosen = self.chart_var.get()
        if chosen == CHART_OPTIONS[0]:
            self._draw_cluster_scatter()
        elif chosen == CHART_OPTIONS[1]:
            self._draw_dual_confusion_matrices()
        else:
            self._draw_metric_comparison_bars()
        self.canvas.draw()

    def _draw_cluster_scatter(self):
        sc = self.last_eval.get("scatter")
        ax = self.figure.add_subplot(111)
        if not sc:
            ax.text(0.5, 0.5, "Scatter data unavailable.", ha="center", va="center")
            ax.axis("off")
            return

        ev = sc["explained_variance"]
        if sc["mode"] == "POSITION":
            for grp in sc["groups"]:
                c_hex = TIER_COLORS.get(grp["tier_id"], "#2563eb")
                ax.scatter(
                    grp["pc1"],
                    grp["pc2"],
                    color=c_hex,
                    alpha=0.75,
                    s=56,
                    edgecolors="#ffffff",
                    linewidths=0.5,
                    label=grp["label"],
                    zorder=2,
                )
            for cent in sc["centroids"]:
                c_hex = TIER_COLORS.get(cent["tier_id"], "#0f172a")
                ax.scatter(
                    [cent["pc1"]],
                    [cent["pc2"]],
                    color=c_hex,
                    marker="X",
                    s=190,
                    edgecolors="#0f172a",
                    linewidths=1.2,
                    label=cent["label"],
                    zorder=5,
                )
            arrow = sc.get("axis_arrow")
            if arrow:
                ax.annotate(
                    "",
                    xy=(arrow["x_end"], arrow["y_end"]),
                    xytext=(arrow["x_start"], arrow["y_start"]),
                    arrowprops=dict(arrowstyle="->", color="#0f172a", lw=2.2, ls="--"),
                    zorder=4,
                )
                mid_x = (arrow["x_start"] + arrow["x_end"]) / 2.0
                mid_y = (arrow["y_start"] + arrow["y_end"]) / 2.0
                ax.annotate(
                    "Learned Axis u",
                    xy=(mid_x, mid_y),
                    xytext=(0, 12),
                    textcoords="offset points",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#0f172a",
                    ha="center",
                    va="bottom",
                    bbox=dict(
                        boxstyle="round,pad=0.25",
                        facecolor="#ffffff",
                        edgecolor="#cbd5e1",
                        alpha=0.94,
                    ),
                    zorder=6,
                )
        else:
            for grp in sc["groups"]:
                c_hex = POS_COLORS.get(grp["label"], "#2563eb")
                ax.scatter(
                    grp["pc1"],
                    grp["pc2"],
                    color=c_hex,
                    alpha=0.70,
                    s=46,
                    edgecolors="#ffffff",
                    linewidths=0.4,
                    label=f"{grp['label']} (n={len(grp['pc1'])})",
                    zorder=2,
                )
            ax.scatter(
                [c["pc1"] for c in sc["centroids"]],
                [c["pc2"] for c in sc["centroids"]],
                color="#0f172a",
                marker="X",
                s=160,
                edgecolors="#ffffff",
                linewidths=0.9,
                label="Position Mean",
                zorder=5,
            )

        ax.set_xlabel(f"Principal Component 1 ({ev[0]:.2f}% variance)", fontsize=9.5)
        ax.set_ylabel(f"Principal Component 2 ({ev[1]:.2f}% variance)", fontsize=9.5)
        ax.set_title(sc["title"], fontsize=11, fontweight="bold", pad=10, color="#0f172a")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.2, frameon=True)
        self.figure.subplots_adjust(top=0.90, bottom=0.23, left=0.09, right=0.96)

    def _draw_dual_confusion_matrices(self):
        res = self.last_eval
        labels = res["label_names"]
        reg_cm = res["regular"]["confusion_matrix"]
        cv_cm = res["cv10"]["confusion_matrix"]

        axes = self.figure.subplots(1, 2)
        configs = (
            (
                axes[0],
                reg_cm,
                f"Regular 80/20 Split (k={res['k']}, n={res['regular']['n_eval']})\n"
                f"Acc: {res['regular']['accuracy']:.2f}%  |  Macro-F1: {res['regular']['macro_f1']:.2f}%",
            ),
            (
                axes[1],
                cv_cm,
                f"{res['cv_method']} (k={res['k']}, n={res['cv10']['n_eval']})\n"
                f"Acc: {res['cv10']['accuracy']:.2f}%  |  Macro-F1: {res['cv10']['macro_f1']:.2f}%",
            ),
        )

        im_last = None
        for ax, cm, subtitle in configs:
            row_sums = cm.sum(axis=1, keepdims=True)
            row_pct = np.divide(
                cm.astype(float),
                row_sums,
                out=np.zeros_like(cm, dtype=float),
                where=row_sums > 0,
            ) * 100.0

            im_last = ax.imshow(row_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
            ax.set_xticks(np.arange(len(labels)))
            ax.set_yticks(np.arange(len(labels)))
            ax.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
            ax.set_yticklabels(labels, fontsize=8.5, fontweight="bold")
            ax.set_xlabel("Predicted Class", fontsize=9, fontweight="bold")
            ax.set_ylabel("True Class", fontsize=9, fontweight="bold")
            ax.set_title(subtitle, fontsize=9.5, fontweight="bold", pad=8, color="#0f172a")

            for i in range(len(labels)):
                for j in range(len(labels)):
                    cnt = int(cm[i, j])
                    pct = float(row_pct[i, j])
                    txt_color = "#ffffff" if pct >= 55.0 else "#0f172a"
                    ax.text(
                        j,
                        i,
                        f"{cnt}\n({pct:.0f}%)",
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        fontweight="bold" if i == j else "normal",
                        color=txt_color,
                    )

        self.figure.subplots_adjust(top=0.83, bottom=0.14, left=0.08, right=0.90, wspace=0.30)
        if im_last is not None:
            cbar_ax = self.figure.add_axes([0.92, 0.18, 0.018, 0.63])
            cbar = self.figure.colorbar(im_last, cax=cbar_ax)
            cbar.set_label("Row Recall (%)", fontsize=8.5)
            cbar.ax.tick_params(labelsize=8)

    def _draw_metric_comparison_bars(self):
        res = self.last_eval
        ax = self.figure.add_subplot(111)

        metric_keys = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")
        metric_labels = ("Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1")

        reg_vals = [res["regular"][k] for k in metric_keys]
        cv_vals = [res["cv10"][k] for k in metric_keys]

        x = np.arange(len(metric_labels))
        width = 0.34

        bars_reg = ax.bar(
            x - width / 2,
            reg_vals,
            width=width,
            color="#3b82f6",
            edgecolor="#1d4ed8",
            linewidth=0.6,
            label=f"Regular 80/20 Split (n={res['regular']['n_eval']})",
        )
        bars_cv = ax.bar(
            x + width / 2,
            cv_vals,
            width=width,
            color="#16a34a",
            edgecolor="#15803d",
            linewidth=0.6,
            label=f"{res['cv_method']} (n={res['cv10']['n_eval']})",
        )

        for bars in (bars_reg, bars_cv):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 1.2,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold",
                    color="#0f172a",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 112)
        ax.set_ylabel("Score (%)", fontsize=9.5)
        ax.set_title(
            f"{res['task_title']} — Protocol Metric Comparison (k = {res['k']})",
            fontsize=11,
            fontweight="bold",
            pad=10,
            color="#0f172a",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.8, frameon=True)
        self.figure.subplots_adjust(top=0.90, bottom=0.21, left=0.08, right=0.97)
