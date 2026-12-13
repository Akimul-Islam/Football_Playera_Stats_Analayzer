import os
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

from manager import PlayerManager
from gui_players import PlayersTab
from gui_matchday import MatchDayTab
from gui_leaderboard import LeaderboardTab
from gui_ml_eval import MLEvaluationTab

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    data_dir = os.path.join(BASE_DIR, "data")
    pl_dataset_csv = os.path.join(data_dir, "pl_dataset.csv")

    manager = PlayerManager(data_dir, pl_dataset_csv)
    manager.load_all()

    root = tk.Tk()
    root.title("Premier League Player Performance Analyzer")
    root.geometry("1320x800")
    root.minsize(1080, 680)

    season_var = tk.StringVar(value=manager.get_current_season())
    status_var = tk.StringVar()

    season_bar = ttk.Frame(root, padding=(12, 8, 12, 4))
    season_bar.pack(fill="x")

    ttk.Label(season_bar, text="Active Season View:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 6))
    season_combo = ttk.Combobox(
        season_bar,
        textvariable=season_var,
        values=manager.get_seasons(),
        state="readonly",
        width=11,
    )
    season_combo.pack(side="left", padx=(0, 10))

    status_label = ttk.Label(season_bar, textvariable=status_var, font=("Arial", 10, "bold"))
    status_label.pack(side="left", padx=(0, 16))

    tabs = []

    def update_season_header():
        seasons = manager.get_seasons()
        cur = manager.get_current_season()
        season_combo["values"] = seasons
        season_var.set(cur)
        if manager.is_season_locked(cur):
            status_var.set(f"[{cur}: Completed — Locked]")
            complete_btn.state(["disabled"])
        else:
            status_var.set(f"[{cur}: Active — Editable]")
            complete_btn.state(["!disabled"])

    def refresh_all():
        update_season_header()
        for tab in tabs:
            tab.refresh()

    def on_season_selected(event=None):
        chosen = season_var.get()
        if chosen and chosen != manager.get_current_season():
            manager.set_current_season(chosen)
            refresh_all()

    def on_new_season():
        suggested = manager.season_manager.suggest_next_season()
        entered = simpledialog.askstring(
            "New Season",
            "Enter new season label (YYYY-YY):",
            initialvalue=suggested,
            parent=root,
        )
        if entered is None:
            return
        try:
            created = manager.create_new_season(entered)
            refresh_all()
            messagebox.showinfo("Season Created", f"Created active season {created} with zeroed squad roster.")
        except ValueError as err:
            messagebox.showerror("Invalid Season", str(err))

    def on_mark_complete():
        cur = manager.get_current_season()
        if manager.is_season_locked(cur):
            return
        confirm = messagebox.askyesno(
            "Mark Season Complete",
            f"Mark season {cur} as Completed?\n\n"
            "Completed seasons are locked against stat edits and added to the ML training corpus.",
            parent=root,
        )
        if not confirm:
            return
        try:
            manager.mark_season_complete(cur)
            refresh_all()
            messagebox.showinfo(
                "Season Completed",
                f"Season {cur} is now Completed and included in the ML training corpus.",
            )
        except ValueError as err:
            messagebox.showerror("Action Failed", str(err))

    season_combo.bind("<<ComboboxSelected>>", on_season_selected)

    complete_btn = ttk.Button(season_bar, text="Mark Season Complete", command=on_mark_complete)
    complete_btn.pack(side="right", padx=(6, 0))

    new_season_btn = ttk.Button(season_bar, text="New Season", command=on_new_season)
    new_season_btn.pack(side="right")

    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=6, pady=(2, 6))

    tabs.append(PlayersTab(notebook, manager, refresh_all))
    tabs.append(MatchDayTab(notebook, manager, refresh_all))
    tabs.append(LeaderboardTab(notebook, manager, refresh_all))
    tabs.append(MLEvaluationTab(notebook, manager, refresh_all))

    for tab, title in zip(
        tabs, ("Players", "Match Day", "Leaderboard", "ML Evaluation")
    ):
        notebook.add(tab, text=title)

    def save_now():
        if manager.save_all():
            messagebox.showinfo("Saved", "Saved successfully.")
        else:
            messagebox.showerror("Save failed", "Could not save the files.")

    def reload_now():
        manager.load_all()
        refresh_all()

    menu = tk.Menu(root)
    file_menu = tk.Menu(menu, tearoff=0)
    file_menu.add_command(label="Save", command=save_now)
    file_menu.add_command(label="Reload", command=reload_now)
    file_menu.add_separator()
    file_menu.add_command(label="Exit", command=root.destroy)
    menu.add_cascade(label="File", menu=file_menu)
    root.config(menu=menu)

    refresh_all()
    root.mainloop()


if __name__ == "__main__":
    main()
