# main.py - Entry point that loads the 2024-25 and 2025-26 season CSVs and launches the Tkinter GUI
import os
import tkinter as tk
from tkinter import ttk, messagebox

from manager import PlayerManager
from gui_players import PlayersTab
from gui_matchday import MatchDayTab
from gui_leaderboard import LeaderboardTab
from gui_ml import MLChartsTab

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# Initialize the manager, create the main window with 4 tabs, and start Tkinter
def main():
    data_dir = os.path.join(BASE_DIR, "data")
    pl_dataset_csv = os.path.join(data_dir, "pl_dataset.csv")

    manager = PlayerManager(data_dir, pl_dataset_csv)
    load_message = manager.load_all()

    root = tk.Tk()
    root.title("Premier League Player Analyzer (2024-25 & 2025-26 | KNN & Charts)")
    root.geometry("1220x740")

    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True)

    tabs = []

    def refresh_all():
        for tab in tabs:
            tab.refresh()

    tabs.append(PlayersTab(notebook, manager, refresh_all))
    tabs.append(MatchDayTab(notebook, manager, refresh_all))
    tabs.append(LeaderboardTab(notebook, manager, refresh_all))
    tabs.append(MLChartsTab(notebook, manager, refresh_all))

    for tab, title in zip(tabs, ("Players", "Match Day", "Leaderboard", "ML & Charts")):
        notebook.add(tab, text=title)

    status_var = tk.StringVar(value=load_message)
    status_bar = ttk.Label(root, textvariable=status_var, relief="sunken", anchor="w", padding=(6, 2))
    status_bar.pack(side="bottom", fill="x")

    def save_now():
        if manager.save_all():
            status_var.set("Saved both 2024-25 and 2025-26 season files.")
            messagebox.showinfo("Saved", "Saved successfully.")
        else:
            messagebox.showerror("Save failed", "Could not save the files.")

    def reload_now():
        msg = manager.load_all()
        status_var.set(msg)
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
