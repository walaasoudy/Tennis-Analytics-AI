import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from gui import SportsAnalyticsApp
import tkinter as tk


def main():
    root = tk.Tk()
    app = SportsAnalyticsApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
