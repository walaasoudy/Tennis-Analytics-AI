"""
AIE 501 - Sports Analytics using AI
AI-based Analysis of Individual Sports Performance (Tennis)
Author: [Your Name]
Instructor: Dr. Ahmed Magdy
Zewail City of Science and Technology
"""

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
