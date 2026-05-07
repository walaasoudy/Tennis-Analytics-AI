"""
GUI Module - Sports Analytics Application
Provides a user-friendly interface for video analysis.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import sys

# Graceful imports
try:
    from analyzer import SportsAnalyzer
    ANALYZER_AVAILABLE = True
except ImportError as e:
    ANALYZER_AVAILABLE = False
    IMPORT_ERROR = str(e)


class SportsAnalyticsApp:
    """Main GUI Application for Sports Analytics."""

    def __init__(self, root):
        self.root = root
        self.root.title("AIE 501 - Sports Analytics using AI (Tennis)")
        self.root.geometry("800x600")
        self.root.resizable(True, True)
        self.root.configure(bg="#1a1a2e")

        self.video_path = tk.StringVar()
        self.status_var = tk.StringVar(value="Ready. Please select a video file.")
        self.progress_var = tk.DoubleVar(value=0.0)
        self.analyzer = None
        self.analysis_thread = None

        self._build_ui()
        self._check_dependencies()

    def _check_dependencies(self):
        """Check if all required packages are installed."""
        missing = []
        for pkg in ["cv2", "numpy", "matplotlib", "PIL"]:
            try:
                __import__(pkg if pkg != "PIL" else "PIL.Image")
            except ImportError:
                missing.append(pkg if pkg != "cv2" else "opencv-python")

        if missing:
            msg = f"Missing packages: {', '.join(missing)}\n\nRun: pip install {' '.join(missing)}"
            self.log(f"⚠️  {msg}")
            messagebox.showwarning("Missing Dependencies", msg)

    def _build_ui(self):
        """Build the main UI layout."""
        # ── Header ──
        header = tk.Frame(self.root, bg="#16213e", pady=12)
        header.pack(fill="x")
        tk.Label(
            header, text="🎾 AI Sports Analytics — Tennis",
            font=("Helvetica", 20, "bold"),
            bg="#16213e", fg="#e94560"
        ).pack()
        tk.Label(
            header, text="AIE 501 | Zewail City of Science and Technology | Dr. Ahmed Magdy",
            font=("Helvetica", 9), bg="#16213e", fg="#a0a0b0"
        ).pack()

        # ── Video Selection ──
        frame_video = tk.LabelFrame(
            self.root, text=" 📂 Video Input ", font=("Helvetica", 10, "bold"),
            bg="#1a1a2e", fg="#e94560", bd=2, relief="groove", padx=10, pady=8
        )
        frame_video.pack(fill="x", padx=20, pady=(15, 5))

        tk.Entry(
            frame_video, textvariable=self.video_path,
            font=("Courier", 10), bg="#0f3460", fg="white",
            insertbackground="white", relief="flat", width=60
        ).pack(side="left", fill="x", expand=True, ipady=4)

        tk.Button(
            frame_video, text="Browse", command=self._browse_video,
            bg="#e94560", fg="white", font=("Helvetica", 9, "bold"),
            relief="flat", padx=10, cursor="hand2"
        ).pack(side="right", padx=(8, 0))

        # ── Options ──
        frame_opts = tk.LabelFrame(
            self.root, text=" ⚙️ Analysis Options ", font=("Helvetica", 10, "bold"),
            bg="#1a1a2e", fg="#e94560", bd=2, relief="groove", padx=10, pady=8
        )
        frame_opts.pack(fill="x", padx=20, pady=5)

        self.opt_heatmap = tk.BooleanVar(value=True)
        self.opt_trajectory = tk.BooleanVar(value=True)
        self.opt_ball = tk.BooleanVar(value=True)
        self.opt_analysis = tk.BooleanVar(value=True)
        self.opt_save_video = tk.BooleanVar(value=True)

        opts = [
            ("🔥 Generate Heatmap (MANDATORY)", self.opt_heatmap),
            ("📍 Player Trajectories", self.opt_trajectory),
            ("🎾 Ball Detection", self.opt_ball),
            ("📊 Match Analysis Report", self.opt_analysis),
            ("🎬 Save Processed Video", self.opt_save_video),
        ]
        for i, (label, var) in enumerate(opts):
            tk.Checkbutton(
                frame_opts, text=label, variable=var,
                bg="#1a1a2e", fg="white", selectcolor="#0f3460",
                font=("Helvetica", 9), activebackground="#1a1a2e",
                activeforeground="white"
            ).grid(row=i // 3, column=i % 3, sticky="w", padx=10, pady=2)

        # Max frames option
        tk.Label(frame_opts, text="Max Frames:", bg="#1a1a2e", fg="#a0a0b0",
                 font=("Helvetica", 9)).grid(row=2, column=0, sticky="w", padx=10)
        self.max_frames = tk.IntVar(value=500)
        tk.Spinbox(frame_opts, from_=50, to=5000, increment=50,
                   textvariable=self.max_frames, width=8,
                   bg="#0f3460", fg="white", insertbackground="white"
                   ).grid(row=2, column=1, sticky="w")

        # ── Buttons ──
        frame_btns = tk.Frame(self.root, bg="#1a1a2e", pady=8)
        frame_btns.pack(fill="x", padx=20)

        self.btn_run = tk.Button(
            frame_btns, text="▶  Run Analysis", command=self._run_analysis,
            bg="#e94560", fg="white", font=("Helvetica", 12, "bold"),
            relief="flat", padx=20, pady=8, cursor="hand2"
        )
        self.btn_run.pack(side="left", padx=(0, 10))

        self.btn_stop = tk.Button(
            frame_btns, text="■  Stop", command=self._stop_analysis,
            bg="#555577", fg="white", font=("Helvetica", 12, "bold"),
            relief="flat", padx=20, pady=8, cursor="hand2", state="disabled"
        )
        self.btn_stop.pack(side="left", padx=(0, 10))

        tk.Button(
            frame_btns, text="📁 Open Outputs", command=self._open_outputs,
            bg="#0f3460", fg="white", font=("Helvetica", 10),
            relief="flat", padx=14, pady=8, cursor="hand2"
        ).pack(side="left")

        # ── Progress ──
        frame_prog = tk.Frame(self.root, bg="#1a1a2e")
        frame_prog.pack(fill="x", padx=20, pady=(5, 0))

        self.progress_bar = ttk.Progressbar(
            frame_prog, variable=self.progress_var, maximum=100,
            mode="determinate", length=400
        )
        self.progress_bar.pack(fill="x")

        # ── Log ──
        frame_log = tk.LabelFrame(
            self.root, text=" 📋 Log ", font=("Helvetica", 10, "bold"),
            bg="#1a1a2e", fg="#e94560", bd=2, relief="groove"
        )
        frame_log.pack(fill="both", expand=True, padx=20, pady=(5, 15))

        self.log_text = tk.Text(
            frame_log, bg="#0a0a1a", fg="#00ff88",
            font=("Courier", 9), relief="flat", state="disabled",
            wrap="word"
        )
        scrollbar = ttk.Scrollbar(frame_log, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.log_text.pack(fill="both", expand=True, padx=4, pady=4)

        # ── Status bar ──
        tk.Label(
            self.root, textvariable=self.status_var,
            bg="#16213e", fg="#a0a0b0", font=("Helvetica", 9),
            anchor="w", padx=10
        ).pack(fill="x", side="bottom")

        self.log("✅ Application started. Select a video to begin.")
        self.log("📌 Supported sports: Tennis | Outputs saved to: ./outputs/")

    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="Select Match Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("All files", "*.*")]
        )
        if path:
            self.video_path.set(path)
            self.log(f"📂 Video selected: {os.path.basename(path)}")

    def _run_analysis(self):
        if not self.video_path.get():
            messagebox.showwarning("No Video", "Please select a video file first.")
            return
        if not os.path.exists(self.video_path.get()):
            messagebox.showerror("File Not Found", "The selected video file does not exist.")
            return

        if not ANALYZER_AVAILABLE:
            messagebox.showerror("Import Error", f"Cannot run analysis:\n{IMPORT_ERROR}")
            return

        self.btn_run.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.progress_var.set(0)
        self._stop_flag = False

        options = {
            "heatmap": self.opt_heatmap.get(),
            "trajectory": self.opt_trajectory.get(),
            "ball": self.opt_ball.get(),
            "analysis": self.opt_analysis.get(),
            "save_video": self.opt_save_video.get(),
            "max_frames": self.max_frames.get(),
        }

        self.analysis_thread = threading.Thread(
            target=self._analysis_worker,
            args=(self.video_path.get(), options),
            daemon=True
        )
        self.analysis_thread.start()

    def _analysis_worker(self, video_path, options):
        try:
            self._update_status("🔄 Initializing analyzer...")
            self.log("=" * 50)
            self.log("🚀 Starting analysis pipeline...")

            analyzer = SportsAnalyzer(
                video_path=video_path,
                output_dir="outputs",
                options=options,
                log_callback=self.log,
                progress_callback=self._update_progress,
                stop_flag=lambda: getattr(self, '_stop_flag', False)
            )
            analyzer.run()

            if not self._stop_flag:
                self._update_status("✅ Analysis complete! Check outputs folder.")
                self.log("=" * 50)
                self.log("✅ All done! Results saved to ./outputs/")
                self.root.after(0, lambda: messagebox.showinfo(
                    "Complete", "Analysis finished!\nResults saved in the 'outputs' folder."
                ))
        except Exception as e:
            self.log(f"❌ Error: {e}")
            self._update_status(f"❌ Error: {e}")
            import traceback
            self.log(traceback.format_exc())
        finally:
            self.root.after(0, self._reset_buttons)

    def _stop_analysis(self):
        self._stop_flag = True
        self.log("⏹️  Stop requested...")
        self._update_status("Stopping...")

    def _reset_buttons(self):
        self.btn_run.config(state="normal")
        self.btn_stop.config(state="disabled")

    def _open_outputs(self):
        outputs_dir = os.path.abspath("outputs")
        os.makedirs(outputs_dir, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(outputs_dir)
        elif sys.platform == "darwin":
            os.system(f"open '{outputs_dir}'")
        else:
            os.system(f"xdg-open '{outputs_dir}'")

    def log(self, message):
        def _append():
            self.log_text.config(state="normal")
            self.log_text.insert("end", message + "\n")
            self.log_text.see("end")
            self.log_text.config(state="disabled")
        self.root.after(0, _append)

    def _update_status(self, msg):
        self.root.after(0, lambda: self.status_var.set(msg))

    def _update_progress(self, value):
        self.root.after(0, lambda: self.progress_var.set(value))
