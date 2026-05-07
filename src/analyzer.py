# """
# Analyzer Module - Core AI Pipeline
# Handles player detection, tracking, heatmap generation, and match analysis.
# """

# import cv2
# import numpy as np
# import os
# import json
# import time
# from datetime import datetime

# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import matplotlib.patches as patches
# from matplotlib.colors import LinearSegmentedColormap

# from PIL import Image, ImageDraw, ImageFont


# class SportsAnalyzer:
#     """
#     Main analysis pipeline for Tennis match video.
    
#     Steps:
#     1. Load video
#     2. Detect players per frame (background subtraction + contour filtering)
#     3. Track player positions across frames
#     4. Optionally detect ball (color-based HSV filter)
#     5. Generate heatmaps
#     6. Generate trajectory plots
#     7. Produce match analysis report
#     8. Optionally save annotated video
#     """

#     def __init__(self, video_path, output_dir, options, log_callback=None,
#                  progress_callback=None, stop_flag=None):
#         self.video_path = video_path
#         self.output_dir = output_dir
#         self.options = options
#         self.log = log_callback or print
#         self.set_progress = progress_callback or (lambda v: None)
#         self.should_stop = stop_flag or (lambda: False)

#         os.makedirs(self.output_dir, exist_ok=True)

#         # Tracking data
#         self.player1_positions = []   # Player near bottom half
#         self.player2_positions = []   # Player near top half
#         self.ball_positions = []
#         self.frame_count = 0
#         self.fps = 30.0
#         self.width = 0
#         self.height = 0

#         # Timestamp for unique output names
#         self.ts = datetime.now().strftime("%Y%m%d_%H%M%S")

#     # ──────────────────────────────────────────────
#     # PUBLIC
#     # ──────────────────────────────────────────────

#     def run(self):
#         """Execute the full analysis pipeline."""
#         self.log("📹 Opening video...")
#         cap = cv2.VideoCapture(self.video_path)
#         if not cap.isOpened():
#             raise IOError(f"Cannot open video: {self.video_path}")

#         self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
#         self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#         self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#         total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#         max_frames = self.options.get("max_frames", 500)
#         total_frames = min(total_frames, max_frames)

#         self.log(f"📐 Resolution: {self.width}x{self.height} | FPS: {self.fps:.1f} | Frames to process: {total_frames}")

#         # Background subtractor for player detection
#         bg_subtractor = cv2.createBackgroundSubtractorMOG2(
#             history=100, varThreshold=40, detectShadows=False
#         )

#         # Optional video writer
#         video_writer = None
#         if self.options.get("save_video"):
#             out_path = os.path.join(self.output_dir, f"processed_{self.ts}.avi")
#             fourcc = cv2.VideoWriter_fourcc(*"XVID")
#             video_writer = cv2.VideoWriter(out_path, fourcc, self.fps, (self.width, self.height))
#             self.log(f"🎬 Output video: {out_path}")

#         self.log("🔍 Processing frames...")
#         processed = 0

#         while processed < max_frames:
#             if self.should_stop():
#                 self.log("⏹️  Analysis stopped by user.")
#                 break

#             ret, frame = cap.read()
#             if not ret:
#                 break

#             annotated = self._process_frame(frame, bg_subtractor, processed)

#             if video_writer:
#                 video_writer.write(annotated)

#             processed += 1
#             self.frame_count = processed

#             if processed % 30 == 0:
#                 pct = (processed / max_frames) * 60  # first 60% = processing
#                 self.set_progress(pct)
#                 self.log(f"  ⏱  Processed {processed}/{max_frames} frames...")

#         cap.release()
#         if video_writer:
#             video_writer.release()

#         self.log(f"✅ Frame processing complete. Total: {self.frame_count}")

#         # ── Post-processing outputs ──
#         self.set_progress(65)
#         if self.options.get("heatmap"):
#             self._generate_heatmaps()

#         self.set_progress(75)
#         if self.options.get("trajectory"):
#             self._generate_trajectories()

#         self.set_progress(85)
#         if self.options.get("analysis"):
#             self._generate_analysis_report()

#         self.set_progress(95)
#         self._save_raw_data()
#         self.set_progress(100)

#     # ──────────────────────────────────────────────
#     # FRAME PROCESSING
#     # ──────────────────────────────────────────────

#     def _process_frame(self, frame, bg_subtractor, frame_idx):
#         """Detect players and ball in a single frame."""
#         annotated = frame.copy()

#         # ── Player detection via background subtraction ──
#         fg_mask = bg_subtractor.apply(frame)
#         # Morphological cleanup
#         kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
#         fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
#         fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

#         contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#         player_detections = []
#         for cnt in contours:
#             area = cv2.contourArea(cnt)
#             if 800 < area < 30000:   # Rough human-sized range
#                 x, y, w, h = cv2.boundingRect(cnt)
#                 aspect = h / (w + 1e-5)
#                 if 0.8 < aspect < 5.0:   # Roughly upright
#                     cx = x + w // 2
#                     cy = y + h // 2
#                     player_detections.append((cx, cy, x, y, w, h, area))

#         # Sort by area descending, take top 2
#         player_detections.sort(key=lambda d: d[6], reverse=True)
#         player_detections = player_detections[:2]

#         # Assign to player1 (bottom) and player2 (top) based on y-position
#         if len(player_detections) == 2:
#             p = sorted(player_detections, key=lambda d: d[1])
#             self.player2_positions.append((p[0][0], p[0][1]))
#             self.player1_positions.append((p[1][0], p[1][1]))
#             # Draw
#             for i, det in enumerate(p):
#                 cx, cy, x, y, w, h, _ = det
#                 color = (0, 255, 100) if i == 1 else (255, 100, 0)
#                 cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 2)
#                 label = "P1" if i == 1 else "P2"
#                 cv2.putText(annotated, label, (x, y-6),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
#         elif len(player_detections) == 1:
#             d = player_detections[0]
#             cx, cy, x, y, w, h, _ = d
#             if cy > self.height // 2:
#                 self.player1_positions.append((cx, cy))
#             else:
#                 self.player2_positions.append((cx, cy))
#             cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 100), 2)

#         # ── Ball detection (optional) ──
#         if self.options.get("ball"):
#             ball = self._detect_ball(frame)
#             if ball:
#                 bx, by = ball
#                 self.ball_positions.append((bx, by, frame_idx))
#                 cv2.circle(annotated, (bx, by), 8, (0, 255, 255), 2)
#                 cv2.circle(annotated, (bx, by), 3, (0, 255, 255), -1)

#         # ── Frame info overlay ──
#         cv2.putText(annotated, f"Frame: {frame_idx}", (10, 25),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
#         cv2.putText(annotated, f"P1 detections: {len(self.player1_positions)}",
#                     (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 1)

#         return annotated

#     def _detect_ball(self, frame):
#         """Detect tennis ball by HSV color (yellow-green)."""
#         hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
#         # Tennis ball is yellow-green
#         lower = np.array([25, 80, 80])
#         upper = np.array([65, 255, 255])
#         mask = cv2.inRange(hsv, lower, upper)
#         kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
#         mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

#         contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#         best = None
#         best_score = 0
#         for cnt in contours:
#             area = cv2.contourArea(cnt)
#             if 20 < area < 800:
#                 (x, y), radius = cv2.minEnclosingCircle(cnt)
#                 circularity = area / (np.pi * radius ** 2 + 1e-5)
#                 if circularity > 0.5 and area > best_score:
#                     best_score = area
#                     best = (int(x), int(y))
#         return best

#     # ──────────────────────────────────────────────
#     # HEATMAPS
#     # ──────────────────────────────────────────────

#     def _generate_heatmaps(self):
#         """Generate movement heatmaps for each player."""
#         self.log("🔥 Generating heatmaps...")

#         for player_id, positions in [("Player_1", self.player1_positions),
#                                       ("Player_2", self.player2_positions)]:
#             if not positions:
#                 self.log(f"  ⚠️  No detections for {player_id}, skipping heatmap.")
#                 continue

#             heatmap = np.zeros((self.height, self.width), dtype=np.float32)
#             for (x, y) in positions:
#                 if 0 <= x < self.width and 0 <= y < self.height:
#                     heatmap[y, x] += 1.0

#             # Gaussian blur for smooth heatmap
#             heatmap = cv2.GaussianBlur(heatmap, (61, 61), 0)
#             if heatmap.max() > 0:
#                 heatmap = heatmap / heatmap.max()

#             # ── Matplotlib figure ──
#             fig, ax = plt.subplots(figsize=(10, 7))
#             fig.patch.set_facecolor("#0a0a1a")
#             ax.set_facecolor("#0a0a1a")

#             # Custom tennis-court-style colormap
#             colors = ["#0a0a1a", "#003366", "#0066ff", "#00cc44", "#ffff00", "#ff4400"]
#             cmap = LinearSegmentedColormap.from_list("tennis_heat", colors)

#             im = ax.imshow(heatmap, cmap=cmap, interpolation="bilinear",
#                            aspect="auto", origin="upper",
#                            extent=[0, self.width, self.height, 0])

#             # Draw simple tennis court overlay
#             self._draw_court_lines(ax)

#             plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02,
#                          label="Movement Density").ax.yaxis.label.set_color("white")

#             ax.set_title(f"Movement Heatmap — {player_id.replace('_', ' ')}",
#                          color="white", fontsize=14, fontweight="bold", pad=12)
#             ax.set_xlabel("Court Width (px)", color="#a0a0b0")
#             ax.set_ylabel("Court Height (px)", color="#a0a0b0")
#             ax.tick_params(colors="#a0a0b0")
#             for spine in ax.spines.values():
#                 spine.set_edgecolor("#333355")

#             # Dominant zone annotation
#             dom = self._dominant_zone(positions)
#             ax.text(0.02, 0.97, f"Dominant zone: {dom}",
#                     transform=ax.transAxes, color="yellow",
#                     fontsize=9, va="top",
#                     bbox=dict(facecolor="#00000088", edgecolor="none", pad=3))

#             path = os.path.join(self.output_dir, f"heatmap_{player_id}_{self.ts}.png")
#             plt.tight_layout()
#             plt.savefig(path, dpi=150, bbox_inches="tight",
#                         facecolor=fig.get_facecolor())
#             plt.close(fig)
#             self.log(f"  ✅ Saved: {os.path.basename(path)}")

#         # Combined heatmap
#         self._generate_combined_heatmap()

#     def _draw_court_lines(self, ax):
#         """Draw simplified tennis court lines over heatmap."""
#         w, h = self.width, self.height
#         lw = 1.2
#         color = "#ffffff44"
#         # Baselines
#         ax.axhline(y=h * 0.08, color=color, lw=lw, linestyle="--")
#         ax.axhline(y=h * 0.92, color=color, lw=lw, linestyle="--")
#         # Net
#         ax.axhline(y=h * 0.5, color="#ffffff88", lw=2)
#         # Side lines
#         ax.axvline(x=w * 0.1, color=color, lw=lw, linestyle="--")
#         ax.axvline(x=w * 0.9, color=color, lw=lw, linestyle="--")
#         # Service boxes
#         ax.axhline(y=h * 0.3, color=color, lw=lw * 0.8, linestyle=":")
#         ax.axhline(y=h * 0.7, color=color, lw=lw * 0.8, linestyle=":")
#         ax.axvline(x=w * 0.5, color=color, lw=lw * 0.8, linestyle=":")

#     def _generate_combined_heatmap(self):
#         """Combined side-by-side heatmap for both players."""
#         if not self.player1_positions and not self.player2_positions:
#             return

#         fig, axes = plt.subplots(1, 2, figsize=(16, 6))
#         fig.patch.set_facecolor("#0a0a1a")
#         fig.suptitle("Combined Player Movement Heatmaps", color="white",
#                      fontsize=16, fontweight="bold")

#         colors = ["#0a0a1a", "#003366", "#0066ff", "#00cc44", "#ffff00", "#ff4400"]
#         cmap = LinearSegmentedColormap.from_list("tennis_heat", colors)

#         for ax, (pid, positions) in zip(axes, [("Player 1", self.player1_positions),
#                                                 ("Player 2", self.player2_positions)]):
#             ax.set_facecolor("#0a0a1a")
#             if positions:
#                 heatmap = np.zeros((self.height, self.width), dtype=np.float32)
#                 for (x, y) in positions:
#                     if 0 <= x < self.width and 0 <= y < self.height:
#                         heatmap[y, x] += 1.0
#                 heatmap = cv2.GaussianBlur(heatmap, (61, 61), 0)
#                 if heatmap.max() > 0:
#                     heatmap /= heatmap.max()
#                 ax.imshow(heatmap, cmap=cmap, interpolation="bilinear",
#                           aspect="auto", origin="upper",
#                           extent=[0, self.width, self.height, 0])
#                 self._draw_court_lines(ax)
#             ax.set_title(pid, color="white", fontsize=12)
#             ax.tick_params(colors="#a0a0b0")

#         path = os.path.join(self.output_dir, f"heatmap_combined_{self.ts}.png")
#         plt.tight_layout()
#         plt.savefig(path, dpi=150, bbox_inches="tight",
#                     facecolor=fig.get_facecolor())
#         plt.close(fig)
#         self.log(f"  ✅ Saved: {os.path.basename(path)}")

#     def _dominant_zone(self, positions):
#         """Return dominant zone label based on average position."""
#         if not positions:
#             return "Unknown"
#         xs = [p[0] for p in positions]
#         ys = [p[1] for p in positions]
#         cx = np.mean(xs) / self.width
#         cy = np.mean(ys) / self.height
#         h_zone = "Left" if cx < 0.4 else ("Right" if cx > 0.6 else "Center")
#         v_zone = "Baseline" if cy > 0.7 else ("Net" if cy < 0.3 else "Mid-Court")
#         return f"{v_zone} {h_zone}"

#     # ──────────────────────────────────────────────
#     # TRAJECTORIES
#     # ──────────────────────────────────────────────

#     def _generate_trajectories(self):
#         """Generate player movement trajectory plots."""
#         self.log("📍 Generating trajectories...")

#         fig, ax = plt.subplots(figsize=(12, 8))
#         fig.patch.set_facecolor("#0a0a1a")
#         ax.set_facecolor("#0a0a1a")
#         ax.set_xlim(0, self.width)
#         ax.set_ylim(self.height, 0)

#         self._draw_court_lines(ax)

#         for positions, label, color in [
#             (self.player1_positions, "Player 1", "#00ff88"),
#             (self.player2_positions, "Player 2", "#ff6644"),
#         ]:
#             if len(positions) < 2:
#                 continue
#             xs = [p[0] for p in positions]
#             ys = [p[1] for p in positions]
#             # Color-coded by time
#             n = len(xs)
#             for i in range(1, n):
#                 alpha = 0.3 + 0.7 * (i / n)
#                 ax.plot([xs[i-1], xs[i]], [ys[i-1], ys[i]],
#                         color=color, alpha=alpha, lw=0.8)
#             ax.scatter(xs[0], ys[0], s=80, color=color, marker="o", zorder=5, label=f"{label} start")
#             ax.scatter(xs[-1], ys[-1], s=80, color=color, marker="X", zorder=5, label=f"{label} end")

#         # Ball trajectory
#         if self.ball_positions and len(self.ball_positions) > 2:
#             bxs = [b[0] for b in self.ball_positions]
#             bys = [b[1] for b in self.ball_positions]
#             ax.plot(bxs, bys, color="#ffff00", lw=0.6, alpha=0.5, linestyle=":", label="Ball")

#         ax.legend(facecolor="#1a1a2e", edgecolor="#333355", labelcolor="white")
#         ax.set_title("Player Movement Trajectories", color="white", fontsize=14, fontweight="bold")
#         ax.set_xlabel("Court Width (px)", color="#a0a0b0")
#         ax.set_ylabel("Court Height (px)", color="#a0a0b0")
#         ax.tick_params(colors="#a0a0b0")
#         for spine in ax.spines.values():
#             spine.set_edgecolor("#333355")

#         path = os.path.join(self.output_dir, f"trajectories_{self.ts}.png")
#         plt.tight_layout()
#         plt.savefig(path, dpi=150, bbox_inches="tight",
#                     facecolor=fig.get_facecolor())
#         plt.close(fig)
#         self.log(f"  ✅ Saved: {os.path.basename(path)}")

#     # ──────────────────────────────────────────────
#     # MATCH ANALYSIS
#     # ──────────────────────────────────────────────

#     def _generate_analysis_report(self):
#         """Generate a visual match analysis summary."""
#         self.log("📊 Generating match analysis report...")

#         stats = self._compute_stats()

#         fig = plt.figure(figsize=(14, 10))
#         fig.patch.set_facecolor("#0a0a1a")
#         gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)
#         fig.suptitle("Match Analysis Report — Tennis", color="white",
#                      fontsize=18, fontweight="bold", y=0.98)

#         # ── 1. Distance covered bar ──
#         ax1 = fig.add_subplot(gs[0, 0])
#         self._style_ax(ax1, "Distance Covered (px)")
#         players = ["Player 1", "Player 2"]
#         distances = [stats["p1_distance"], stats["p2_distance"]]
#         bars = ax1.bar(players, distances, color=["#00ff88", "#ff6644"], width=0.5)
#         ax1.bar_label(bars, fmt="%.0f", color="white", fontsize=9)

#         # ── 2. Coverage zones ──
#         ax2 = fig.add_subplot(gs[0, 1])
#         self._style_ax(ax2, "Court Zone Coverage")
#         zone_labels = ["Baseline", "Mid", "Net"]
#         p1_zones = stats["p1_zones"]
#         p2_zones = stats["p2_zones"]
#         x = np.arange(len(zone_labels))
#         ax2.bar(x - 0.2, p1_zones, 0.35, label="P1", color="#00ff88")
#         ax2.bar(x + 0.2, p2_zones, 0.35, label="P2", color="#ff6644")
#         ax2.set_xticks(x)
#         ax2.set_xticklabels(zone_labels, color="white")
#         ax2.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=8)

#         # ── 3. Speed over time ──
#         ax3 = fig.add_subplot(gs[0, 2])
#         self._style_ax(ax3, "Movement Speed Over Time")
#         if stats["p1_speeds"]:
#             t = np.linspace(0, self.frame_count / self.fps, len(stats["p1_speeds"]))
#             ax3.plot(t, stats["p1_speeds"], color="#00ff88", lw=1.2, alpha=0.8, label="P1")
#         if stats["p2_speeds"]:
#             t2 = np.linspace(0, self.frame_count / self.fps, len(stats["p2_speeds"]))
#             ax3.plot(t2, stats["p2_speeds"], color="#ff6644", lw=1.2, alpha=0.8, label="P2")
#         ax3.set_xlabel("Time (s)", color="#a0a0b0", fontsize=8)
#         ax3.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=8)

#         # ── 4. Aggression index ──
#         ax4 = fig.add_subplot(gs[1, 0])
#         self._style_ax(ax4, "Aggression Index")
#         agg = [stats["p1_aggression"], stats["p2_aggression"]]
#         colors_ag = ["#00ff88" if a < 50 else "#ff4444" for a in agg]
#         ax4.barh(players, agg, color=colors_ag)
#         ax4.set_xlim(0, 100)
#         ax4.axvline(50, color="#ffffff44", lw=1, linestyle="--")
#         ax4.text(52, 0.4, "Aggressive →", color="#a0a0b0", fontsize=7)

#         # ── 5. Text summary ──
#         ax5 = fig.add_subplot(gs[1, 1:])
#         ax5.set_facecolor("#16213e")
#         ax5.set_xlim(0, 1)
#         ax5.set_ylim(0, 1)
#         ax5.axis("off")
#         summary_lines = [
#             f"📋 MATCH SUMMARY",
#             f"",
#             f"Frames analyzed:  {self.frame_count}",
#             f"Duration:         {self.frame_count / self.fps:.1f}s",
#             f"",
#             f"Player 1:",
#             f"  Distance: {stats['p1_distance']:.0f} px",
#             f"  Avg Speed: {stats['p1_avg_speed']:.1f} px/frame",
#             f"  Dominant Zone: {stats['p1_dominant_zone']}",
#             f"",
#             f"Player 2:",
#             f"  Distance: {stats['p2_distance']:.0f} px",
#             f"  Avg Speed: {stats['p2_avg_speed']:.1f} px/frame",
#             f"  Dominant Zone: {stats['p2_dominant_zone']}",
#             f"",
#             f"Ball detections: {len(self.ball_positions)}",
#         ]
#         for i, line in enumerate(summary_lines):
#             color = "#e94560" if "SUMMARY" in line else ("#00ff88" if "Player 1" in line
#                     else ("#ff6644" if "Player 2" in line else "white"))
#             ax5.text(0.05, 0.97 - i * 0.063, line,
#                      color=color, fontsize=9,
#                      fontfamily="monospace", va="top",
#                      transform=ax5.transAxes)

#         path = os.path.join(self.output_dir, f"analysis_report_{self.ts}.png")
#         plt.savefig(path, dpi=150, bbox_inches="tight",
#                     facecolor=fig.get_facecolor())
#         plt.close(fig)
#         self.log(f"  ✅ Saved: {os.path.basename(path)}")

#         # Also save JSON stats
#         json_path = os.path.join(self.output_dir, f"stats_{self.ts}.json")
#         json_stats = {k: (v if not isinstance(v, np.ndarray) else v.tolist())
#                       for k, v in stats.items()
#                       if not isinstance(v, list) or len(v) < 100}
#         with open(json_path, "w") as f:
#             json.dump(json_stats, f, indent=2, default=str)
#         self.log(f"  ✅ Saved: {os.path.basename(json_path)}")

#     def _style_ax(self, ax, title):
#         ax.set_facecolor("#1a1a2e")
#         ax.set_title(title, color="white", fontsize=10, fontweight="bold")
#         ax.tick_params(colors="#a0a0b0", labelsize=8)
#         ax.yaxis.label.set_color("#a0a0b0")
#         for spine in ax.spines.values():
#             spine.set_edgecolor("#333355")

#     def _compute_stats(self):
#         """Compute match statistics from tracking data."""
#         def total_distance(positions):
#             if len(positions) < 2:
#                 return 0.0
#             pts = np.array(positions)
#             diffs = np.diff(pts, axis=0)
#             return float(np.sum(np.linalg.norm(diffs, axis=1)))

#         def speeds(positions, window=5):
#             if len(positions) < 2:
#                 return []
#             pts = np.array(positions, dtype=float)
#             diffs = np.diff(pts, axis=0)
#             raw = np.linalg.norm(diffs, axis=1)
#             if len(raw) < window:
#                 return raw.tolist()
#             return np.convolve(raw, np.ones(window)/window, mode="valid").tolist()

#         def zone_distribution(positions):
#             if not positions:
#                 return [0, 0, 0]
#             ys = np.array([p[1] for p in positions]) / self.height
#             baseline = float(np.sum(ys > 0.65))
#             mid = float(np.sum((ys >= 0.35) & (ys <= 0.65)))
#             net = float(np.sum(ys < 0.35))
#             total = baseline + mid + net + 1e-5
#             return [baseline/total*100, mid/total*100, net/total*100]

#         def aggression(positions):
#             """Net position time as % = aggression indicator."""
#             if not positions:
#                 return 50.0
#             ys = np.array([p[1] for p in positions]) / self.height
#             return float(np.mean(ys < 0.4) * 100)

#         p1d = total_distance(self.player1_positions)
#         p2d = total_distance(self.player2_positions)
#         p1s = speeds(self.player1_positions)
#         p2s = speeds(self.player2_positions)

#         return {
#             "p1_distance": p1d,
#             "p2_distance": p2d,
#             "p1_avg_speed": float(np.mean(p1s)) if p1s else 0.0,
#             "p2_avg_speed": float(np.mean(p2s)) if p2s else 0.0,
#             "p1_speeds": p1s[:200],
#             "p2_speeds": p2s[:200],
#             "p1_zones": zone_distribution(self.player1_positions),
#             "p2_zones": zone_distribution(self.player2_positions),
#             "p1_aggression": aggression(self.player1_positions),
#             "p2_aggression": aggression(self.player2_positions),
#             "p1_dominant_zone": self._dominant_zone(self.player1_positions),
#             "p2_dominant_zone": self._dominant_zone(self.player2_positions),
#             "total_frames": self.frame_count,
#             "duration_seconds": self.frame_count / self.fps,
#             "ball_detections": len(self.ball_positions),
#         }

#     # ──────────────────────────────────────────────
#     # SAVE RAW DATA
#     # ──────────────────────────────────────────────

#     def _save_raw_data(self):
#         """Save raw position data as CSV for further analysis."""
#         import csv
#         for pid, positions in [("player1", self.player1_positions),
#                                 ("player2", self.player2_positions)]:
#             path = os.path.join(self.output_dir, f"{pid}_positions_{self.ts}.csv")
#             with open(path, "w", newline="") as f:
#                 writer = csv.writer(f)
#                 writer.writerow(["frame", "x", "y"])
#                 for i, (x, y) in enumerate(positions):
#                     writer.writerow([i, x, y])
#         self.log("  ✅ Raw position CSVs saved.")
# """
# Analyzer Module - Core AI Pipeline (YOLO Version)
# """

# import cv2
# import numpy as np
# import os
# import json
# from datetime import datetime

# from ultralytics import YOLO

# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# from matplotlib.colors import LinearSegmentedColormap


# class SportsAnalyzer:

#     def __init__(self, video_path, output_dir, options,
#                  log_callback=None, progress_callback=None, stop_flag=None):

#         self.video_path = video_path
#         self.output_dir = output_dir
#         self.options = options

#         self.log = log_callback or print
#         self.set_progress = progress_callback or (lambda v: None)
#         self.should_stop = stop_flag or (lambda: False)

#         os.makedirs(self.output_dir, exist_ok=True)

#         # 🔥 تحميل YOLO
#         self.model = YOLO("yolov8n.pt")

#         self.player1_positions = []
#         self.player2_positions = []
#         self.ball_positions = []

#         self.frame_count = 0
#         self.fps = 30
#         self.width = 0
#         self.height = 0

#         self.ts = datetime.now().strftime("%Y%m%d_%H%M%S")

#     # ─────────────────────────────
#     def run(self):
#         self.log("📹 Opening video...")

#         cap = cv2.VideoCapture(self.video_path)
#         if not cap.isOpened():
#             raise IOError("Cannot open video")

#         self.fps = cap.get(cv2.CAP_PROP_FPS) or 30
#         self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#         self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

#         max_frames = self.options.get("max_frames", 500)

#         video_writer = None
#         if self.options.get("save_video"):
#             out_path = os.path.join(self.output_dir, f"processed_{self.ts}.avi")
#             fourcc = cv2.VideoWriter_fourcc(*"XVID")
#             video_writer = cv2.VideoWriter(out_path, fourcc, self.fps, (self.width, self.height))

#         processed = 0

#         while processed < max_frames:

#             if self.should_stop():
#                 break

#             ret, frame = cap.read()
#             if not ret:
#                 break

#             annotated = self._process_frame(frame)

#             if video_writer:
#                 video_writer.write(annotated)

#             processed += 1
#             self.frame_count = processed

#         cap.release()
#         if video_writer:
#             video_writer.release()

#         self.log("✅ Done processing")

#         if self.options.get("heatmap"):
#             self._generate_heatmaps()

#     # ─────────────────────────────
#     def _process_frame(self, frame):
#         annotated = frame.copy()

#         # 🔥 YOLO Detection
#         results = self.model(frame, verbose=False)[0]

#         detections = []

#         for box in results.boxes:
#             cls = int(box.cls[0])

#             # class 0 = person
#             if cls == 0:
#                 x1, y1, x2, y2 = map(int, box.xyxy[0])

#                 cx = (x1 + x2) // 2
#                 cy = (y1 + y2) // 2

#                 area = (x2 - x1) * (y2 - y1)

#                 detections.append((cx, cy, x1, y1, x2, y2, area))

#         # نختار أكبر 2 (لاعبين)
#         detections.sort(key=lambda d: d[6], reverse=True)
#         detections = detections[:2]

#         if len(detections) == 2:
#             p = sorted(detections, key=lambda d: d[1])

#             self.player2_positions.append((p[0][0], p[0][1]))
#             self.player1_positions.append((p[1][0], p[1][1]))

#             for i, det in enumerate(p):
#                 cx, cy, x1, y1, x2, y2, _ = det

#                 color = (0, 255, 0) if i == 1 else (255, 0, 0)
#                 label = "P1" if i == 1 else "P2"

#                 cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
#                 cv2.putText(annotated, label, (x1, y1 - 5),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

#         return annotated

#     # ─────────────────────────────
#     def _generate_heatmaps(self):

#         for name, positions in [("P1", self.player1_positions),
#                                 ("P2", self.player2_positions)]:

#             if not positions:
#                 continue

#             heatmap = np.zeros((self.height, self.width))

#             for x, y in positions:
#                 heatmap[y, x] += 1

#             heatmap = cv2.GaussianBlur(heatmap, (61, 61), 0)

#             if heatmap.max() > 0:
#                 heatmap /= heatmap.max()

#             plt.figure(figsize=(8, 6))

#             cmap = LinearSegmentedColormap.from_list(
#                 "heat", ["black", "blue", "green", "yellow", "red"]
#             )

#             plt.imshow(heatmap, cmap=cmap)
#             plt.title(f"Heatmap {name}")

#             path = os.path.join(self.output_dir, f"heatmap_{name}_{self.ts}.png")
#             plt.savefig(path)
#             plt.close()


# """
# Analyzer Module - Core AI Pipeline (YOLO Version)
# """

# import cv2
# import numpy as np
# import os
# import json
# from datetime import datetime

# from ultralytics import YOLO

# import matplotlib
# matplotlib.use("Agg")

# import matplotlib.pyplot as plt
# from matplotlib.colors import LinearSegmentedColormap


# class SportsAnalyzer:

#     def __init__(
#         self,
#         video_path,
#         output_dir,
#         options,
#         log_callback=None,
#         progress_callback=None,
#         stop_flag=None
#     ):

#         self.video_path = video_path
#         self.output_dir = output_dir
#         self.options = options

#         self.log = log_callback or print
#         self.set_progress = progress_callback or (lambda v: None)
#         self.should_stop = stop_flag or (lambda: False)

#         os.makedirs(self.output_dir, exist_ok=True)

#         # YOLO Model
#         self.model = YOLO("yolov8n.pt")

#         # Tracking Data
#         self.player1_positions = []
#         self.player2_positions = []
#         self.ball_positions = []

#         self.frame_count = 0
#         self.fps = 30
#         self.width = 0
#         self.height = 0

#         self.ts = datetime.now().strftime("%Y%m%d_%H%M%S")

#     # ─────────────────────────────
#     # MAIN PIPELINE
#     # ─────────────────────────────

#     def run(self):

#         self.log("📹 Opening video...")

#         cap = cv2.VideoCapture(self.video_path)

#         if not cap.isOpened():
#             raise IOError("Cannot open video")

#         self.fps = cap.get(cv2.CAP_PROP_FPS) or 30

#         self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#         self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

#         max_frames = self.options.get("max_frames", 500)

#         # Save processed video
#         video_writer = None

#         if self.options.get("save_video"):

#             out_path = os.path.join(
#                 self.output_dir,
#                 f"processed_{self.ts}.avi"
#             )

#             fourcc = cv2.VideoWriter_fourcc(*"XVID")

#             video_writer = cv2.VideoWriter(
#                 out_path,
#                 fourcc,
#                 self.fps,
#                 (self.width, self.height)
#             )

#             self.log(f"🎬 Saving processed video: {out_path}")

#         processed = 0

#         self.log("🚀 Starting analysis...")

#         while processed < max_frames:

#             if self.should_stop():
#                 self.log("⏹️ Stopped by user")
#                 break

#             ret, frame = cap.read()

#             if not ret:
#                 break

#             annotated = self._process_frame(frame)

#             if video_writer:
#                 video_writer.write(annotated)

#             processed += 1
#             self.frame_count = processed

#             # Progress update
#             if processed % 30 == 0:
#                 progress = (processed / max_frames) * 70
#                 self.set_progress(progress)

#                 self.log(
#                     f"⏱ Processed {processed}/{max_frames} frames"
#                 )

#         cap.release()

#         if video_writer:
#             video_writer.release()

#         self.log("✅ Frame processing complete")

#         # Generate Outputs
#         if self.options.get("heatmap"):
#             self._generate_heatmaps()

#         if self.options.get("trajectory"):
#             self._generate_trajectories()

#         if self.options.get("analysis"):
#             self._generate_analysis_report()

#         self._save_raw_data()

#         self.set_progress(100)

#         self.log("✅ All outputs generated successfully")

#     # ─────────────────────────────
#     # FRAME PROCESSING
#     # ─────────────────────────────

#     def _process_frame(self, frame):

#         annotated = frame.copy()

#         # YOLO Detection
#         results = self.model(frame, verbose=False)[0]

#         detections = []

#         for box in results.boxes:

#             cls = int(box.cls[0])

#             # class 0 = person
#             if cls == 0:

#                 x1, y1, x2, y2 = map(
#                     int,
#                     box.xyxy[0]
#                 )

#                 cx = (x1 + x2) // 2
#                 cy = (y1 + y2) // 2

#                 area = (x2 - x1) * (y2 - y1)

#                 detections.append(
#                     (
#                         cx,
#                         cy,
#                         x1,
#                         y1,
#                         x2,
#                         y2,
#                         area
#                     )
#                 )

#         # Choose biggest 2 players
#         detections.sort(
#             key=lambda d: d[6],
#             reverse=True
#         )

#         detections = detections[:2]

#         # Assign players
#         if len(detections) == 2:

#             p = sorted(
#                 detections,
#                 key=lambda d: d[1]
#             )

#             # top player
#             self.player2_positions.append(
#                 (p[0][0], p[0][1])
#             )

#             # bottom player
#             self.player1_positions.append(
#                 (p[1][0], p[1][1])
#             )

#             for i, det in enumerate(p):

#                 cx, cy, x1, y1, x2, y2, _ = det

#                 color = (
#                     (0, 255, 0)
#                     if i == 1
#                     else (255, 0, 0)
#                 )

#                 label = (
#                     "P1"
#                     if i == 1
#                     else "P2"
#                 )

#                 cv2.rectangle(
#                     annotated,
#                     (x1, y1),
#                     (x2, y2),
#                     color,
#                     2
#                 )

#                 cv2.putText(
#                     annotated,
#                     label,
#                     (x1, y1 - 5),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6,
#                     color,
#                     2
#                 )

#         # Frame overlay
#         cv2.putText(
#             annotated,
#             f"Frame: {self.frame_count}",
#             (10, 30),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.7,
#             (255, 255, 255),
#             2
#         )

#         return annotated

#     # ─────────────────────────────
#     # HEATMAPS
#     # ─────────────────────────────

#     def _generate_heatmaps(self):

#         self.log("🔥 Generating heatmaps...")

#         for name, positions in [
#             ("P1", self.player1_positions),
#             ("P2", self.player2_positions)
#         ]:

#             if not positions:
#                 continue

#             heatmap = np.zeros(
#                 (self.height, self.width)
#             )

#             for x, y in positions:

#                 if (
#                     0 <= x < self.width
#                     and
#                     0 <= y < self.height
#                 ):
#                     heatmap[y, x] += 1

#             heatmap = cv2.GaussianBlur(
#                 heatmap,
#                 (61, 61),
#                 0
#             )

#             if heatmap.max() > 0:
#                 heatmap /= heatmap.max()

#             plt.figure(figsize=(8, 6))

#             cmap = LinearSegmentedColormap.from_list(
#                 "heat",
#                 [
#                     "black",
#                     "blue",
#                     "green",
#                     "yellow",
#                     "red"
#                 ]
#             )

#             plt.imshow(heatmap, cmap=cmap)

#             plt.title(f"Heatmap {name}")

#             path = os.path.join(
#                 self.output_dir,
#                 f"heatmap_{name}_{self.ts}.png"
#             )

#             plt.savefig(path)
#             plt.close()

#             self.log(f"✅ Saved heatmap: {path}")

#     # ─────────────────────────────
#     # TRAJECTORIES
#     # ─────────────────────────────

#     def _generate_trajectories(self):

#         self.log("📍 Generating trajectories...")

#         plt.figure(figsize=(10, 7))

#         # Player 1
#         if len(self.player1_positions) > 1:

#             xs = [p[0] for p in self.player1_positions]
#             ys = [p[1] for p in self.player1_positions]

#             plt.plot(
#                 xs,
#                 ys,
#                 color="lime",
#                 linewidth=2,
#                 label="Player 1"
#             )

#         # Player 2
#         if len(self.player2_positions) > 1:

#             xs = [p[0] for p in self.player2_positions]
#             ys = [p[1] for p in self.player2_positions]

#             plt.plot(
#                 xs,
#                 ys,
#                 color="red",
#                 linewidth=2,
#                 label="Player 2"
#             )

#         plt.gca().invert_yaxis()

#         plt.title("Player Movement Trajectories")

#         plt.xlabel("X Position")
#         plt.ylabel("Y Position")

#         plt.legend()

#         path = os.path.join(
#             self.output_dir,
#             f"trajectories_{self.ts}.png"
#         )

#         plt.savefig(path)
#         plt.close()

#         self.log(f"✅ Saved trajectories: {path}")

#     # ─────────────────────────────
#     # STATISTICS
#     # ─────────────────────────────

#     def _compute_stats(self):

#         def total_distance(positions):

#             if len(positions) < 2:
#                 return 0

#             distance = 0

#             for i in range(1, len(positions)):

#                 x1, y1 = positions[i - 1]
#                 x2, y2 = positions[i]

#                 distance += np.sqrt(
#                     (x2 - x1) ** 2 +
#                     (y2 - y1) ** 2
#                 )

#             return distance

#         p1_distance = total_distance(
#             self.player1_positions
#         )

#         p2_distance = total_distance(
#             self.player2_positions
#         )

#         return {

#             "player1_distance": round(
#                 p1_distance,
#                 2
#             ),

#             "player2_distance": round(
#                 p2_distance,
#                 2
#             ),

#             "frames_processed": self.frame_count,

#             "ball_detections": len(
#                 self.ball_positions
#             )
#         }

#     # ─────────────────────────────
#     # ANALYSIS REPORT
#     # ─────────────────────────────

#     def _generate_analysis_report(self):

#         self.log("📊 Generating analysis report...")

#         stats = self._compute_stats()

#         report_path = os.path.join(
#             self.output_dir,
#             f"analysis_{self.ts}.json"
#         )

#         with open(report_path, "w") as f:

#             json.dump(
#                 stats,
#                 f,
#                 indent=4
#             )

#         self.log(
#             f"✅ Saved analysis report: {report_path}"
#         )

#     # ─────────────────────────────
#     # SAVE RAW DATA
#     # ─────────────────────────────

#     def _save_raw_data(self):

#         data = {

#             "player1_positions":
#                 self.player1_positions,

#             "player2_positions":
#                 self.player2_positions,

#             "ball_positions":
#                 self.ball_positions
#         }

#         path = os.path.join(
#             self.output_dir,
#             f"raw_data_{self.ts}.json"
#         )

#         with open(path, "w") as f:
#             json.dump(data, f)

#         self.log(
#             f"✅ Saved raw tracking data: {path}"
#         )







# """
# Analyzer Module - Core AI Pipeline (YOLO Version) - TRACKING + REAL METRICS
# AIE 501 - Sports Analytics using AI (Tennis)
# Author: Walaa Soudy
# Instructor: Dr. Ahmed Magdy
# Zewail City of Science and Technology
# """
# import os
# os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '0'

# import torch
# try:
#     from ultralytics.nn.tasks import DetectionModel
#     torch.serialization.add_safe_globals([DetectionModel])
# except:
#     pass
# import cv2
# import numpy as np
# import os
# import json
# from datetime import datetime
# from collections import defaultdict, deque

# from ultralytics import YOLO

# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# from matplotlib.colors import LinearSegmentedColormap


# class SportsAnalyzer:

#     # COCO Class IDs
#     CLASS_PERSON = 0
#     CLASS_SPORTS_BALL = 32
    
#     # Configuration
#     CONFIDENCE_THRESHOLD = 0.5
#     BALL_CONFIDENCE_THRESHOLD = 0.3
#     MAX_PLAYERS = 2
#     HEATMAP_BLUR_KERNEL = 61
#     TRAJECTORY_WINDOW = 50
    
#     # 🆕 REAL-WORLD CALIBRATION (معايرة البكسل إلى متر)
#     # افتراضي: 1 متر ≈ 50 بكسل (لكاميرا متوسطة البعد عن ملعب تنس)
#     # ⚠️ يجب ضبط هذه القيمة حسب فيديو المستخدم
#     PIXELS_PER_METER = 50.0  # ← عدّل هذه القيمة حسب معايرة الفيديو الخاص بك

#     def __init__(
#         self,
#         video_path,
#         output_dir,
#         options,
#         log_callback=None,
#         progress_callback=None,
#         stop_flag=None,
#         pixels_per_meter=None  # 🆕 معلمة اختيارية للمعايرة
#     ):
#         self.video_path = video_path
#         self.output_dir = output_dir
#         self.options = options
        
#         # 🆕 تحديث معامل المعايرة إذا تم تمريره
#         if pixels_per_meter is not None and pixels_per_meter > 0:
#             self.PIXELS_PER_METER = pixels_per_meter
#             self.log(f"📏 Using calibration: 1 meter = {pixels_per_meter:.1f} pixels")

#         self.log = log_callback or print
#         self.set_progress = progress_callback or (lambda v: None)
#         self.should_stop = stop_flag or (lambda: False)

#         os.makedirs(self.output_dir, exist_ok=True)

#         # YOLO Model
#         try:
#             self.model = YOLO("yolov8n.pt")
#             self.log("✅ YOLO model loaded successfully")
#         except Exception as e:
#             self.log(f"❌ Failed to load YOLO model: {e}")
#             raise

#         # 🆕 Tracking Data with Persistent IDs (using dict keyed by track_id)
#         self.player_tracks = {}  # {track_id: {'positions': [], 'label': 'P1/P2', 'color': ...}}
#         self.ball_positions = []
        
#         # Zone & speed analysis per track
#         self.track_zone_stats = defaultdict(lambda: {"baseline": 0, "net": 0, "mid": 0})
#         self.track_speeds = defaultdict(list)
        
#         # For assigning stable labels (P1/P2) based on initial position
#         self.label_assignment_done = False
#         self.initial_player_positions = {}  # {track_id: (cx, cy)}

#         self.frame_count = 0
#         self.fps = 30
#         self.width = 0
#         self.height = 0
#         self.ts = datetime.now().strftime("%Y%m%d_%H%M%S")
#         self.court_roi = None

#     # ─────────────────────────────
#     # MAIN PIPELINE
#     # ─────────────────────────────

#     def run(self):
#         self.log("📹 Opening video...")
#         cap = cv2.VideoCapture(self.video_path)

#         if not cap.isOpened():
#             raise IOError(f"Cannot open video: {self.video_path}")

#         self.fps = cap.get(cv2.CAP_PROP_FPS) or 30
#         self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#         self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#         self.log(f"📐 Video: {self.width}x{self.height} @ {self.fps} FPS")
#         self.log(f"📏 Calibration: 1 meter ≈ {self.PIXELS_PER_METER:.1f} pixels")

#         max_frames = self.options.get("max_frames", 500)
#         video_writer = None

#         if self.options.get("save_video"):
#             out_path = os.path.join(self.output_dir, f"processed_{self.ts}.avi")
#             fourcc = cv2.VideoWriter_fourcc(*"XVID")
#             video_writer = cv2.VideoWriter(out_path, fourcc, self.fps, (self.width, self.height))
#             self.log(f"🎬 Saving processed video: {out_path}")

#         processed = 0
#         self.log("🚀 Starting analysis with REAL TRACKING...")

#         while processed < max_frames:
#             if self.should_stop():
#                 self.log("⏹️ Stopped by user")
#                 break

#             ret, frame = cap.read()
#             if not ret:
#                 break

#             # 🆕 استخدام model.track() بدلاً من model() للتتبع المستمر
#             annotated = self._process_frame_with_tracking(frame)

#             if video_writer:
#                 video_writer.write(annotated)

#             processed += 1
#             self.frame_count = processed

#             if processed % 30 == 0:
#                 progress = (processed / max_frames) * 70
#                 self.set_progress(progress)
#                 self.log(f"⏱ Processed {processed}/{max_frames} frames")

#         cap.release()
#         if video_writer:
#             video_writer.release()

#         self.log("✅ Frame processing complete")

#         # Generate Outputs
#         if self.options.get("heatmap"):
#             self._generate_heatmaps()
#         if self.options.get("trajectory"):
#             self._generate_trajectories()
#         if self.options.get("analysis"):
#             self._generate_analysis_report()
#         if self.options.get("ball"):
#             self._generate_ball_trajectory()

#         self._save_raw_data()
#         self.set_progress(100)
#         self.log("✅ All outputs generated successfully")

#     # ─────────────────────────────
#     # 🆕 FRAME PROCESSING WITH REAL TRACKING
#     # ─────────────────────────────

#     def _process_frame_with_tracking(self, frame):
#         """Uses YOLOv8 built-in tracker (ByteTrack) for persistent IDs"""
#         annotated = frame.copy()
        
#         # 🆕 استخدام track() مع persist=True للحفاظ على نفس الـ IDs عبر الإطارات
#         # tracker="bytetrack.yaml" أو "botsort.yaml" - ByteTrack هو الافتراضي
#         results = self.model.track(frame, persist=True, verbose=False, conf=self.CONFIDENCE_THRESHOLD)[0]

#         ball_detected = None

#         # Process tracked objects
#         if results.boxes.id is not None:
#             track_ids = results.boxes.id.int().cpu().tolist()
#             classes = results.boxes.cls.int().cpu().tolist()
#             confs = results.boxes.conf.cpu().tolist()
#             boxes = results.boxes.xyxy.int().cpu().tolist()

#             for i, track_id in enumerate(track_ids):
#                 cls = classes[i]
#                 conf = confs[i]
#                 x1, y1, x2, y2 = boxes[i]
#                 cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

#                 # ── Ball Detection ──
#                 if cls == self.CLASS_SPORTS_BALL and conf >= self.BALL_CONFIDENCE_THRESHOLD:
#                     ball_detected = {'cx': cx, 'cy': cy, 'conf': conf}
#                     continue

#                 # ── Player Tracking ──
#                 if cls == self.CLASS_PERSON:
#                     self._update_player_track(track_id, cx, cy, x1, y1, x2, y2, annotated)

#         # ── Ball Visualization ──
#         if ball_detected:
#             bx, by = ball_detected['cx'], ball_detected['cy']
#             self.ball_positions.append((bx, by))
#             cv2.circle(annotated, (bx, by), 12, (0, 0, 255), -1)
#             cv2.circle(annotated, (bx, by), 15, (0, 0, 255), 2)
#             cv2.putText(annotated, "🎾", (bx-10, by-15), 
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

#         # ── Frame Info ──
#         cv2.putText(annotated, f"Frame: {self.frame_count}", (10, 30),
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
#         cv2.putText(annotated, f"Tracks: {len(self.player_tracks)}", (10, 60),
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

#         return annotated

#     def _update_player_track(self, track_id, cx, cy, x1, y1, x2, y2, annotated_frame):
#         """Update or create a player track with persistent ID"""
        
#         # 🆕 Assign stable label (P1/P2) on first appearance based on initial Y position
#         if track_id not in self.player_tracks:
#             self.initial_player_positions[track_id] = (cx, cy)
            
#             # Wait until we have 2 players to assign labels
#             if len(self.initial_player_positions) >= 2 and not self.label_assignment_done:
#                 self._assign_stable_labels()
            
#             # Temporary label until assignment is done
#             temp_label = f"T{track_id}"
#             temp_color = (128, 128, 255)  # Light blue for unassigned
            
#             self.player_tracks[track_id] = {
#                 'positions': [],
#                 'label': temp_label,
#                 'color': temp_color,
#                 'first_seen': self.frame_count
#             }
        
#         track = self.player_tracks[track_id]
#         track['positions'].append((cx, cy))
        
#         # Calculate speed in pixels/frame
#         if len(track['positions']) >= 2:
#             prev_x, prev_y = track['positions'][-2]
#             speed_pixels = np.sqrt((cx - prev_x)**2 + (cy - prev_y)**2)
#             self.track_speeds[track_id].append(speed_pixels)
        
#         # Zone analysis
#         self._update_zone_stats(track_id, cy)
        
#         # Draw with assigned label and color
#         label = track['label']
#         color = track['color']
        
#         cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
#         cv2.putText(annotated_frame, f"{label}#{track_id}", (x1, y1 - 5),
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
#         cv2.circle(annotated_frame, (cx, cy), 4, color, -1)
        
#         # Draw trail for last N positions
#         if len(track['positions']) > 5:
#             for i in range(max(0, len(track['positions'])-10), len(track['positions'])-1):
#                 p1 = track['positions'][i]
#                 p2 = track['positions'][i+1]
#                 alpha = (i - (len(track['positions'])-10)) / 10
#                 trail_color = tuple(int(c * alpha) for c in color)
#                 cv2.line(annotated_frame, p1, p2, trail_color, 1)

#     def _assign_stable_labels(self):
#         """Assign P1/P2 labels based on initial vertical positions (only once)"""
#         if len(self.initial_player_positions) < 2:
#             return
            
#         # Sort by initial Y position: bottom = P1, top = P2
#         sorted_tracks = sorted(
#             self.initial_player_positions.items(),
#             key=lambda x: x[1][1],  # sort by cy
#             reverse=True  # bottom first
#         )
        
#         # Assign P1 (green) to bottom, P2 (red) to top
#         assignments = [
#             (sorted_tracks[0][0], 'P1', (0, 255, 0)),   # bottom → P1
#             (sorted_tracks[1][0], 'P2', (255, 0, 0)),   # top → P2
#         ]
        
#         for track_id, label, color in assignments:
#             if track_id in self.player_tracks:
#                 self.player_tracks[track_id]['label'] = label
#                 self.player_tracks[track_id]['color'] = color
        
#         self.label_assignment_done = True
#         self.log(f"✅ Labels assigned: P1={assignments[0][0]}, P2={assignments[1][0]}")

#     def _update_zone_stats(self, track_id, cy):
#         """Update zone statistics for a player"""
#         if cy < self.height * 0.33:
#             self.track_zone_stats[track_id]['net'] += 1
#         elif cy > self.height * 0.66:
#             self.track_zone_stats[track_id]['baseline'] += 1
#         else:
#             self.track_zone_stats[track_id]['mid'] += 1

#     # ─────────────────────────────
#     # HELPER: Convert pixels to real-world units
#     # ─────────────────────────────

#     def _pixels_to_meters(self, pixels):
#         """Convert pixel distance to meters using calibration"""
#         return pixels / self.PIXELS_PER_METER

#     def _get_track_positions_by_label(self, label):
#         """Get all positions for tracks with a specific label (P1 or P2)"""
#         positions = []
#         for track_id, track in self.player_tracks.items():
#             if track['label'] == label:
#                 positions.extend(track['positions'])
#         return positions

#     def _get_track_speeds_by_label(self, label):
#         """Get all speed values (in m/s) for tracks with a specific label"""
#         speeds_mps = []
#         for track_id, track in self.player_tracks.items():
#             if track['label'] == label and track_id in self.track_speeds:
#                 # Convert each speed from pixels/frame to meters/second
#                 for speed_px_frame in self.track_speeds[track_id]:
#                     speed_mps = (speed_px_frame / self.PIXELS_PER_METER) * self.fps
#                     speeds_mps.append(speed_mps)
#         return speeds_mps

#     # ─────────────────────────────
#     # HEATMAPS (unchanged, but now with real tracking data)
#     # ─────────────────────────────

#     def _generate_heatmaps(self):
#         self.log("🔥 Generating heatmaps...")

#         for label in ["P1", "P2"]:
#             positions = self._get_track_positions_by_label(label)
#             if not positions:
#                 continue

#             heatmap = np.zeros((self.height, self.width), dtype=np.float32)
#             for x, y in positions:
#                 if 0 <= x < self.width and 0 <= y < self.height:
#                     heatmap[y, x] += 1

#             heatmap = cv2.GaussianBlur(heatmap, (self.HEATMAP_BLUR_KERNEL, self.HEATMAP_BLUR_KERNEL), 0)
#             if heatmap.max() > 0:
#                 heatmap /= heatmap.max()

#             plt.figure(figsize=(8, 6))
#             cmap = LinearSegmentedColormap.from_list("heat", ["black", "blue", "green", "yellow", "red"])
#             plt.imshow(heatmap, cmap=cmap, alpha=0.8)
#             plt.title(f"Heatmap - {label}", fontsize=14, fontweight='bold')
#             plt.axis('off')
#             cbar = plt.colorbar(fraction=0.046, pad=0.04)
#             cbar.set_label('Activity Density', rotation=270, labelpad=15)

#             path = os.path.join(self.output_dir, f"heatmap_{label}_{self.ts}.png")
#             plt.savefig(path, dpi=150, bbox_inches='tight')
#             plt.close()
#             self.log(f"✅ Saved heatmap: {path}")

#     # ─────────────────────────────
#     # TRAJECTORIES (with real tracking)
#     # ─────────────────────────────

#     def _generate_trajectories(self):
#         self.log("📍 Generating trajectories...")
#         plt.figure(figsize=(12, 8))

#         for label, color, marker in [("P1", "#00ff00", 'o'), ("P2", "#ff0000", 's')]:
#             positions = self._get_track_positions_by_label(label)
#             if len(positions) > 1:
#                 xs = [p[0] for p in positions]
#                 ys = [p[1] for p in positions]
#                 plt.plot(xs, ys, color=color, linewidth=2.5, label=f"{label}", 
#                         marker=marker, markersize=2, markevery=10)

#         plt.gca().invert_yaxis()
#         plt.title("🎾 Player Movement Trajectories (Real Tracking)", fontsize=16, fontweight='bold', pad=20)
#         plt.xlabel("X Position (pixels)", fontsize=11)
#         plt.ylabel("Y Position (pixels)", fontsize=11)
#         plt.legend(fontsize=10, loc='upper right')
#         plt.grid(True, alpha=0.3, linestyle='--')
#         plt.tight_layout()

#         path = os.path.join(self.output_dir, f"trajectories_{self.ts}.png")
#         plt.savefig(path, dpi=150, bbox_inches='tight')
#         plt.close()
#         self.log(f"✅ Saved trajectories: {path}")

#     # ─────────────────────────────
#     # BALL TRAJECTORY
#     # ─────────────────────────────

#     def _generate_ball_trajectory(self):
#         if not self.ball_positions:
#             self.log("⚠️ No ball detections to plot")
#             return
#         self.log("🎾 Generating ball trajectory...")
#         plt.figure(figsize=(12, 8))
        
#         xs = [p[0] for p in self.ball_positions]
#         ys = [p[1] for p in self.ball_positions]
        
#         plt.scatter(xs, ys, c=range(len(xs)), cmap='viridis', 
#                    s=30, alpha=0.7, edgecolors='white', linewidth=0.5)
#         if len(xs) > 1:
#             plt.plot(xs, ys, color='orange', linewidth=1, alpha=0.5)
        
#         plt.gca().invert_yaxis()
#         plt.title("🎾 Ball Trajectory Over Time", fontsize=16, fontweight='bold', pad=20)
#         plt.xlabel("X Position (pixels)", fontsize=11)
#         plt.ylabel("Y Position (pixels)", fontsize=11)
#         plt.colorbar(label='Frame Index')
#         plt.grid(True, alpha=0.3, linestyle='--')
#         plt.tight_layout()

#         path = os.path.join(self.output_dir, f"ball_trajectory_{self.ts}.png")
#         plt.savefig(path, dpi=150, bbox_inches='tight')
#         plt.close()
#         self.log(f"✅ Saved ball trajectory: {path}")

#     # ─────────────────────────────
#     # 🆕 ENHANCED STATISTICS WITH REAL-WORLD UNITS
#     # ─────────────────────────────

#     def _compute_stats(self):
#         def total_distance_meters(positions):
#             if len(positions) < 2:
#                 return 0.0
#             total_px = sum(
#                 np.sqrt((positions[i][0] - positions[i-1][0])**2 + 
#                        (positions[i][1] - positions[i-1][1])**2)
#                 for i in range(1, len(positions))
#             )
#             return self._pixels_to_meters(total_px)
        
#         def avg_speed_mps(speeds_list):
#             if not speeds_list:
#                 return 0.0
#             # speeds_list is in pixels/frame → convert to m/s
#             speeds_mps = [(s / self.PIXELS_PER_METER) * self.fps for s in speeds_list]
#             return np.mean(speeds_mps)
        
#         def zone_percentage(zone_stats):
#             total = sum(zone_stats.values())
#             if total == 0:
#                 return {"baseline": 0, "net": 0, "mid": 0}
#             return {k: round(v/total * 100, 1) for k, v in zone_stats.items()}

#         # Get data per label
#         p1_positions = self._get_track_positions_by_label("P1")
#         p2_positions = self._get_track_positions_by_label("P2")
#         p1_speeds = self._get_track_speeds_by_label("P1")
#         p2_speeds = self._get_track_speeds_by_label("P2")
        
#         p1_dist_m = total_distance_meters(p1_positions)
#         p2_dist_m = total_distance_meters(p2_positions)
        
#         duration_sec = self.frame_count / self.fps if self.fps > 0 else 0
        
#         # Aggregate zone stats per label
#         p1_zones = {"baseline": 0, "net": 0, "mid": 0}
#         p2_zones = {"baseline": 0, "net": 0, "mid": 0}
#         for track_id, track in self.player_tracks.items():
#             if track['label'] == 'P1':
#                 for k in p1_zones:
#                     p1_zones[k] += self.track_zone_stats[track_id][k]
#             elif track['label'] == 'P2':
#                 for k in p2_zones:
#                     p2_zones[k] += self.track_zone_stats[track_id][k]

#         return {
#             # 🆕 Real-world metrics (METERS)
#             "player1_total_distance_meters": round(p1_dist_m, 2),
#             "player2_total_distance_meters": round(p2_dist_m, 2),
#             "player1_avg_speed_meters_per_sec": round(avg_speed_mps(p1_speeds), 2),
#             "player2_avg_speed_meters_per_sec": round(avg_speed_mps(p2_speeds), 2),
            
#             # Pixel metrics (for reference)
#             "player1_total_distance_pixels": round(sum(
#                 np.sqrt((p1_positions[i][0] - p1_positions[i-1][0])**2 + 
#                        (p1_positions[i][1] - p1_positions[i-1][1])**2)
#                 for i in range(1, len(p1_positions))
#             ), 2) if len(p1_positions) >= 2 else 0,
            
#             # Tactical insights
#             "player1_zone_distribution_%": zone_percentage(p1_zones),
#             "player2_zone_distribution_%": zone_percentage(p2_zones),
            
#             # Match context
#             "frames_processed": self.frame_count,
#             "video_duration_seconds": round(duration_sec, 2),
#             "fps": self.fps,
#             "ball_detections_count": len(self.ball_positions),
#             "calibration_pixels_per_meter": self.PIXELS_PER_METER,
            
#             # Tactical interpretation
#             "player1_style": self._interpret_style(p1_zones),
#             "player2_style": self._interpret_style(p2_zones),
#         }
    
#     def _interpret_style(self, zone_stats):
#         total = sum(zone_stats.values())
#         if total == 0:
#             return "unknown"
#         net_ratio = zone_stats['net'] / total
#         baseline_ratio = zone_stats['baseline'] / total
#         if net_ratio > 0.4:
#             return "aggressive (net-rushing)"
#         elif baseline_ratio > 0.5:
#             return "defensive (baseline)"
#         else:
#             return "balanced/all-court"

#     # ─────────────────────────────
#     # ANALYSIS REPORT (with real units)
#     # ─────────────────────────────

#     def _generate_analysis_report(self):
#         self.log("📊 Generating analysis report...")
#         stats = self._compute_stats()

#         report = {
#             "metadata": {
#                 "video_file": os.path.basename(self.video_path),
#                 "analysis_timestamp": self.ts,
#                 "model": "YOLOv8n + ByteTrack",
#                 "sport": "Tennis",
#                 "calibration": {"pixels_per_meter": self.PIXELS_PER_METER}
#             },
#             "performance_metrics": stats,
#             "tactical_summary": {
#                 "player1": {
#                     "style": stats["player1_style"],
#                     "dominant_zone": max(stats["player1_zone_distribution_%"], 
#                                        key=stats["player1_zone_distribution_%"].get),
#                     "total_distance_m": stats["player1_total_distance_meters"],
#                     "avg_speed_mps": stats["player1_avg_speed_meters_per_sec"]
#                 },
#                 "player2": {
#                     "style": stats["player2_style"],
#                     "dominant_zone": max(stats["player2_zone_distribution_%"], 
#                                        key=stats["player2_zone_distribution_%"].get),
#                     "total_distance_m": stats["player2_total_distance_meters"],
#                     "avg_speed_mps": stats["player2_avg_speed_meters_per_sec"]
#                 }
#             }
#         }

#         report_path = os.path.join(self.output_dir, f"analysis_{self.ts}.json")
#         with open(report_path, "w", encoding='utf-8') as f:
#             json.dump(report, f, indent=4, ensure_ascii=False)
#         self.log(f"✅ Saved analysis report: {report_path}")
        
#         # Human-readable summary with REAL UNITS
#         summary_path = os.path.join(self.output_dir, f"summary_{self.ts}.txt")
#         with open(summary_path, "w", encoding='utf-8') as f:
#             f.write("🎾 TENNIS MATCH ANALYSIS SUMMARY (REAL-WORLD METRICS)\n")
#             f.write("=" * 60 + "\n\n")
#             f.write(f"Video: {os.path.basename(self.video_path)}\n")
#             f.write(f"Duration: {stats['video_duration_seconds']:.1f} seconds\n")
#             f.write(f"Calibration: 1 meter = {self.PIXELS_PER_METER:.1f} pixels\n\n")
            
#             f.write("📊 PLAYER METRICS (METERS & M/S)\n")
#             f.write("-" * 40 + "\n")
#             f.write(f"Player 1:\n")
#             f.write(f"  • Distance: {stats['player1_total_distance_meters']:.2f} meters\n")
#             f.write(f"  • Avg Speed: {stats['player1_avg_speed_meters_per_sec']:.2f} m/s\n")
#             f.write(f"  • Style: {stats['player1_style']}\n")
#             f.write(f"  • Zone: {stats['player1_zone_distribution_%']}\n\n")
            
#             f.write(f"Player 2:\n")
#             f.write(f"  • Distance: {stats['player2_total_distance_meters']:.2f} meters\n")
#             f.write(f"  • Avg Speed: {stats['player2_avg_speed_meters_per_sec']:.2f} m/s\n")
#             f.write(f"  • Style: {stats['player2_style']}\n")
#             f.write(f"  • Zone: {stats['player2_zone_distribution_%']}\n\n")
            
#             f.write(f"🎾 Ball Detections: {stats['ball_detections_count']}\n")
#             f.write(f"\n💡 Note: Professional tennis players average 3-5 m/s during rallies.\n")

#         self.log(f"✅ Saved text summary: {summary_path}")

#     # ─────────────────────────────
#     # SAVE RAW DATA
#     # ─────────────────────────────

#     def _save_raw_data(self):
#         # Convert player_tracks to serializable format
#         tracks_serializable = {}
#         for tid, track in self.player_tracks.items():
#             tracks_serializable[str(tid)] = {
#                 'label': track['label'],
#                 'color': track['color'],
#                 'positions': track['positions'],
#                 'first_seen': track['first_seen']
#             }
        
#         data = {
#             "metadata": {
#                 "video": self.video_path,
#                 "dimensions": [self.width, self.height],
#                 "fps": self.fps,
#                 "frames_processed": self.frame_count,
#                 "timestamp": self.ts,
#                 "calibration_pixels_per_meter": self.PIXELS_PER_METER
#             },
#             "player_tracks": tracks_serializable,
#             "ball_positions": self.ball_positions,
#             "zone_stats": {str(k): dict(v) for k, v in self.track_zone_stats.items()},
#             "speeds_pixels_per_frame": {str(k): v for k, v in self.track_speeds.items()}
#         }

#         path = os.path.join(self.output_dir, f"raw_data_{self.ts}.json")
#         with open(path, "w", encoding='utf-8') as f:
#             json.dump(data, f, indent=4, ensure_ascii=False)
#         self.log(f"✅ Saved raw tracking  {path}")
# """
# Analyzer Module - Core AI Pipeline (YOLO Version) - ENHANCED
# AIE 501 - Sports Analytics using AI (Tennis)
# Author: Walaa Soudy
# Instructor: Dr. Ahmed Magdy
# Zewail City of Science and Technology
# """

# import cv2
# import numpy as np
# import os
# import json
# from datetime import datetime
# from collections import deque

# from ultralytics import YOLO

# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# from matplotlib.colors import LinearSegmentedColormap


# class SportsAnalyzer:

#     # COCO Class IDs we care about
#     CLASS_PERSON = 0
#     CLASS_SPORTS_BALL = 32
    
#     # Configuration
#     CONFIDENCE_THRESHOLD = 0.5
#     BALL_CONFIDENCE_THRESHOLD = 0.3
#     MAX_PLAYERS = 2
#     HEATMAP_BLUR_KERNEL = 61
#     TRAJECTORY_WINDOW = 50  # For smoothing

#     def __init__(
#         self,
#         video_path,
#         output_dir,
#         options,
#         log_callback=None,
#         progress_callback=None,
#         stop_flag=None
#     ):
#         self.video_path = video_path
#         self.output_dir = output_dir
#         self.options = options

#         self.log = log_callback or print
#         self.set_progress = progress_callback or (lambda v: None)
#         self.should_stop = stop_flag or (lambda: False)

#         os.makedirs(self.output_dir, exist_ok=True)

#         # YOLO Model - with error handling
#         try:
#             self.model = YOLO("yolov8n.pt")
#             self.log("✅ YOLO model loaded successfully")
#         except Exception as e:
#             self.log(f"❌ Failed to load YOLO model: {e}")
#             raise

#         # Tracking Data - using deque for efficient appending
#         self.player1_positions = []
#         self.player2_positions = []
#         self.ball_positions = []
        
#         # Enhanced tracking: store trajectory windows for smoothing
#         self.p1_trajectory_window = deque(maxlen=self.TRAJECTORY_WINDOW)
#         self.p2_trajectory_window = deque(maxlen=self.TRAJECTORY_WINDOW)
        
#         # Court analysis data
#         self.p1_zone_stats = {"baseline": 0, "net": 0, "mid": 0}
#         self.p2_zone_stats = {"baseline": 0, "net": 0, "mid": 0}
#         self.p1_speeds = []
#         self.p2_speeds = []

#         self.frame_count = 0
#         self.fps = 30
#         self.width = 0
#         self.height = 0
#         self.ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        
#         # Court ROI (can be calibrated per video)
#         self.court_roi = None

#     # ─────────────────────────────
#     # MAIN PIPELINE
#     # ─────────────────────────────

#     def run(self):
#         self.log("📹 Opening video...")

#         cap = cv2.VideoCapture(self.video_path)

#         if not cap.isOpened():
#             raise IOError(f"Cannot open video: {self.video_path}")

#         self.fps = cap.get(cv2.CAP_PROP_FPS) or 30
#         self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#         self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
#         self.log(f"📐 Video: {self.width}x{self.height} @ {self.fps} FPS")

#         max_frames = self.options.get("max_frames", 500)
#         video_writer = None

#         if self.options.get("save_video"):
#             out_path = os.path.join(
#                 self.output_dir,
#                 f"processed_{self.ts}.avi"
#             )
#             fourcc = cv2.VideoWriter_fourcc(*"XVID")
#             video_writer = cv2.VideoWriter(
#                 out_path, fourcc, self.fps, (self.width, self.height)
#             )
#             self.log(f"🎬 Saving processed video: {out_path}")

#         processed = 0
#         self.log("🚀 Starting analysis...")

#         while processed < max_frames:
#             if self.should_stop():
#                 self.log("⏹️ Stopped by user")
#                 break

#             ret, frame = cap.read()
#             if not ret:
#                 break

#             annotated = self._process_frame(frame)

#             if video_writer:
#                 video_writer.write(annotated)

#             processed += 1
#             self.frame_count = processed

#             # Progress update
#             if processed % 30 == 0:
#                 progress = (processed / max_frames) * 70
#                 self.set_progress(progress)
#                 self.log(f"⏱ Processed {processed}/{max_frames} frames")

#         cap.release()
#         if video_writer:
#             video_writer.release()

#         self.log("✅ Frame processing complete")

#         # Generate Outputs
#         if self.options.get("heatmap"):
#             self._generate_heatmaps()
#         if self.options.get("trajectory"):
#             self._generate_trajectories()
#         if self.options.get("analysis"):
#             self._generate_analysis_report()
#         if self.options.get("ball"):
#             self._generate_ball_trajectory()

#         self._save_raw_data()
#         self.set_progress(100)
#         self.log("✅ All outputs generated successfully")

#     # ─────────────────────────────
#     # FRAME PROCESSING (ENHANCED)
#     # ─────────────────────────────

#     def _process_frame(self, frame):
#         annotated = frame.copy()
#         results = self.model(frame, verbose=False)[0]

#         player_detections = []
#         ball_detected = None

#         for box in results.boxes:
#             cls = int(box.cls[0])
#             conf = float(box.conf[0])
            
#             # ── Player Detection ──
#             if cls == self.CLASS_PERSON and conf >= self.CONFIDENCE_THRESHOLD:
#                 x1, y1, x2, y2 = map(int, box.xyxy[0])
#                 cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
#                 area = (x2 - x1) * (y2 - y1)
                
#                 player_detections.append({
#                     'cx': cx, 'cy': cy,
#                     'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
#                     'area': area, 'conf': conf
#                 })
            
#             # ── Ball Detection (NEW) ──
#             elif cls == self.CLASS_SPORTS_BALL and conf >= self.BALL_CONFIDENCE_THRESHOLD:
#                 x1, y1, x2, y2 = map(int, box.xyxy[0])
#                 cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
#                 ball_detected = {'cx': cx, 'cy': cy, 'conf': conf}

#         # ── Select Top 2 Players by Area ──
#         player_detections.sort(key=lambda d: d['area'], reverse=True)
#         selected_players = player_detections[:self.MAX_PLAYERS]

#         # ── Assign Players with Simple Position-Based Logic ──
#         if len(selected_players) == 2:
#             # Sort by Y position (top/bottom)
#             sorted_players = sorted(selected_players, key=lambda d: d['cy'])
            
#             # P2 = Top player, P1 = Bottom player
#             self._assign_player(sorted_players[0], 'P2', (255, 0, 0), self.player2_positions, self.p2_trajectory_window, self.p2_zone_stats, self.p2_speeds, annotated)
#             self._assign_player(sorted_players[1], 'P1', (0, 255, 0), self.player1_positions, self.p1_trajectory_window, self.p1_zone_stats, self.p1_speeds, annotated)
            
#         elif len(selected_players) == 1:
#             # Handle single player case
#             p = selected_players[0]
#             # Assign to P1 if bottom half, else P2
#             if p['cy'] > self.height // 2:
#                 self._assign_player(p, 'P1', (0, 255, 0), self.player1_positions, self.p1_trajectory_window, self.p1_zone_stats, self.p1_speeds, annotated)
#             else:
#                 self._assign_player(p, 'P2', (255, 0, 0), self.player2_positions, self.p2_trajectory_window, self.p2_zone_stats, self.p2_speeds, annotated)

#         # ── Ball Tracking & Visualization ──
#         if ball_detected:
#             bx, by = ball_detected['cx'], ball_detected['cy']
#             self.ball_positions.append((bx, by))
            
#             # Draw ball with glow effect
#             cv2.circle(annotated, (bx, by), 12, (0, 0, 255), -1)  # Red fill
#             cv2.circle(annotated, (bx, by), 15, (0, 0, 255), 2)   # Red outline
#             cv2.putText(annotated, "🎾", (bx-10, by-15), 
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

#         # ── Frame Info Overlay ──
#         cv2.putText(annotated, f"Frame: {self.frame_count}", (10, 30),
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
#         # Ball counter
#         cv2.putText(annotated, f"Balls: {len(self.ball_positions)}", (10, 60),
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

#         return annotated

#     def _assign_player(self, player_data, label, color, positions_list, 
#                       trajectory_window, zone_stats, speeds_list, annotated_frame):
#         """Helper to assign and track a player with enhanced metrics"""
#         cx, cy = player_data['cx'], player_data['cy']
#         x1, y1, x2, y2 = player_data['x1'], player_data['y1'], player_data['x2'], player_data['y2']
        
#         # Store position
#         positions_list.append((cx, cy))
#         trajectory_window.append((cx, cy))
        
#         # Calculate speed (pixels/frame)
#         if len(trajectory_window) >= 2:
#             prev_x, prev_y = trajectory_window[-2]
#             speed = np.sqrt((cx - prev_x)**2 + (cy - prev_y)**2)
#             speeds_list.append(speed)
        
#         # Zone analysis (simplified: divide court vertically)
#         if cy < self.height * 0.33:
#             zone_stats['net'] += 1
#         elif cy > self.height * 0.66:
#             zone_stats['baseline'] += 1
#         else:
#             zone_stats['mid'] += 1
        
#         # Draw bounding box and label
#         cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
#         cv2.putText(annotated_frame, label, (x1, y1 - 5),
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
#         # Draw center point
#         cv2.circle(annotated_frame, (cx, cy), 4, color, -1)

#     # ─────────────────────────────
#     # HEATMAPS
#     # ─────────────────────────────

#     def _generate_heatmaps(self):
#         self.log("🔥 Generating heatmaps...")

#         for name, positions in [("P1", self.player1_positions), ("P2", self.player2_positions)]:
#             if not positions:
#                 continue

#             heatmap = np.zeros((self.height, self.width), dtype=np.float32)

#             for x, y in positions:
#                 if 0 <= x < self.width and 0 <= y < self.height:
#                     heatmap[y, x] += 1

#             # Gaussian blur for smooth visualization
#             heatmap = cv2.GaussianBlur(heatmap, (self.HEATMAP_BLUR_KERNEL, self.HEATMAP_BLUR_KERNEL), 0)

#             if heatmap.max() > 0:
#                 heatmap /= heatmap.max()

#             plt.figure(figsize=(8, 6))
#             cmap = LinearSegmentedColormap.from_list(
#                 "heat", ["black", "blue", "green", "yellow", "red"]
#             )
#             plt.imshow(heatmap, cmap=cmap, alpha=0.8)
#             plt.title(f"Heatmap - {name}", fontsize=14, fontweight='bold')
#             plt.axis('off')
            
#             # Add colorbar
#             cbar = plt.colorbar(fraction=0.046, pad=0.04)
#             cbar.set_label('Activity Density', rotation=270, labelpad=15)

#             path = os.path.join(self.output_dir, f"heatmap_{name}_{self.ts}.png")
#             plt.savefig(path, dpi=150, bbox_inches='tight')
#             plt.close()
#             self.log(f"✅ Saved heatmap: {path}")

#     # ─────────────────────────────
#     # TRAJECTORIES
#     # ─────────────────────────────

#     def _generate_trajectories(self):
#         self.log("📍 Generating trajectories...")
#         plt.figure(figsize=(12, 8))

#         # Player 1 - Lime Green
#         if len(self.player1_positions) > 1:
#             xs = [p[0] for p in self.player1_positions]
#             ys = [p[1] for p in self.player1_positions]
#             plt.plot(xs, ys, color="#00ff00", linewidth=2.5, label="Player 1 (Bottom)", 
#                     marker='o', markersize=2, markevery=10)

#         # Player 2 - Red
#         if len(self.player2_positions) > 1:
#             xs = [p[0] for p in self.player2_positions]
#             ys = [p[1] for p in self.player2_positions]
#             plt.plot(xs, ys, color="#ff0000", linewidth=2.5, label="Player 2 (Top)",
#                     marker='s', markersize=2, markevery=10)

#         # Invert Y-axis (image coordinates)
#         plt.gca().invert_yaxis()
#         plt.title("🎾 Player Movement Trajectories", fontsize=16, fontweight='bold', pad=20)
#         plt.xlabel("X Position (pixels)", fontsize=11)
#         plt.ylabel("Y Position (pixels)", fontsize=11)
#         plt.legend(fontsize=10, loc='upper right')
#         plt.grid(True, alpha=0.3, linestyle='--')
#         plt.tight_layout()

#         path = os.path.join(self.output_dir, f"trajectories_{self.ts}.png")
#         plt.savefig(path, dpi=150, bbox_inches='tight')
#         plt.close()
#         self.log(f"✅ Saved trajectories: {path}")

#     # ─────────────────────────────
#     # BALL TRAJECTORY (NEW)
#     # ─────────────────────────────

#     def _generate_ball_trajectory(self):
#         if not self.ball_positions:
#             self.log("⚠️ No ball detections to plot")
#             return
            
#         self.log("🎾 Generating ball trajectory...")
#         plt.figure(figsize=(12, 8))
        
#         xs = [p[0] for p in self.ball_positions]
#         ys = [p[1] for p in self.ball_positions]
        
#         # Color gradient based on time
#         plt.scatter(xs, ys, c=range(len(xs)), cmap='viridis', 
#                    s=30, alpha=0.7, edgecolors='white', linewidth=0.5)
        
#         # Connect with line
#         if len(xs) > 1:
#             plt.plot(xs, ys, color='orange', linewidth=1, alpha=0.5)
        
#         plt.gca().invert_yaxis()
#         plt.title("🎾 Ball Trajectory Over Time", fontsize=16, fontweight='bold', pad=20)
#         plt.xlabel("X Position (pixels)", fontsize=11)
#         plt.ylabel("Y Position (pixels)", fontsize=11)
#         plt.colorbar(label='Frame Index')
#         plt.grid(True, alpha=0.3, linestyle='--')
#         plt.tight_layout()

#         path = os.path.join(self.output_dir, f"ball_trajectory_{self.ts}.png")
#         plt.savefig(path, dpi=150, bbox_inches='tight')
#         plt.close()
#         self.log(f"✅ Saved ball trajectory: {path}")

#     # ─────────────────────────────
#     # ENHANCED STATISTICS
#     # ─────────────────────────────

#     def _compute_stats(self):
#         def total_distance(positions):
#             if len(positions) < 2:
#                 return 0
#             return sum(
#                 np.sqrt((positions[i][0] - positions[i-1][0])**2 + 
#                        (positions[i][1] - positions[i-1][1])**2)
#                 for i in range(1, len(positions))
#             )
        
#         def avg_speed(speeds_list, fps):
#             if not speeds_list:
#                 return 0
#             # Convert pixels/frame to pixels/second
#             return np.mean(speeds_list) * fps
        
#         def zone_percentage(zone_stats):
#             total = sum(zone_stats.values())
#             if total == 0:
#                 return {"baseline": 0, "net": 0, "mid": 0}
#             return {k: round(v/total * 100, 1) for k, v in zone_stats.items()}

#         p1_dist = total_distance(self.player1_positions)
#         p2_dist = total_distance(self.player2_positions)
        
#         # Calculate duration in seconds
#         duration_sec = self.frame_count / self.fps if self.fps > 0 else 0

#         return {
#             # Basic metrics
#             "player1_total_distance_pixels": round(p1_dist, 2),
#             "player2_total_distance_pixels": round(p2_dist, 2),
#             "player1_avg_speed_pixels_per_sec": round(
#                 avg_speed(self.p1_speeds, self.fps), 2),
#             "player2_avg_speed_pixels_per_sec": round(
#                 avg_speed(self.p2_speeds, self.fps), 2),
            
#             # Tactical insights
#             "player1_zone_distribution_%": zone_percentage(self.p1_zone_stats),
#             "player2_zone_distribution_%": zone_percentage(self.p2_zone_stats),
            
#             # Match context
#             "frames_processed": self.frame_count,
#             "video_duration_seconds": round(duration_sec, 2),
#             "fps": self.fps,
#             "ball_detections_count": len(self.ball_positions),
            
#             # Simple tactical interpretation
#             "player1_style": self._interpret_style(self.p1_zone_stats),
#             "player2_style": self._interpret_style(self.p2_zone_stats),
#         }
    
#     def _interpret_style(self, zone_stats):
#         """Simple heuristic: baseline = defensive, net = aggressive"""
#         total = sum(zone_stats.values())
#         if total == 0:
#             return "unknown"
        
#         net_ratio = zone_stats['net'] / total
#         baseline_ratio = zone_stats['baseline'] / total
        
#         if net_ratio > 0.4:
#             return "aggressive (net-rushing)"
#         elif baseline_ratio > 0.5:
#             return "defensive (baseline)"
#         else:
#             return "balanced/all-court"

#     # ─────────────────────────────
#     # ANALYSIS REPORT
#     # ─────────────────────────────

#     def _generate_analysis_report(self):
#         self.log("📊 Generating analysis report...")
#         stats = self._compute_stats()

#         report = {
#             "metadata": {
#                 "video_file": os.path.basename(self.video_path),
#                 "analysis_timestamp": self.ts,
#                 "model": "YOLOv8n",
#                 "sport": "Tennis"
#             },
#             "performance_metrics": stats,
#             "tactical_summary": {
#                 "player1": {
#                     "style": stats["player1_style"],
#                     "dominant_zone": max(stats["player1_zone_distribution_%"], 
#                                        key=stats["player1_zone_distribution_%"].get)
#                 },
#                 "player2": {
#                     "style": stats["player2_style"],
#                     "dominant_zone": max(stats["player2_zone_distribution_%"], 
#                                        key=stats["player2_zone_distribution_%"].get)
#                 }
#             }
#         }

#         report_path = os.path.join(self.output_dir, f"analysis_{self.ts}.json")
#         with open(report_path, "w", encoding='utf-8') as f:
#             json.dump(report, f, indent=4, ensure_ascii=False)

#         self.log(f"✅ Saved analysis report: {report_path}")
        
#         # Also save human-readable summary
#         summary_path = os.path.join(self.output_dir, f"summary_{self.ts}.txt")
#         with open(summary_path, "w", encoding='utf-8') as f:
#             f.write("🎾 TENNIS MATCH ANALYSIS SUMMARY\n")
#             f.write("=" * 50 + "\n\n")
#             f.write(f"Video: {os.path.basename(self.video_path)}\n")
#             f.write(f"Duration: {stats['video_duration_seconds']:.1f} seconds\n")
#             f.write(f"Frames Analyzed: {stats['frames_processed']}\n\n")
            
#             f.write("📊 PLAYER METRICS\n")
#             f.write("-" * 30 + "\n")
#             f.write(f"Player 1 (Bottom):\n")
#             f.write(f"  • Distance: {stats['player1_total_distance_pixels']:.0f} pixels\n")
#             f.write(f"  • Avg Speed: {stats['player1_avg_speed_pixels_per_sec']:.1f} px/sec\n")
#             f.write(f"  • Style: {stats['player1_style']}\n")
#             f.write(f"  • Zone: {stats['player1_zone_distribution_%']}\n\n")
            
#             f.write(f"Player 2 (Top):\n")
#             f.write(f"  • Distance: {stats['player2_total_distance_pixels']:.0f} pixels\n")
#             f.write(f"  • Avg Speed: {stats['player2_avg_speed_pixels_per_sec']:.1f} px/sec\n")
#             f.write(f"  • Style: {stats['player2_style']}\n")
#             f.write(f"  • Zone: {stats['player2_zone_distribution_%']}\n\n")
            
#             f.write(f"🎾 Ball Detections: {stats['ball_detections_count']}\n")

#         self.log(f"✅ Saved text summary: {summary_path}")

#     # ─────────────────────────────
#     # SAVE RAW DATA
#     # ─────────────────────────────

#     def _save_raw_data(self):
#         data = {
#             "metadata": {
#                 "video": self.video_path,
#                 "dimensions": [self.width, self.height],
#                 "fps": self.fps,
#                 "frames_processed": self.frame_count,
#                 "timestamp": self.ts
#             },
#             "player1_positions": self.player1_positions,
#             "player2_positions": self.player2_positions,
#             "ball_positions": self.ball_positions,
#             "speeds": {
#                 "player1": self.p1_speeds,
#                 "player2": self.p2_speeds
#             },
#             "zone_stats": {
#                 "player1": self.p1_zone_stats,
#                 "player2": self.p2_zone_stats
#             }
#         }

#         path = os.path.join(self.output_dir, f"raw_data_{self.ts}.json")
#         with open(path, "w", encoding='utf-8') as f:
#             json.dump(data, f, indent=4, ensure_ascii=False)

#         self.log(f"✅ Saved raw tracking data: {path}")

# """
# Analyzer Module - Core AI Pipeline (YOLO Version) - FINAL STABLE VERSION
# AIE 501 - Sports Analytics using AI (Tennis)
# Author: Walaa Soudy (Fixed Encoding Issues)
# """

# import cv2
# import numpy as np
# import os
# import json
# from datetime import datetime
# from collections import deque

# from ultralytics import YOLO

# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# from matplotlib.colors import LinearSegmentedColormap

# class SportsAnalyzer:
#     CLASS_PERSON = 0
#     CLASS_SPORTS_BALL = 32
    
#     CONFIDENCE_THRESHOLD = 0.5
#     BALL_CONFIDENCE_THRESHOLD = 0.25
#     MAX_PLAYERS = 2
#     HEATMAP_BLUR_KERNEL = 61
#     TRAJECTORY_WINDOW = 50

#     def __init__(self, video_path, output_dir, options, log_callback=None, progress_callback=None, stop_flag=None):
#         self.video_path = video_path
#         self.output_dir = output_dir
#         self.options = options
#         self.log = log_callback or print
#         self.set_progress = progress_callback or (lambda v: None)
#         self.should_stop = stop_flag or (lambda: False)

#         os.makedirs(self.output_dir, exist_ok=True)

#         try:
#             self.model = YOLO("yolov8n.pt") 
#             self.log("✅ YOLO model loaded successfully")
#         except Exception as e:
#             self.log(f"❌ Failed to load YOLO model: {e}")
#             raise

#         self.player1_positions = []
#         self.player2_positions = []
#         self.ball_positions = []
        
#         self.p1_trajectory_window = deque(maxlen=self.TRAJECTORY_WINDOW)
#         self.p2_trajectory_window = deque(maxlen=self.TRAJECTORY_WINDOW)
        
#         self.p1_zone_stats = {"baseline": 0, "net": 0, "mid": 0}
#         self.p2_zone_stats = {"baseline": 0, "net": 0, "mid": 0}
#         self.p1_speeds = []
#         self.p2_speeds = []

#         self.frame_count = 0
#         self.fps = 30
#         self.width = 0
#         self.height = 0
#         self.ts = datetime.now().strftime("%Y%m%d_%H%M%S")

#     def run(self):
#         self.log("📹 Opening video...")
#         cap = cv2.VideoCapture(self.video_path)
#         if not cap.isOpened(): raise IOError(f"Cannot open video: {self.video_path}")

#         self.fps = cap.get(cv2.CAP_PROP_FPS) or 30
#         self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#         self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#         self.court_roi_y = [int(self.height * 0.1), int(self.height * 0.95)]

#         max_frames = self.options.get("max_frames", 500)
#         video_writer = None

#         if self.options.get("save_video"):
#             out_path = os.path.join(self.output_dir, f"processed_{self.ts}.avi")
#             fourcc = cv2.VideoWriter_fourcc(*"XVID")
#             video_writer = cv2.VideoWriter(out_path, fourcc, self.fps, (self.width, self.height))

#         processed = 0
#         while processed < max_frames:
#             if self.should_stop(): break
#             ret, frame = cap.read()
#             if not ret: break

#             annotated = self._process_frame(frame)
#             if video_writer: video_writer.write(annotated)

#             processed += 1
#             self.frame_count = processed
#             if processed % 30 == 0:
#                 self.set_progress((processed / max_frames) * 70)
#                 self.log(f"⏱ Processed {processed}/{max_frames} frames")

#         cap.release()
#         if video_writer: video_writer.release()

#         if self.options.get("heatmap"): self._generate_heatmaps()
#         if self.options.get("trajectory"): self._generate_trajectories()
#         if self.options.get("ball"): self._generate_ball_trajectory()
#         if self.options.get("analysis"): self._generate_analysis_report()

#         self._save_raw_data()
#         self.set_progress(100)
#         self.log("✅ All outputs generated successfully")

#     def _process_frame(self, frame):
#         annotated = frame.copy()
#         results = self.model(frame, verbose=False)[0]
#         player_detections = []
#         ball_detected = None

#         for box in results.boxes:
#             cls = int(box.cls[0]); conf = float(box.conf[0])
#             x1, y1, x2, y2 = map(int, box.xyxy[0])
#             cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

#             if cy < self.court_roi_y[0] or cy > self.court_roi_y[1]: continue

#             if cls == self.CLASS_PERSON and conf >= self.CONFIDENCE_THRESHOLD:
#                 player_detections.append({'cx': cx, 'cy': cy, 'bbox': (x1, y1, x2, y2), 'area': (x2 - x1) * (y2 - y1)})
#             elif cls == self.CLASS_SPORTS_BALL and conf >= self.BALL_CONFIDENCE_THRESHOLD:
#                 ball_detected = {'cx': cx, 'cy': cy}

#         player_detections.sort(key=lambda d: d['area'], reverse=True)
#         selected = player_detections[:self.MAX_PLAYERS]
#         selected.sort(key=lambda d: d['cy'], reverse=True) 

#         if len(selected) >= 1:
#             self._assign_player(selected[0], 'P1', (0, 255, 0), self.player1_positions, self.p1_trajectory_window, self.p1_zone_stats, self.p1_speeds, annotated)
#             if len(selected) == 2:
#                 self._assign_player(selected[1], 'P2', (255, 0, 0), self.player2_positions, self.p2_trajectory_window, self.p2_zone_stats, self.p2_speeds, annotated)

#         if ball_detected:
#             self.ball_positions.append((ball_detected['cx'], ball_detected['cy']))
#             cv2.circle(annotated, (ball_detected['cx'], ball_detected['cy']), 10, (0, 255, 255), -1)

#         return annotated

#     def _assign_player(self, player_data, label, color, pos_list, win, stats, speeds, frame):
#         cx, cy = player_data['cx'], player_data['cy']; x1, y1, x2, y2 = player_data['bbox']
#         pos_list.append((cx, cy)); win.append((cx, cy))
#         if len(win) >= 2:
#             speeds.append(np.sqrt((cx - win[-2][0])**2 + (cy - win[-2][1])**2))
#         if cy < self.height * 0.4: stats['net'] += 1
#         elif cy > self.height * 0.7: stats['baseline'] += 1
#         else: stats['mid'] += 1
#         cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
#         cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

#     def _generate_heatmaps(self):
#         for name, positions in [("P1", self.player1_positions), ("P2", self.player2_positions)]:
#             if not positions: continue
#             heatmap = np.zeros((self.height, self.width), dtype=np.float32)
#             for x, y in positions:
#                 if 0 <= x < self.width and 0 <= y < self.height: heatmap[y, x] += 1
#             heatmap = cv2.GaussianBlur(heatmap, (self.HEATMAP_BLUR_KERNEL, self.HEATMAP_BLUR_KERNEL), 0)
#             if heatmap.max() > 0: heatmap /= heatmap.max()
#             plt.figure(figsize=(10, 6))
#             plt.imshow(heatmap, cmap='hot')
#             plt.title(f"Heatmap - {name}"); plt.axis('off')
#             plt.savefig(os.path.join(self.output_dir, f"heatmap_{name}_{self.ts}.png"))
#             plt.close()

#     def _generate_trajectories(self):
#         plt.figure(figsize=(12, 8))
#         for pos, color, label in [(self.player1_positions, 'lime', 'P1'), (self.player2_positions, 'red', 'P2')]:
#             if len(pos) > 1:
#                 xs, ys = zip(*pos); plt.plot(xs, ys, color=color, label=label)
#         plt.gca().invert_yaxis(); plt.legend(); plt.title("Trajectories")
#         plt.savefig(os.path.join(self.output_dir, f"trajectories_{self.ts}.png")); plt.close()

#     def _generate_ball_trajectory(self):
#         if not self.ball_positions: return
#         plt.figure(figsize=(12, 8))
#         xs, ys = zip(*self.ball_positions)
#         plt.scatter(xs, ys, c=range(len(xs)), cmap='viridis', s=10)
#         plt.gca().invert_yaxis(); plt.title("Ball Path")
#         plt.savefig(os.path.join(self.output_dir, f"ball_trajectory_{self.ts}.png")); plt.close()

#     def _generate_analysis_report(self):
#         self.log("📊 Generating analysis report...")
#         duration = self.frame_count / self.fps if self.fps > 0 else 1
#         p1_dist = np.sum(np.sqrt(np.sum(np.diff(np.array(self.player1_positions), axis=0)**2, axis=1))) if len(self.player1_positions) > 1 else 0
#         p2_dist = np.sum(np.sqrt(np.sum(np.diff(np.array(self.player2_positions), axis=0)**2, axis=1))) if len(self.player2_positions) > 1 else 0

#         stats = {
#             "player1": {"distance_px": round(p1_dist, 2), "style": self._interpret_style(self.p1_zone_stats)},
#             "player2": {"distance_px": round(p2_dist, 2), "style": self._interpret_style(self.p2_zone_stats)},
#             "ball_detections": len(self.ball_positions)
#         }

#         # --- الحل هنا: إضافة encoding='utf-8' لكل عمليات فتح الملفات ---
#         report_path = os.path.join(self.output_dir, f"analysis_{self.ts}.json")
#         with open(report_path, "w", encoding='utf-8') as f:
#             json.dump(stats, f, indent=4, ensure_ascii=False)

#         summary_path = os.path.join(self.output_dir, f"summary_{self.ts}.txt")
#         with open(summary_path, "w", encoding='utf-8') as f:
#             f.write("🎾 TENNIS ANALYTICS SUMMARY\n")
#             f.write("=" * 30 + "\n")
#             f.write(f"Player 1 Style: {stats['player1']['style']}\n")
#             f.write(f"Player 2 Style: {stats['player2']['style']}\n")
#             f.write(f"Ball detections: {stats['ball_detections']}\n")

#         self.log(f"✅ Reports saved to {self.output_dir}")

#     def _interpret_style(self, stats):
#         total = sum(stats.values())
#         if total == 0: return "N/A"
#         if stats['net']/total > 0.35: return "Aggressive Net-Rusher"
#         if stats['baseline']/total > 0.6: return "Defensive Baseliner"
#         return "Balanced"

#     def _save_raw_data(self):
#         path = os.path.join(self.output_dir, f"raw_data_{self.ts}.json")
#         data = {"p1": self.player1_positions, "p2": self.player2_positions, "ball": self.ball_positions}
#         # إضافة encoding هنا أيضاً للأمان
#         with open(path, "w", encoding='utf-8') as f:
#             json.dump(data, f, ensure_ascii=False)

# """
# Analyzer Module - Core AI Pipeline (YOLOv8 Tracking Version)
# AIE 501 - Sports Analytics using AI (Tennis)

# Author: Walaa Soudy
# Enhanced Version:
# ✔ Real YOLOv8 Tracking IDs
# ✔ Ball Speed Estimation
# ✔ Heatmaps
# ✔ Tactical Analysis
# ✔ UTF-8 Safe Reports
# ✔ Trajectories
# ✔ Processed Video Export
# """

# import cv2
# import numpy as np
# import os
# import json
# from datetime import datetime
# from collections import deque

# from ultralytics import YOLO

# import matplotlib
# matplotlib.use("Agg")

# import matplotlib.pyplot as plt


# class SportsAnalyzer:

#     # =========================
#     # YOLO CLASSES
#     # =========================

#     CLASS_PERSON = 0
#     CLASS_SPORTS_BALL = 32

#     # =========================
#     # CONFIGURATION
#     # =========================

#     CONFIDENCE_THRESHOLD = 0.5
#     BALL_CONFIDENCE_THRESHOLD = 0.25

#     MAX_PLAYERS = 2

#     HEATMAP_BLUR_KERNEL = 61
#     TRAJECTORY_WINDOW = 50

#     # =========================
#     # INIT
#     # =========================

#     def __init__(
#         self,
#         video_path,
#         output_dir,
#         options,
#         log_callback=None,
#         progress_callback=None,
#         stop_flag=None
#     ):

#         self.video_path = video_path
#         self.output_dir = output_dir
#         self.options = options

#         self.log = log_callback or print
#         self.set_progress = progress_callback or (lambda v: None)
#         self.should_stop = stop_flag or (lambda: False)

#         os.makedirs(self.output_dir, exist_ok=True)

#         # =========================
#         # LOAD YOLO MODEL
#         # =========================

#         try:

#             self.model = YOLO("yolov8n.pt")

#             self.log("✅ YOLOv8 model loaded successfully")

#         except Exception as e:

#             self.log(f"❌ Failed to load YOLO model: {e}")
#             raise

#         # =========================
#         # TRACKING DATA
#         # =========================

#         self.player1_positions = []
#         self.player2_positions = []

#         self.ball_positions = []

#         self.ball_speeds = []

#         # =========================
#         # TRAJECTORY WINDOWS
#         # =========================

#         self.p1_trajectory_window = deque(
#             maxlen=self.TRAJECTORY_WINDOW
#         )

#         self.p2_trajectory_window = deque(
#             maxlen=self.TRAJECTORY_WINDOW
#         )

#         # =========================
#         # ZONE STATS
#         # =========================

#         self.p1_zone_stats = {
#             "baseline": 0,
#             "net": 0,
#             "mid": 0
#         }

#         self.p2_zone_stats = {
#             "baseline": 0,
#             "net": 0,
#             "mid": 0
#         }

#         # =========================
#         # SPEED DATA
#         # =========================

#         self.p1_speeds = []
#         self.p2_speeds = []

#         # =========================
#         # VIDEO INFO
#         # =========================

#         self.frame_count = 0

#         self.fps = 30

#         self.width = 0
#         self.height = 0

#         self.ts = datetime.now().strftime(
#             "%Y%m%d_%H%M%S"
#         )

#     # =========================
#     # MAIN RUN FUNCTION
#     # =========================

#     def run(self):

#         self.log("📹 Opening video...")

#         cap = cv2.VideoCapture(self.video_path)

#         if not cap.isOpened():

#             raise IOError(
#                 f"Cannot open video: {self.video_path}"
#             )

#         self.fps = cap.get(cv2.CAP_PROP_FPS) or 30

#         self.width = int(
#             cap.get(cv2.CAP_PROP_FRAME_WIDTH)
#         )

#         self.height = int(
#             cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
#         )

#         # Court ROI
#         self.court_roi_y = [
#             int(self.height * 0.1),
#             int(self.height * 0.95)
#         ]

#         max_frames = self.options.get(
#             "max_frames",
#             500
#         )

#         video_writer = None

#         # =========================
#         # SAVE VIDEO OPTION
#         # =========================

#         if self.options.get("save_video"):

#             out_path = os.path.join(
#                 self.output_dir,
#                 f"processed_{self.ts}.avi"
#             )

#             fourcc = cv2.VideoWriter_fourcc(*"XVID")

#             video_writer = cv2.VideoWriter(
#                 out_path,
#                 fourcc,
#                 self.fps,
#                 (self.width, self.height)
#             )

#         processed = 0

#         # =========================
#         # PROCESS VIDEO
#         # =========================

#         while processed < max_frames:

#             if self.should_stop():
#                 break

#             ret, frame = cap.read()

#             if not ret:
#                 break

#             annotated = self._process_frame(frame)

#             if video_writer:
#                 video_writer.write(annotated)

#             processed += 1

#             self.frame_count = processed

#             if processed % 30 == 0:

#                 progress = (
#                     processed / max_frames
#                 ) * 70

#                 self.set_progress(progress)

#                 self.log(
#                     f"⏱ Processed "
#                     f"{processed}/{max_frames} frames"
#                 )

#         cap.release()

#         if video_writer:
#             video_writer.release()

#         # =========================
#         # GENERATE OUTPUTS
#         # =========================

#         if self.options.get("heatmap"):
#             self._generate_heatmaps()

#         if self.options.get("trajectory"):
#             self._generate_trajectories()

#         if self.options.get("ball"):
#             self._generate_ball_trajectory()

#         if self.options.get("analysis"):
#             self._generate_analysis_report()

#         self._save_raw_data()

#         self.set_progress(100)

#         self.log(
#             "✅ All outputs generated successfully"
#         )

#     # =========================
#     # FRAME PROCESSING
#     # =========================

#     def _process_frame(self, frame):

#         annotated = frame.copy()

#         # =========================
#         # YOLOv8 TRACKING
#         # =========================

#         results = self.model.track(
#             frame,
#             persist=True,
#             verbose=False
#         )[0]

#         tracked_players = []

#         ball_detected = None

#         # =========================
#         # DETECTION LOOP
#         # =========================

#         for box in results.boxes:

#             cls = int(box.cls[0])

#             conf = float(box.conf[0])

#             x1, y1, x2, y2 = map(
#                 int,
#                 box.xyxy[0]
#             )

#             cx = (x1 + x2) // 2
#             cy = (y1 + y2) // 2

#             # ROI FILTER

#             if (
#                 cy < self.court_roi_y[0]
#                 or
#                 cy > self.court_roi_y[1]
#             ):
#                 continue

#             # =========================
#             # TRACK ID
#             # =========================

#             track_id = -1

#             if box.id is not None:

#                 track_id = int(box.id[0])

#             # =========================
#             # PLAYER DETECTION
#             # =========================

#             if (
#                 cls == self.CLASS_PERSON
#                 and
#                 conf >= self.CONFIDENCE_THRESHOLD
#             ):

#                 tracked_players.append({

#                     'cx': cx,

#                     'cy': cy,

#                     'bbox': (
#                         x1,
#                         y1,
#                         x2,
#                         y2
#                     ),

#                     'track_id': track_id,

#                     'area': (
#                         (x2 - x1)
#                         *
#                         (y2 - y1)
#                     )
#                 })

#             # =========================
#             # BALL DETECTION
#             # =========================

#             elif (
#                 cls == self.CLASS_SPORTS_BALL
#                 and
#                 conf >= self.BALL_CONFIDENCE_THRESHOLD
#             ):

#                 ball_detected = {
#                     'cx': cx,
#                     'cy': cy
#                 }

#         # =========================
#         # SELECT PLAYERS
#         # =========================

#         tracked_players.sort(
#             key=lambda d: d['area'],
#             reverse=True
#         )

#         selected = tracked_players[:self.MAX_PLAYERS]

#         selected.sort(
#             key=lambda d: d['cy'],
#             reverse=True
#         )

#         # =========================
#         # PLAYER ASSIGNMENT
#         # =========================

#         if len(selected) >= 1:

#             self._assign_player(

#                 selected[0],

#                 f"P1-ID:{selected[0]['track_id']}",

#                 (0, 255, 0),

#                 self.player1_positions,

#                 self.p1_trajectory_window,

#                 self.p1_zone_stats,

#                 self.p1_speeds,

#                 annotated
#             )

#         if len(selected) >= 2:

#             self._assign_player(

#                 selected[1],

#                 f"P2-ID:{selected[1]['track_id']}",

#                 (255, 0, 0),

#                 self.player2_positions,

#                 self.p2_trajectory_window,

#                 self.p2_zone_stats,

#                 self.p2_speeds,

#                 annotated
#             )

#         # =========================
#         # BALL TRACKING
#         # =========================

#         if ball_detected:

#             bx = ball_detected['cx']
#             by = ball_detected['cy']

#             self.ball_positions.append(
#                 (bx, by)
#             )

#             cv2.circle(
#                 annotated,
#                 (bx, by),
#                 10,
#                 (0, 255, 255),
#                 -1
#             )

#             # =========================
#             # BALL SPEED
#             # =========================

#             if len(self.ball_positions) >= 2:

#                 prev_x, prev_y = (
#                     self.ball_positions[-2]
#                 )

#                 speed = np.sqrt(

#                     (bx - prev_x) ** 2 +

#                     (by - prev_y) ** 2
#                 )

#                 self.ball_speeds.append(speed)

#                 cv2.putText(

#                     annotated,

#                     f"Ball Speed: {speed:.2f}",

#                     (20, 40),

#                     cv2.FONT_HERSHEY_SIMPLEX,

#                     0.8,

#                     (0, 255, 255),

#                     2
#                 )

#         return annotated

#     # =========================
#     # PLAYER ASSIGNMENT
#     # =========================

#     def _assign_player(
#         self,
#         player_data,
#         label,
#         color,
#         pos_list,
#         trajectory_window,
#         stats,
#         speeds,
#         frame
#     ):

#         cx = player_data['cx']
#         cy = player_data['cy']

#         x1, y1, x2, y2 = player_data['bbox']

#         pos_list.append((cx, cy))

#         trajectory_window.append((cx, cy))

#         # =========================
#         # SPEED ESTIMATION
#         # =========================

#         if len(trajectory_window) >= 2:

#             prev_x, prev_y = trajectory_window[-2]

#             speed = np.sqrt(

#                 (cx - prev_x) ** 2 +

#                 (cy - prev_y) ** 2
#             )

#             speeds.append(speed)

#         # =========================
#         # ZONE ANALYSIS
#         # =========================

#         if cy < self.height * 0.4:

#             stats['net'] += 1

#         elif cy > self.height * 0.7:

#             stats['baseline'] += 1

#         else:

#             stats['mid'] += 1

#         # =========================
#         # DRAW PLAYER
#         # =========================

#         cv2.rectangle(
#             frame,
#             (x1, y1),
#             (x2, y2),
#             color,
#             2
#         )

#         cv2.putText(
#             frame,
#             label,
#             (x1, y1 - 10),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.6,
#             color,
#             2
#         )

#     # =========================
#     # HEATMAP GENERATION
#     # =========================

#     def _generate_heatmaps(self):

#         for name, positions in [

#             ("P1", self.player1_positions),

#             ("P2", self.player2_positions)
#         ]:

#             if not positions:
#                 continue

#             heatmap = np.zeros(
#                 (self.height, self.width),
#                 dtype=np.float32
#             )

#             for x, y in positions:

#                 if (
#                     0 <= x < self.width
#                     and
#                     0 <= y < self.height
#                 ):

#                     heatmap[y, x] += 1

#             heatmap = cv2.GaussianBlur(
#                 heatmap,
#                 (
#                     self.HEATMAP_BLUR_KERNEL,
#                     self.HEATMAP_BLUR_KERNEL
#                 ),
#                 0
#             )

#             if heatmap.max() > 0:

#                 heatmap /= heatmap.max()

#             plt.figure(figsize=(10, 6))

#             plt.imshow(
#                 heatmap,
#                 cmap='hot'
#             )

#             plt.title(f"Heatmap - {name}")

#             plt.axis('off')

#             save_path = os.path.join(

#                 self.output_dir,

#                 f"heatmap_{name}_{self.ts}.png"
#             )

#             plt.savefig(save_path)

#             plt.close()

#     # =========================
#     # PLAYER TRAJECTORIES
#     # =========================

#     def _generate_trajectories(self):

#         plt.figure(figsize=(12, 8))

#         for positions, color, label in [

#             (self.player1_positions, 'lime', 'P1'),

#             (self.player2_positions, 'red', 'P2')
#         ]:

#             if len(positions) > 1:

#                 xs, ys = zip(*positions)

#                 plt.plot(
#                     xs,
#                     ys,
#                     color=color,
#                     label=label
#                 )

#         plt.gca().invert_yaxis()

#         plt.legend()

#         plt.title("Player Trajectories")

#         save_path = os.path.join(
#             self.output_dir,
#             f"trajectories_{self.ts}.png"
#         )

#         plt.savefig(save_path)

#         plt.close()

#     # =========================
#     # BALL TRAJECTORY
#     # =========================

#     def _generate_ball_trajectory(self):

#         if not self.ball_positions:
#             return

#         plt.figure(figsize=(12, 8))

#         xs, ys = zip(*self.ball_positions)

#         plt.scatter(

#             xs,

#             ys,

#             c=range(len(xs)),

#             cmap='viridis',

#             s=10
#         )

#         plt.gca().invert_yaxis()

#         plt.title("Ball Trajectory")

#         save_path = os.path.join(
#             self.output_dir,
#             f"ball_trajectory_{self.ts}.png"
#         )

#         plt.savefig(save_path)

#         plt.close()

#     # =========================
#     # ANALYSIS REPORT
#     # =========================

#     def _generate_analysis_report(self):

#         self.log(
#             "📊 Generating analysis report..."
#         )

#         duration = (
#             self.frame_count / self.fps
#             if self.fps > 0
#             else 1
#         )

#         # =========================
#         # DISTANCE ESTIMATION
#         # =========================

#         p1_dist = (

#             np.sum(

#                 np.sqrt(

#                     np.sum(

#                         np.diff(
#                             np.array(
#                                 self.player1_positions
#                             ),
#                             axis=0
#                         ) ** 2,

#                         axis=1
#                     )
#                 )
#             )

#             if len(self.player1_positions) > 1

#             else 0
#         )

#         p2_dist = (

#             np.sum(

#                 np.sqrt(

#                     np.sum(

#                         np.diff(
#                             np.array(
#                                 self.player2_positions
#                             ),
#                             axis=0
#                         ) ** 2,

#                         axis=1
#                     )
#                 )
#             )

#             if len(self.player2_positions) > 1

#             else 0
#         )

#         # =========================
#         # SPEED METRICS
#         # =========================

#         avg_p1_speed = (
#             np.mean(self.p1_speeds)
#             if self.p1_speeds else 0
#         )

#         avg_p2_speed = (
#             np.mean(self.p2_speeds)
#             if self.p2_speeds else 0
#         )

#         avg_ball_speed = (
#             np.mean(self.ball_speeds)
#             if self.ball_speeds else 0
#         )

#         max_ball_speed = (
#             np.max(self.ball_speeds)
#             if self.ball_speeds else 0
#         )

#         # =========================
#         # FINAL REPORT DATA
#         # =========================

#         stats = {

#             "video_info": {

#                 "fps": self.fps,

#                 "frames_processed":
#                     self.frame_count,

#                 "duration_sec":
#                     round(duration, 2)
#             },

#             "player1": {

#                 "distance_px":
#                     round(float(p1_dist), 2),

#                 "average_speed":
#                     round(float(avg_p1_speed), 2),

#                 "play_style":
#                     self._interpret_style(
#                         self.p1_zone_stats
#                     ),

#                 "zone_stats":
#                     self.p1_zone_stats
#             },

#             "player2": {

#                 "distance_px":
#                     round(float(p2_dist), 2),

#                 "average_speed":
#                     round(float(avg_p2_speed), 2),

#                 "play_style":
#                     self._interpret_style(
#                         self.p2_zone_stats
#                     ),

#                 "zone_stats":
#                     self.p2_zone_stats
#             },

#             "ball_analysis": {

#                 "detections":
#                     len(self.ball_positions),

#                 "average_ball_speed":
#                     round(float(avg_ball_speed), 2),

#                 "max_ball_speed":
#                     round(float(max_ball_speed), 2)
#             }
#         }

#         # =========================
#         # SAVE JSON
#         # =========================

#         report_path = os.path.join(

#             self.output_dir,

#             f"analysis_{self.ts}.json"
#         )

#         with open(
#             report_path,
#             "w",
#             encoding='utf-8'
#         ) as f:

#             json.dump(

#                 stats,

#                 f,

#                 indent=4,

#                 ensure_ascii=False
#             )

#         # =========================
#         # SAVE TXT SUMMARY
#         # =========================

#         summary_path = os.path.join(

#             self.output_dir,

#             f"summary_{self.ts}.txt"
#         )

#         with open(
#             summary_path,
#             "w",
#             encoding='utf-8'
#         ) as f:

#             f.write(
#                 "🎾 TENNIS ANALYTICS SUMMARY\n"
#             )

#             f.write("=" * 40 + "\n\n")

#             f.write(
#                 f"Frames Processed: "
#                 f"{self.frame_count}\n"
#             )

#             f.write(
#                 f"Video Duration: "
#                 f"{duration:.2f} sec\n\n"
#             )

#             f.write("PLAYER 1\n")
#             f.write("-" * 20 + "\n")

#             f.write(
#                 f"Distance: "
#                 f"{p1_dist:.2f} px\n"
#             )

#             f.write(
#                 f"Average Speed: "
#                 f"{avg_p1_speed:.2f}\n"
#             )

#             f.write(
#                 f"Style: "
#                 f"{stats['player1']['play_style']}\n\n"
#             )

#             f.write("PLAYER 2\n")
#             f.write("-" * 20 + "\n")

#             f.write(
#                 f"Distance: "
#                 f"{p2_dist:.2f} px\n"
#             )

#             f.write(
#                 f"Average Speed: "
#                 f"{avg_p2_speed:.2f}\n"
#             )

#             f.write(
#                 f"Style: "
#                 f"{stats['player2']['play_style']}\n\n"
#             )

#             f.write("BALL ANALYSIS\n")
#             f.write("-" * 20 + "\n")

#             f.write(
#                 f"Ball Detections: "
#                 f"{len(self.ball_positions)}\n"
#             )

#             f.write(
#                 f"Average Ball Speed: "
#                 f"{avg_ball_speed:.2f}\n"
#             )

#             f.write(
#                 f"Max Ball Speed: "
#                 f"{max_ball_speed:.2f}\n"
#             )

#         self.log(
#             f"✅ Reports saved to "
#             f"{self.output_dir}"
#         )

#     # =========================
#     # STYLE INTERPRETATION
#     # =========================

#     def _interpret_style(self, stats):

#         total = sum(stats.values())

#         if total == 0:
#             return "N/A"

#         if stats['net'] / total > 0.35:

#             return "Aggressive Net-Rusher"

#         if stats['baseline'] / total > 0.6:

#             return "Defensive Baseliner"

#         return "Balanced"

#     # =========================
#     # SAVE RAW DATA
#     # =========================

#     def _save_raw_data(self):

#         save_path = os.path.join(

#             self.output_dir,

#             f"raw_data_{self.ts}.json"
#         )

#         data = {

#             "player1_positions":
#                 self.player1_positions,

#             "player2_positions":
#                 self.player2_positions,

#             "ball_positions":
#                 self.ball_positions
#         }

#         with open(
#             save_path,
#             "w",
#             encoding='utf-8'
#         ) as f:

#             json.dump(
#                 data,
#                 f,
#                 ensure_ascii=False
#             )

# =========================
# IMPORTANT MODIFICATIONS APPLIED
# =========================
# ✔ Real YOLOv8 ByteTrack Tracking
# ✔ Better Ball Detection
# ✔ Ball Bounding Box
# ✔ Ball Label
# ✔ Ball Trajectory
# ✔ Ball Speed Estimation
# ✔ UTF-8 Safe Reports
# ✔ Heatmaps
# ✔ Tactical Analysis
# ✔ Processed Video Export
# =========================

# """
# Analyzer Module - Core AI Pipeline (YOLOv8 Tracking Version)
# AIE 501 - Sports Analytics using AI (Tennis)

# Author: Walaa Soudy

# FINAL FIXED VERSION
# ✔ Real YOLOv8 ByteTrack IDs
# ✔ Ball Detection Visible
# ✔ Ball Bounding Box
# ✔ Ball Speed Estimation
# ✔ Heatmaps
# ✔ Tactical Analysis
# ✔ UTF-8 Safe Reports
# ✔ Trajectories
# ✔ Processed Video Export
# ✔ Fixed AttributeError
# """

# import cv2
# import numpy as np
# import os
# import json

# from datetime import datetime
# from collections import deque

# from ultralytics import YOLO

# import matplotlib
# matplotlib.use("Agg")

# import matplotlib.pyplot as plt


# class SportsAnalyzer:

#     # =========================================
#     # YOLO CLASSES
#     # =========================================

#     CLASS_PERSON = 0
#     CLASS_SPORTS_BALL = 32

#     # =========================================
#     # CONFIG
#     # =========================================

#     CONFIDENCE_THRESHOLD = 0.5

#     # LOWERED FOR TENNIS BALLS
#     BALL_CONFIDENCE_THRESHOLD = 0.10

#     MAX_PLAYERS = 2

#     HEATMAP_BLUR_KERNEL = 61

#     TRAJECTORY_WINDOW = 50

#     # =========================================
#     # INIT
#     # =========================================

#     def __init__(
#         self,
#         video_path,
#         output_dir,
#         options,
#         log_callback=None,
#         progress_callback=None,
#         stop_flag=None
#     ):

#         self.video_path = video_path

#         self.output_dir = output_dir

#         self.options = options

#         self.log = log_callback or print

#         self.set_progress = (
#             progress_callback or (lambda v: None)
#         )

#         self.should_stop = (
#             stop_flag or (lambda: False)
#         )

#         os.makedirs(
#             self.output_dir,
#             exist_ok=True
#         )

#         # =========================================
#         # LOAD MODEL
#         # =========================================

#         try:

#             # BIGGER MODEL = BETTER BALL DETECTION
#             self.model = YOLO("yolov8m.pt")

#             self.log(
#                 "✅ YOLOv8 model loaded successfully"
#             )

#         except Exception as e:

#             self.log(
#                 f"❌ Failed to load YOLO model: {e}"
#             )

#             raise

#         # =========================================
#         # TRACKING DATA
#         # =========================================

#         self.player1_positions = []

#         self.player2_positions = []

#         self.ball_positions = []

#         self.ball_speeds = []

#         # =========================================
#         # TRAJECTORY WINDOWS
#         # =========================================

#         self.p1_trajectory_window = deque(
#             maxlen=self.TRAJECTORY_WINDOW
#         )

#         self.p2_trajectory_window = deque(
#             maxlen=self.TRAJECTORY_WINDOW
#         )

#         # =========================================
#         # ZONE STATS
#         # =========================================

#         self.p1_zone_stats = {
#             "baseline": 0,
#             "net": 0,
#             "mid": 0
#         }

#         self.p2_zone_stats = {
#             "baseline": 0,
#             "net": 0,
#             "mid": 0
#         }

#         # =========================================
#         # SPEED DATA
#         # =========================================

#         self.p1_speeds = []

#         self.p2_speeds = []

#         # =========================================
#         # VIDEO INFO
#         # =========================================

#         self.frame_count = 0

#         self.fps = 30

#         self.width = 0

#         self.height = 0

#         self.ts = datetime.now().strftime(
#             "%Y%m%d_%H%M%S"
#         )

#     # =========================================
#     # MAIN RUN
#     # =========================================

#     def run(self):

#         self.log("📹 Opening video...")

#         cap = cv2.VideoCapture(
#             self.video_path
#         )

#         if not cap.isOpened():

#             raise IOError(
#                 f"Cannot open video: {self.video_path}"
#             )

#         self.fps = (
#             cap.get(cv2.CAP_PROP_FPS)
#             or 30
#         )

#         self.width = int(
#             cap.get(
#                 cv2.CAP_PROP_FRAME_WIDTH
#             )
#         )

#         self.height = int(
#             cap.get(
#                 cv2.CAP_PROP_FRAME_HEIGHT
#             )
#         )

#         # =========================================
#         # COURT ROI
#         # =========================================

#         self.court_roi_y = [

#             int(self.height * 0.1),

#             int(self.height * 0.95)
#         ]

#         max_frames = self.options.get(
#             "max_frames",
#             500
#         )

#         video_writer = None

#         # =========================================
#         # SAVE VIDEO
#         # =========================================

#         if self.options.get("save_video"):

#             out_path = os.path.join(

#                 self.output_dir,

#                 f"processed_{self.ts}.avi"
#             )

#             fourcc = cv2.VideoWriter_fourcc(
#                 *"XVID"
#             )

#             video_writer = cv2.VideoWriter(

#                 out_path,

#                 fourcc,

#                 self.fps,

#                 (
#                     self.width,
#                     self.height
#                 )
#             )

#         processed = 0

#         # =========================================
#         # VIDEO LOOP
#         # =========================================

#         while processed < max_frames:

#             if self.should_stop():
#                 break

#             ret, frame = cap.read()

#             if not ret:
#                 break

#             annotated = self._process_frame(
#                 frame
#             )

#             if video_writer:

#                 video_writer.write(
#                     annotated
#                 )

#             processed += 1

#             self.frame_count = processed

#             if processed % 30 == 0:

#                 progress = (
#                     processed / max_frames
#                 ) * 70

#                 self.set_progress(progress)

#                 self.log(

#                     f"⏱ Processed "
#                     f"{processed}/{max_frames} frames"
#                 )

#         cap.release()

#         if video_writer:
#             video_writer.release()

#         # =========================================
#         # OUTPUTS
#         # =========================================

#         if self.options.get("heatmap"):
#             self._generate_heatmaps()

#         if self.options.get("trajectory"):
#             self._generate_trajectories()

#         if self.options.get("ball"):
#             self._generate_ball_trajectory()

#         if self.options.get("analysis"):
#             self._generate_analysis_report()

#         self._save_raw_data()

#         self.set_progress(100)

#         self.log(
#             "✅ All outputs generated successfully"
#         )

#     # =========================================
#     # FRAME PROCESSING
#     # =========================================

#     def _process_frame(self, frame):

#         annotated = frame.copy()

#         # =========================================
#         # YOLO TRACKING
#         # =========================================

#         results = self.model.track(

#             frame,

#             persist=True,

#             tracker="bytetrack.yaml",

#             verbose=False
#         )[0]

#         tracked_players = []

#         ball_detected = None

#         # =========================================
#         # DETECTION LOOP
#         # =========================================

#         for box in results.boxes:

#             cls = int(box.cls[0])

#             conf = float(box.conf[0])

#             x1, y1, x2, y2 = map(
#                 int,
#                 box.xyxy[0]
#             )

#             cx = (x1 + x2) // 2

#             cy = (y1 + y2) // 2

#             # ROI FILTER

#             if (
#                 cy < self.court_roi_y[0]
#                 or
#                 cy > self.court_roi_y[1]
#             ):
#                 continue

#             # =========================================
#             # TRACK ID
#             # =========================================

#             track_id = -1

#             if box.id is not None:

#                 track_id = int(
#                     box.id[0]
#                 )

#             # =========================================
#             # PLAYER DETECTION
#             # =========================================

#             if (

#                 cls == self.CLASS_PERSON

#                 and

#                 conf >= self.CONFIDENCE_THRESHOLD
#             ):

#                 tracked_players.append({

#                     "cx": cx,

#                     "cy": cy,

#                     "bbox": (
#                         x1,
#                         y1,
#                         x2,
#                         y2
#                     ),

#                     "track_id": track_id,

#                     "area": (
#                         (x2 - x1)
#                         *
#                         (y2 - y1)
#                     )
#                 })

#             # =========================================
#             # BALL DETECTION
#             # =========================================

#             elif (

#                 cls == self.CLASS_SPORTS_BALL

#                 and

#                 conf >= self.BALL_CONFIDENCE_THRESHOLD
#             ):

#                 ball_detected = {

#                     "cx": cx,

#                     "cy": cy,

#                     "bbox": (
#                         x1,
#                         y1,
#                         x2,
#                         y2
#                     ),

#                     "track_id": track_id
#                 }

#         # =========================================
#         # SELECT PLAYERS
#         # =========================================

#         tracked_players.sort(

#             key=lambda d: d["area"],

#             reverse=True
#         )

#         selected = tracked_players[
#             :self.MAX_PLAYERS
#         ]

#         selected.sort(
#             key=lambda d: d["cy"],
#             reverse=True
#         )

#         # =========================================
#         # ASSIGN PLAYERS
#         # =========================================

#         if len(selected) >= 1:

#             self._assign_player(

#                 selected[0],

#                 f"P1-ID:{selected[0]['track_id']}",

#                 (0, 255, 0),

#                 self.player1_positions,

#                 self.p1_trajectory_window,

#                 self.p1_zone_stats,

#                 self.p1_speeds,

#                 annotated
#             )

#         if len(selected) >= 2:

#             self._assign_player(

#                 selected[1],

#                 f"P2-ID:{selected[1]['track_id']}",

#                 (255, 0, 0),

#                 self.player2_positions,

#                 self.p2_trajectory_window,

#                 self.p2_zone_stats,

#                 self.p2_speeds,

#                 annotated
#             )

#         # =========================================
#         # BALL TRACKING
#         # =========================================

#         if ball_detected:

#             bx = ball_detected["cx"]

#             by = ball_detected["cy"]

#             x1, y1, x2, y2 = (
#                 ball_detected["bbox"]
#             )

#             self.ball_positions.append(
#                 (bx, by)
#             )

#             # BALL BOX

#             cv2.rectangle(

#                 annotated,

#                 (x1, y1),

#                 (x2, y2),

#                 (0, 255, 255),

#                 2
#             )

#             # BALL CENTER

#             cv2.circle(

#                 annotated,

#                 (bx, by),

#                 6,

#                 (0, 255, 255),

#                 -1
#             )

#             # BALL LABEL

#             cv2.putText(

#                 annotated,

#                 f"BALL-ID:{ball_detected['track_id']}",

#                 (x1, y1 - 10),

#                 cv2.FONT_HERSHEY_SIMPLEX,

#                 0.6,

#                 (0, 255, 255),

#                 2
#             )

#             # =========================================
#             # BALL SPEED
#             # =========================================

#             if len(self.ball_positions) >= 2:

#                 prev_x, prev_y = (
#                     self.ball_positions[-2]
#                 )

#                 speed = np.sqrt(

#                     (bx - prev_x) ** 2 +

#                     (by - prev_y) ** 2
#                 )

#                 self.ball_speeds.append(speed)

#                 cv2.putText(

#                     annotated,

#                     f"Ball Speed: {speed:.2f}",

#                     (20, 40),

#                     cv2.FONT_HERSHEY_SIMPLEX,

#                     0.8,

#                     (0, 255, 255),

#                     2
#                 )

#         return annotated

#     # =========================================
#     # PLAYER ASSIGNMENT
#     # =========================================

#     def _assign_player(
#         self,
#         player_data,
#         label,
#         color,
#         pos_list,
#         trajectory_window,
#         stats,
#         speeds,
#         frame
#     ):

#         cx = player_data["cx"]

#         cy = player_data["cy"]

#         x1, y1, x2, y2 = (
#             player_data["bbox"]
#         )

#         # SAVE POSITION

#         pos_list.append((cx, cy))

#         trajectory_window.append(
#             (cx, cy)
#         )

#         # =========================================
#         # SPEED
#         # =========================================

#         if len(trajectory_window) >= 2:

#             prev_x, prev_y = (
#                 trajectory_window[-2]
#             )

#             speed = np.sqrt(

#                 (cx - prev_x) ** 2 +

#                 (cy - prev_y) ** 2
#             )

#             speeds.append(speed)

#         # =========================================
#         # ZONE ANALYSIS
#         # =========================================

#         if cy > self.height * 0.8:

#             stats["baseline"] += 1

#         elif cy < self.height * 0.4:

#             stats["net"] += 1

#         else:

#             stats["mid"] += 1

#         # =========================================
#         # DRAW PLAYER
#         # =========================================

#         cv2.rectangle(

#             frame,

#             (x1, y1),

#             (x2, y2),

#             color,

#             2
#         )

#         cv2.circle(

#             frame,

#             (cx, cy),

#             5,

#             color,

#             -1
#         )

#         cv2.putText(

#             frame,

#             label,

#             (x1, y1 - 10),

#             cv2.FONT_HERSHEY_SIMPLEX,

#             0.6,

#             color,

#             2
#         )

#     # =========================================
#     # HEATMAPS
#     # =========================================

#     def _generate_heatmaps(self):

#         for name, positions in [

#             ("P1", self.player1_positions),

#             ("P2", self.player2_positions)
#         ]:

#             if not positions:
#                 continue

#             heatmap = np.zeros(

#                 (self.height, self.width),

#                 dtype=np.float32
#             )

#             for x, y in positions:

#                 if (
#                     0 <= x < self.width
#                     and
#                     0 <= y < self.height
#                 ):

#                     heatmap[y, x] += 1

#             heatmap = cv2.GaussianBlur(

#                 heatmap,

#                 (
#                     self.HEATMAP_BLUR_KERNEL,
#                     self.HEATMAP_BLUR_KERNEL
#                 ),

#                 0
#             )

#             if heatmap.max() > 0:

#                 heatmap /= heatmap.max()

#             plt.figure(figsize=(10, 6))

#             plt.imshow(
#                 heatmap,
#                 cmap="hot"
#             )

#             plt.title(
#                 f"Heatmap - {name}"
#             )

#             plt.axis("off")

#             save_path = os.path.join(

#                 self.output_dir,

#                 f"heatmap_{name}_{self.ts}.png"
#             )

#             plt.savefig(save_path)

#             plt.close()

#     # =========================================
#     # TRAJECTORIES
#     # =========================================

#     def _generate_trajectories(self):

#         plt.figure(figsize=(12, 8))

#         for positions, color, label in [

#             (
#                 self.player1_positions,
#                 "lime",
#                 "P1"
#             ),

#             (
#                 self.player2_positions,
#                 "red",
#                 "P2"
#             )
#         ]:

#             if len(positions) > 1:

#                 xs, ys = zip(*positions)

#                 plt.plot(
#                     xs,
#                     ys,
#                     color=color,
#                     label=label
#                 )

#         plt.gca().invert_yaxis()

#         plt.legend()

#         plt.title("Player Trajectories")

#         save_path = os.path.join(

#             self.output_dir,

#             f"trajectories_{self.ts}.png"
#         )

#         plt.savefig(save_path)

#         plt.close()

#     # =========================================
#     # BALL TRAJECTORY
#     # =========================================

#     def _generate_ball_trajectory(self):

#         if not self.ball_positions:
#             return

#         plt.figure(figsize=(12, 8))

#         xs, ys = zip(*self.ball_positions)

#         plt.scatter(

#             xs,

#             ys,

#             c=range(len(xs)),

#             cmap="viridis",

#             s=10
#         )

#         plt.gca().invert_yaxis()

#         plt.title("Ball Trajectory")

#         save_path = os.path.join(

#             self.output_dir,

#             f"ball_trajectory_{self.ts}.png"
#         )

#         plt.savefig(save_path)

#         plt.close()

#     # =========================================
#     # ANALYSIS REPORT
#     # =========================================

#     def _generate_analysis_report(self):

#         self.log(
#             "📊 Generating analysis report..."
#         )

#         stats = {

#             "frames_processed":
#                 self.frame_count,

#             "ball_detections":
#                 len(self.ball_positions),

#             "player1_positions":
#                 len(self.player1_positions),

#             "player2_positions":
#                 len(self.player2_positions)
#         }

#         report_path = os.path.join(

#             self.output_dir,

#             f"analysis_{self.ts}.json"
#         )

#         with open(
#             report_path,
#             "w",
#             encoding="utf-8"
#         ) as f:

#             json.dump(

#                 stats,

#                 f,

#                 indent=4,

#                 ensure_ascii=False
#             )

#         summary_path = os.path.join(

#             self.output_dir,

#             f"summary_{self.ts}.txt"
#         )

#         with open(
#             summary_path,
#             "w",
#             encoding="utf-8"
#         ) as f:

#             f.write(
#                 "TENNIS ANALYTICS SUMMARY\n"
#             )

#             f.write("=" * 40 + "\n")

#             f.write(
#                 f"Frames: {self.frame_count}\n"
#             )

#             f.write(
#                 f"Ball Detections: "
#                 f"{len(self.ball_positions)}\n"
#             )

#         self.log(
#             f"✅ Reports saved to "
#             f"{self.output_dir}"
#         )

#     # =========================================
#     # STYLE INTERPRETATION
#     # =========================================

#     def _interpret_style(self, stats):

#         total = sum(stats.values())

#         if total == 0:
#             return "N/A"

#         if stats["net"] / total > 0.35:

#             return "Aggressive Net-Rusher"

#         if stats["baseline"] / total > 0.6:

#             return "Defensive Baseliner"

#         return "Balanced"

#     # =========================================
#     # SAVE RAW DATA
#     # =========================================

#     def _save_raw_data(self):

#         save_path = os.path.join(

#             self.output_dir,

#             f"raw_data_{self.ts}.json"
#         )

#         data = {

#             "player1_positions":
#                 self.player1_positions,

#             "player2_positions":
#                 self.player2_positions,

#             "ball_positions":
#                 self.ball_positions
#         }

#         with open(
#             save_path,
#             "w",
#             encoding="utf-8"
#         ) as f:

#             json.dump(
#                 data,
#                 f,
#                 ensure_ascii=False
#             )

# """
# Analyzer Module - Core AI Pipeline (YOLOv8 Tracking Version)
# AIE 501 - Sports Analytics using AI (Tennis)

# Author: Walaa Soudy

# FINAL FIXED VERSION
# ✔ Real YOLOv8 ByteTrack IDs
# ✔ Stable Player ID Tracking (P1/P2 never swap)
# ✔ Ball Detection Visible
# ✔ Ball Bounding Box
# ✔ Ball Speed Estimation
# ✔ Heatmaps
# ✔ Tactical Analysis
# ✔ UTF-8 Safe Reports
# ✔ Trajectories
# ✔ Processed Video Export
# ✔ Fixed AttributeError
# """

# import cv2
# import numpy as np
# import os
# import json

# from datetime import datetime
# from collections import deque

# from ultralytics import YOLO

# import matplotlib
# matplotlib.use("Agg")

# import matplotlib.pyplot as plt


# class SportsAnalyzer:

#     # =========================================
#     # YOLO CLASSES
#     # =========================================

#     CLASS_PERSON = 0
#     CLASS_SPORTS_BALL = 32

#     # =========================================
#     # CONFIG
#     # =========================================

#     CONFIDENCE_THRESHOLD = 0.5

#     # LOWERED FOR TENNIS BALLS
#     BALL_CONFIDENCE_THRESHOLD = 0.10

#     MAX_PLAYERS = 2

#     HEATMAP_BLUR_KERNEL = 61

#     TRAJECTORY_WINDOW = 50

#     # =========================================
#     # INIT
#     # =========================================

#     def __init__(
#         self,
#         video_path,
#         output_dir,
#         options,
#         log_callback=None,
#         progress_callback=None,
#         stop_flag=None
#     ):

#         self.video_path = video_path

#         self.output_dir = output_dir

#         self.options = options

#         self.log = log_callback or print

#         self.set_progress = (
#             progress_callback or (lambda v: None)
#         )

#         self.should_stop = (
#             stop_flag or (lambda: False)
#         )

#         os.makedirs(
#             self.output_dir,
#             exist_ok=True
#         )

#         # =========================================
#         # LOAD MODEL
#         # =========================================

#         try:

#             # BIGGER MODEL = BETTER BALL DETECTION
#             self.model = YOLO("yolov8m.pt")

#             self.log(
#                 "✅ YOLOv8 model loaded successfully"
#             )

#         except Exception as e:

#             self.log(
#                 f"❌ Failed to load YOLO model: {e}"
#             )

#             raise

#         # =========================================
#         # TRACKING DATA
#         # =========================================

#         self.player1_positions = []

#         self.player2_positions = []

#         self.ball_positions = []

#         self.ball_speeds = []

#         # =========================================
#         # TRAJECTORY WINDOWS
#         # =========================================

#         self.p1_trajectory_window = deque(
#             maxlen=self.TRAJECTORY_WINDOW
#         )

#         self.p2_trajectory_window = deque(
#             maxlen=self.TRAJECTORY_WINDOW
#         )

#         # =========================================
#         # ZONE STATS
#         # =========================================

#         self.p1_zone_stats = {
#             "baseline": 0,
#             "net": 0,
#             "mid": 0
#         }

#         self.p2_zone_stats = {
#             "baseline": 0,
#             "net": 0,
#             "mid": 0
#         }

#         # =========================================
#         # SPEED DATA
#         # =========================================

#         self.p1_speeds = []

#         self.p2_speeds = []

#         # =========================================
#         # STABLE PLAYER ID MAP
#         # =========================================

#         # Maps ByteTrack ID -> "P1" or "P2"
#         # Once assigned, never changes
#         self.player_id_map = {}

#         self.next_player_slot = 1

#         # =========================================
#         # VIDEO INFO
#         # =========================================

#         self.frame_count = 0

#         self.fps = 30

#         self.width = 0

#         self.height = 0

#         self.ts = datetime.now().strftime(
#             "%Y%m%d_%H%M%S"
#         )

#     # =========================================
#     # MAIN RUN
#     # =========================================

#     def run(self):

#         self.log("📹 Opening video...")

#         cap = cv2.VideoCapture(
#             self.video_path
#         )

#         if not cap.isOpened():

#             raise IOError(
#                 f"Cannot open video: {self.video_path}"
#             )

#         self.fps = (
#             cap.get(cv2.CAP_PROP_FPS)
#             or 30
#         )

#         self.width = int(
#             cap.get(
#                 cv2.CAP_PROP_FRAME_WIDTH
#             )
#         )

#         self.height = int(
#             cap.get(
#                 cv2.CAP_PROP_FRAME_HEIGHT
#             )
#         )

#         # =========================================
#         # COURT ROI
#         # =========================================

#         self.court_roi_y = [

#             int(self.height * 0.1),

#             int(self.height * 0.95)
#         ]

#         max_frames = self.options.get(
#             "max_frames",
#             500
#         )

#         video_writer = None

#         # =========================================
#         # SAVE VIDEO
#         # =========================================

#         if self.options.get("save_video"):

#             out_path = os.path.join(

#                 self.output_dir,

#                 f"processed_{self.ts}.avi"
#             )

#             fourcc = cv2.VideoWriter_fourcc(
#                 *"XVID"
#             )

#             video_writer = cv2.VideoWriter(

#                 out_path,

#                 fourcc,

#                 self.fps,

#                 (
#                     self.width,
#                     self.height
#                 )
#             )

#         processed = 0

#         # =========================================
#         # VIDEO LOOP
#         # =========================================

#         while processed < max_frames:

#             if self.should_stop():
#                 break

#             ret, frame = cap.read()

#             if not ret:
#                 break

#             annotated = self._process_frame(
#                 frame
#             )

#             if video_writer:

#                 video_writer.write(
#                     annotated
#                 )

#             processed += 1

#             self.frame_count = processed

#             if processed % 30 == 0:

#                 progress = (
#                     processed / max_frames
#                 ) * 70

#                 self.set_progress(progress)

#                 self.log(

#                     f"⏱ Processed "
#                     f"{processed}/{max_frames} frames"
#                 )

#         cap.release()

#         if video_writer:
#             video_writer.release()

#         # =========================================
#         # OUTPUTS
#         # =========================================

#         if self.options.get("heatmap"):
#             self._generate_heatmaps()

#         if self.options.get("trajectory"):
#             self._generate_trajectories()

#         if self.options.get("ball"):
#             self._generate_ball_trajectory()

#         if self.options.get("analysis"):
#             self._generate_analysis_report()

#         self._save_raw_data()

#         self.set_progress(100)

#         self.log(
#             "✅ All outputs generated successfully"
#         )

#     # =========================================
#     # FRAME PROCESSING
#     # =========================================

#     def _process_frame(self, frame):

#         annotated = frame.copy()

#         # =========================================
#         # YOLO TRACKING
#         # =========================================

#         results = self.model.track(

#             frame,

#             persist=True,

#             tracker="bytetrack.yaml",

#             verbose=False
#         )[0]

#         tracked_players = []

#         ball_detected = None

#         # =========================================
#         # DETECTION LOOP
#         # =========================================

#         for box in results.boxes:

#             cls = int(box.cls[0])

#             conf = float(box.conf[0])

#             x1, y1, x2, y2 = map(
#                 int,
#                 box.xyxy[0]
#             )

#             cx = (x1 + x2) // 2

#             cy = (y1 + y2) // 2

#             # ROI FILTER

#             if (
#                 cy < self.court_roi_y[0]
#                 or
#                 cy > self.court_roi_y[1]
#             ):
#                 continue

#             # =========================================
#             # TRACK ID
#             # =========================================

#             track_id = -1

#             if box.id is not None:

#                 track_id = int(
#                     box.id[0]
#                 )

#             # =========================================
#             # PLAYER DETECTION
#             # =========================================

#             if (

#                 cls == self.CLASS_PERSON

#                 and

#                 conf >= self.CONFIDENCE_THRESHOLD
#             ):

#                 tracked_players.append({

#                     "cx": cx,

#                     "cy": cy,

#                     "bbox": (
#                         x1,
#                         y1,
#                         x2,
#                         y2
#                     ),

#                     "track_id": track_id,

#                     "area": (
#                         (x2 - x1)
#                         *
#                         (y2 - y1)
#                     )
#                 })

#             # =========================================
#             # BALL DETECTION
#             # =========================================

#             elif (

#                 cls == self.CLASS_SPORTS_BALL

#                 and

#                 conf >= self.BALL_CONFIDENCE_THRESHOLD
#             ):

#                 ball_detected = {

#                     "cx": cx,

#                     "cy": cy,

#                     "bbox": (
#                         x1,
#                         y1,
#                         x2,
#                         y2
#                     ),

#                     "track_id": track_id
#                 }

#         # =========================================
#         # SELECT TOP 2 PLAYERS BY AREA
#         # =========================================

#         tracked_players.sort(

#             key=lambda d: d["area"],

#             reverse=True
#         )

#         selected = tracked_players[
#             :self.MAX_PLAYERS
#         ]

#         selected.sort(
#             key=lambda d: d["cy"],
#             reverse=True
#         )

#         # =========================================
#         # REGISTER NEW STABLE IDs
#         # Only first 2 unique track_ids are kept
#         # =========================================

#         for player in selected:

#             tid = player["track_id"]

#             if (
#                 tid != -1
#                 and tid not in self.player_id_map
#                 and len(self.player_id_map) < 2
#             ):

#                 self.player_id_map[tid] = (
#                     f"P{self.next_player_slot}"
#                 )

#                 self.next_player_slot += 1

#                 self.log(
#                     f"🎾 Registered "
#                     f"{self.player_id_map[tid]} "
#                     f"→ ByteTrack ID {tid}"
#                 )

#         # =========================================
#         # FILTER: ONLY REGISTERED PLAYERS
#         # Ignores referees, ball boys, crowd, etc.
#         # =========================================

#         selected = [
#             p for p in selected
#             if p["track_id"] in self.player_id_map
#         ]

#         # =========================================
#         # ASSIGN PLAYERS USING STABLE MAP
#         # =========================================

#         for player in selected:

#             slot = self.player_id_map[
#                 player["track_id"]
#             ]

#             if slot == "P1":

#                 self._assign_player(

#                     player,

#                     f"P1-ID:{player['track_id']}",

#                     (0, 255, 0),

#                     self.player1_positions,

#                     self.p1_trajectory_window,

#                     self.p1_zone_stats,

#                     self.p1_speeds,

#                     annotated
#                 )

#             else:

#                 self._assign_player(

#                     player,

#                     f"P2-ID:{player['track_id']}",

#                     (255, 0, 0),

#                     self.player2_positions,

#                     self.p2_trajectory_window,

#                     self.p2_zone_stats,

#                     self.p2_speeds,

#                     annotated
#                 )

#         # =========================================
#         # BALL TRACKING
#         # =========================================

#         if ball_detected:

#             bx = ball_detected["cx"]

#             by = ball_detected["cy"]

#             x1, y1, x2, y2 = (
#                 ball_detected["bbox"]
#             )

#             self.ball_positions.append(
#                 (bx, by)
#             )

#             # BALL BOX

#             cv2.rectangle(

#                 annotated,

#                 (x1, y1),

#                 (x2, y2),

#                 (0, 255, 255),

#                 2
#             )

#             # BALL CENTER

#             cv2.circle(

#                 annotated,

#                 (bx, by),

#                 6,

#                 (0, 255, 255),

#                 -1
#             )

#             # BALL LABEL

#             cv2.putText(

#                 annotated,

#                 f"BALL-ID:{ball_detected['track_id']}",

#                 (x1, y1 - 10),

#                 cv2.FONT_HERSHEY_SIMPLEX,

#                 0.6,

#                 (0, 255, 255),

#                 2
#             )

#             # =========================================
#             # BALL SPEED
#             # =========================================

#             if len(self.ball_positions) >= 2:

#                 prev_x, prev_y = (
#                     self.ball_positions[-2]
#                 )

#                 speed = np.sqrt(

#                     (bx - prev_x) ** 2 +

#                     (by - prev_y) ** 2
#                 )

#                 self.ball_speeds.append(speed)

#                 cv2.putText(

#                     annotated,

#                     f"Ball Speed: {speed:.2f}",

#                     (20, 40),

#                     cv2.FONT_HERSHEY_SIMPLEX,

#                     0.8,

#                     (0, 255, 255),

#                     2
#                 )

#         return annotated

#     # =========================================
#     # PLAYER ASSIGNMENT
#     # =========================================

#     def _assign_player(
#         self,
#         player_data,
#         label,
#         color,
#         pos_list,
#         trajectory_window,
#         stats,
#         speeds,
#         frame
#     ):

#         cx = player_data["cx"]

#         cy = player_data["cy"]

#         x1, y1, x2, y2 = (
#             player_data["bbox"]
#         )

#         # SAVE POSITION

#         pos_list.append((cx, cy))

#         trajectory_window.append(
#             (cx, cy)
#         )

#         # =========================================
#         # SPEED
#         # =========================================

#         if len(trajectory_window) >= 2:

#             prev_x, prev_y = (
#                 trajectory_window[-2]
#             )

#             speed = np.sqrt(

#                 (cx - prev_x) ** 2 +

#                 (cy - prev_y) ** 2
#             )

#             speeds.append(speed)

#         # =========================================
#         # ZONE ANALYSIS
#         # =========================================

#         if cy > self.height * 0.8:

#             stats["baseline"] += 1

#         elif cy < self.height * 0.4:

#             stats["net"] += 1

#         else:

#             stats["mid"] += 1

#         # =========================================
#         # DRAW PLAYER
#         # =========================================

#         cv2.rectangle(

#             frame,

#             (x1, y1),

#             (x2, y2),

#             color,

#             2
#         )

#         cv2.circle(

#             frame,

#             (cx, cy),

#             5,

#             color,

#             -1
#         )

#         cv2.putText(

#             frame,

#             label,

#             (x1, y1 - 10),

#             cv2.FONT_HERSHEY_SIMPLEX,

#             0.6,

#             color,

#             2
#         )

#     # =========================================
#     # HEATMAPS
#     # =========================================

#     def _generate_heatmaps(self):

#         for name, positions in [

#             ("P1", self.player1_positions),

#             ("P2", self.player2_positions)
#         ]:

#             if not positions:
#                 continue

#             heatmap = np.zeros(

#                 (self.height, self.width),

#                 dtype=np.float32
#             )

#             for x, y in positions:

#                 if (
#                     0 <= x < self.width
#                     and
#                     0 <= y < self.height
#                 ):

#                     heatmap[y, x] += 1

#             heatmap = cv2.GaussianBlur(

#                 heatmap,

#                 (
#                     self.HEATMAP_BLUR_KERNEL,
#                     self.HEATMAP_BLUR_KERNEL
#                 ),

#                 0
#             )

#             if heatmap.max() > 0:

#                 heatmap /= heatmap.max()

#             plt.figure(figsize=(10, 6))

#             plt.imshow(
#                 heatmap,
#                 cmap="hot"
#             )

#             plt.title(
#                 f"Heatmap - {name}"
#             )

#             plt.axis("off")

#             save_path = os.path.join(

#                 self.output_dir,

#                 f"heatmap_{name}_{self.ts}.png"
#             )

#             plt.savefig(save_path)

#             plt.close()

#     # =========================================
#     # TRAJECTORIES
#     # =========================================

#     def _generate_trajectories(self):

#         plt.figure(figsize=(12, 8))

#         for positions, color, label in [

#             (
#                 self.player1_positions,
#                 "lime",
#                 "P1"
#             ),

#             (
#                 self.player2_positions,
#                 "red",
#                 "P2"
#             )
#         ]:

#             if len(positions) > 1:

#                 xs, ys = zip(*positions)

#                 plt.plot(
#                     xs,
#                     ys,
#                     color=color,
#                     label=label
#                 )

#         plt.gca().invert_yaxis()

#         plt.legend()

#         plt.title("Player Trajectories")

#         save_path = os.path.join(

#             self.output_dir,

#             f"trajectories_{self.ts}.png"
#         )

#         plt.savefig(save_path)

#         plt.close()

#     # =========================================
#     # BALL TRAJECTORY
#     # =========================================

#     def _generate_ball_trajectory(self):

#         if not self.ball_positions:
#             return

#         plt.figure(figsize=(12, 8))

#         xs, ys = zip(*self.ball_positions)

#         plt.scatter(

#             xs,

#             ys,

#             c=range(len(xs)),

#             cmap="viridis",

#             s=10
#         )

#         plt.gca().invert_yaxis()

#         plt.title("Ball Trajectory")

#         save_path = os.path.join(

#             self.output_dir,

#             f"ball_trajectory_{self.ts}.png"
#         )

#         plt.savefig(save_path)

#         plt.close()

#     # =========================================
#     # ANALYSIS REPORT
#     # =========================================

#     def _generate_analysis_report(self):

#         self.log(
#             "📊 Generating analysis report..."
#         )

#         # =========================================
#         # JSON REPORT
#         # =========================================

#         stats = {

#             "frames_processed":
#                 self.frame_count,

#             "ball_detections":
#                 len(self.ball_positions),

#             "player1": {

#                 "positions_tracked":
#                     len(self.player1_positions),

#                 "avg_speed": (
#                     round(
#                         sum(self.p1_speeds)
#                         / len(self.p1_speeds),
#                         2
#                     )
#                     if self.p1_speeds else 0
#                 ),

#                 "max_speed": (
#                     round(max(self.p1_speeds), 2)
#                     if self.p1_speeds else 0
#                 ),

#                 "play_style":
#                     self._interpret_style(
#                         self.p1_zone_stats
#                     ),

#                 "zone_stats":
#                     self.p1_zone_stats
#             },

#             "player2": {

#                 "positions_tracked":
#                     len(self.player2_positions),

#                 "avg_speed": (
#                     round(
#                         sum(self.p2_speeds)
#                         / len(self.p2_speeds),
#                         2
#                     )
#                     if self.p2_speeds else 0
#                 ),

#                 "max_speed": (
#                     round(max(self.p2_speeds), 2)
#                     if self.p2_speeds else 0
#                 ),

#                 "play_style":
#                     self._interpret_style(
#                         self.p2_zone_stats
#                     ),

#                 "zone_stats":
#                     self.p2_zone_stats
#             },

#             "ball": {

#                 "total_detections":
#                     len(self.ball_positions),

#                 "avg_speed": (
#                     round(
#                         sum(self.ball_speeds)
#                         / len(self.ball_speeds),
#                         2
#                     )
#                     if self.ball_speeds else 0
#                 ),

#                 "max_speed": (
#                     round(max(self.ball_speeds), 2)
#                     if self.ball_speeds else 0
#                 )
#             }
#         }

#         report_path = os.path.join(

#             self.output_dir,

#             f"analysis_{self.ts}.json"
#         )

#         with open(
#             report_path,
#             "w",
#             encoding="utf-8"
#         ) as f:

#             json.dump(

#                 stats,

#                 f,

#                 indent=4,

#                 ensure_ascii=False
#             )

#         # =========================================
#         # TXT SUMMARY
#         # =========================================

#         summary_path = os.path.join(

#             self.output_dir,

#             f"summary_{self.ts}.txt"
#         )

#         with open(
#             summary_path,
#             "w",
#             encoding="utf-8"
#         ) as f:

#             f.write(
#                 "TENNIS ANALYTICS SUMMARY\n"
#             )

#             f.write("=" * 40 + "\n\n")

#             f.write(
#                 f"Frames Processed : "
#                 f"{self.frame_count}\n\n"
#             )

#             # PLAYER 1

#             f.write("Player 1:\n")

#             f.write("-" * 20 + "\n")

#             f.write(
#                 f"  Positions Tracked : "
#                 f"{len(self.player1_positions)}\n"
#             )

#             f.write(
#                 f"  Avg Speed         : "
#                 + (
#                     f"{sum(self.p1_speeds)/len(self.p1_speeds):.2f}\n"
#                     if self.p1_speeds
#                     else "N/A\n"
#                 )
#             )

#             f.write(
#                 f"  Max Speed         : "
#                 + (
#                     f"{max(self.p1_speeds):.2f}\n"
#                     if self.p1_speeds
#                     else "N/A\n"
#                 )
#             )

#             f.write(
#                 f"  Play Style        : "
#                 f"{self._interpret_style(self.p1_zone_stats)}\n"
#             )

#             f.write(
#                 f"  Zone Stats        : "
#                 f"{self.p1_zone_stats}\n\n"
#             )

#             # PLAYER 2

#             f.write("Player 2:\n")

#             f.write("-" * 20 + "\n")

#             f.write(
#                 f"  Positions Tracked : "
#                 f"{len(self.player2_positions)}\n"
#             )

#             f.write(
#                 f"  Avg Speed         : "
#                 + (
#                     f"{sum(self.p2_speeds)/len(self.p2_speeds):.2f}\n"
#                     if self.p2_speeds
#                     else "N/A\n"
#                 )
#             )

#             f.write(
#                 f"  Max Speed         : "
#                 + (
#                     f"{max(self.p2_speeds):.2f}\n"
#                     if self.p2_speeds
#                     else "N/A\n"
#                 )
#             )

#             f.write(
#                 f"  Play Style        : "
#                 f"{self._interpret_style(self.p2_zone_stats)}\n"
#             )

#             f.write(
#                 f"  Zone Stats        : "
#                 f"{self.p2_zone_stats}\n\n"
#             )

#             # BALL

#             f.write("Ball:\n")

#             f.write("-" * 20 + "\n")

#             f.write(
#                 f"  Total Detections  : "
#                 f"{len(self.ball_positions)}\n"
#             )

#             f.write(
#                 f"  Avg Speed         : "
#                 + (
#                     f"{sum(self.ball_speeds)/len(self.ball_speeds):.2f}\n"
#                     if self.ball_speeds
#                     else "N/A\n"
#                 )
#             )

#             f.write(
#                 f"  Max Speed         : "
#                 + (
#                     f"{max(self.ball_speeds):.2f}\n"
#                     if self.ball_speeds
#                     else "N/A\n"
#                 )
#             )

#         self.log(
#             f"✅ Reports saved to "
#             f"{self.output_dir}"
#         )

#     # =========================================
#     # STYLE INTERPRETATION
#     # =========================================

#     def _interpret_style(self, stats):

#         total = sum(stats.values())

#         if total == 0:
#             return "N/A"

#         if stats["net"] / total > 0.35:

#             return "Aggressive Net-Rusher"

#         if stats["baseline"] / total > 0.6:

#             return "Defensive Baseliner"

#         return "Balanced"

#     # =========================================
#     # SAVE RAW DATA
#     # =========================================

#     def _save_raw_data(self):

#         save_path = os.path.join(

#             self.output_dir,

#             f"raw_data_{self.ts}.json"
#         )

#         data = {

#             "player1_positions":
#                 self.player1_positions,

#             "player2_positions":
#                 self.player2_positions,

#             "ball_positions":
#                 self.ball_positions
#         }

#         with open(
#             save_path,
#             "w",
#             encoding="utf-8"
#         ) as f:

#             json.dump(
#                 data,
#                 f,
#                 ensure_ascii=False
#             )

"""
Analyzer Module - Core AI Pipeline (YOLOv8 Tracking Version)
AIE 501 - Sports Analytics using AI (Tennis)

Author: Walaa Soudy

FINAL FIXED VERSION
✔ Real YOLOv8 ByteTrack IDs
✔ Stable Player ID Tracking (P1/P2 never swap)
✔ Ball Detection Visible
✔ Ball Bounding Box
✔ Ball Speed Estimation
✔ Heatmaps
✔ Movement Coverage Analysis
✔ Tactical Analysis (Enhanced)
✔ Score Estimation (Bonus)
✔ UTF-8 Safe Reports
✔ Trajectories
✔ Processed Video Export
✔ Fixed AttributeError
"""

import cv2
import numpy as np
import os
import json

from datetime import datetime
from collections import deque

from ultralytics import YOLO

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


class SportsAnalyzer:

    # =========================================
    # YOLO CLASSES
    # =========================================

    CLASS_PERSON = 0
    CLASS_SPORTS_BALL = 32

    # =========================================
    # CONFIG
    # =========================================

    CONFIDENCE_THRESHOLD = 0.5

    # LOWERED FOR TENNIS BALLS
    BALL_CONFIDENCE_THRESHOLD = 0.10

    MAX_PLAYERS = 2

    HEATMAP_BLUR_KERNEL = 61

    TRAJECTORY_WINDOW = 50

    # =========================================
    # INIT
    # =========================================

    def __init__(
        self,
        video_path,
        output_dir,
        options,
        log_callback=None,
        progress_callback=None,
        stop_flag=None
    ):

        self.video_path = video_path

        self.output_dir = output_dir

        self.options = options

        self.log = log_callback or print

        self.set_progress = (
            progress_callback or (lambda v: None)
        )

        self.should_stop = (
            stop_flag or (lambda: False)
        )

        os.makedirs(
            self.output_dir,
            exist_ok=True
        )

        # =========================================
        # LOAD MODEL
        # =========================================

        try:

            # BIGGER MODEL = BETTER BALL DETECTION
            self.model = YOLO("yolov8m.pt")

            self.log(
                "✅ YOLOv8 model loaded successfully"
            )

        except Exception as e:

            self.log(
                f"❌ Failed to load YOLO model: {e}"
            )

            raise

        # =========================================
        # TRACKING DATA
        # =========================================

        self.player1_positions = []

        self.player2_positions = []

        self.ball_positions = []

        self.ball_speeds = []

        # =========================================
        # TRAJECTORY WINDOWS
        # =========================================

        self.p1_trajectory_window = deque(
            maxlen=self.TRAJECTORY_WINDOW
        )

        self.p2_trajectory_window = deque(
            maxlen=self.TRAJECTORY_WINDOW
        )

        # =========================================
        # ZONE STATS
        # =========================================

        self.p1_zone_stats = {
            "baseline": 0,
            "net": 0,
            "mid": 0
        }

        self.p2_zone_stats = {
            "baseline": 0,
            "net": 0,
            "mid": 0
        }

        # =========================================
        # SPEED DATA
        # =========================================

        self.p1_speeds = []

        self.p2_speeds = []

        # =========================================
        # STABLE PLAYER ID MAP
        # =========================================

        # Maps ByteTrack ID -> "P1" or "P2"
        # Once assigned, never changes
        self.player_id_map = {}

        self.next_player_slot = 1

        # =========================================
        # SCORE ESTIMATION (BONUS)
        # =========================================

        self.p1_score = 0

        self.p2_score = 0

        # Track which half ball was last seen in
        self.last_ball_side = None

        # Cooldown to avoid double-counting
        self.score_cooldown = 0

        self.score_events = []

        # =========================================
        # VIDEO INFO
        # =========================================

        self.frame_count = 0

        self.fps = 30

        self.width = 0

        self.height = 0

        self.ts = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

    # =========================================
    # MAIN RUN
    # =========================================

    def run(self):

        self.log("📹 Opening video...")

        cap = cv2.VideoCapture(
            self.video_path
        )

        if not cap.isOpened():

            raise IOError(
                f"Cannot open video: {self.video_path}"
            )

        self.fps = (
            cap.get(cv2.CAP_PROP_FPS)
            or 30
        )

        self.width = int(
            cap.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )

        self.height = int(
            cap.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )

        # =========================================
        # COURT ROI
        # =========================================

        self.court_roi_y = [

            int(self.height * 0.1),

            int(self.height * 0.95)
        ]

        max_frames = self.options.get(
            "max_frames",
            500
        )

        video_writer = None

        # =========================================
        # SAVE VIDEO
        # =========================================

        if self.options.get("save_video"):

            out_path = os.path.join(

                self.output_dir,

                f"processed_{self.ts}.avi"
            )

            fourcc = cv2.VideoWriter_fourcc(
                *"XVID"
            )

            video_writer = cv2.VideoWriter(

                out_path,

                fourcc,

                self.fps,

                (
                    self.width,
                    self.height
                )
            )

        processed = 0

        # =========================================
        # VIDEO LOOP
        # =========================================

        while processed < max_frames:

            if self.should_stop():
                break

            ret, frame = cap.read()

            if not ret:
                break

            annotated = self._process_frame(
                frame
            )

            if video_writer:

                video_writer.write(
                    annotated
                )

            processed += 1

            self.frame_count = processed

            if processed % 30 == 0:

                progress = (
                    processed / max_frames
                ) * 70

                self.set_progress(progress)

                self.log(

                    f"⏱ Processed "
                    f"{processed}/{max_frames} frames"
                )

        cap.release()

        if video_writer:
            video_writer.release()

        # =========================================
        # OUTPUTS
        # =========================================

        if self.options.get("heatmap"):
            self._generate_heatmaps()

        if self.options.get("trajectory"):
            self._generate_trajectories()

        if self.options.get("ball"):
            self._generate_ball_trajectory()

        if self.options.get("analysis"):
            self._generate_analysis_report()

        self._save_raw_data()

        self.set_progress(100)

        self.log(
            "✅ All outputs generated successfully"
        )

    # =========================================
    # FRAME PROCESSING
    # =========================================

    def _process_frame(self, frame):

        annotated = frame.copy()

        # =========================================
        # YOLO TRACKING
        # =========================================

        results = self.model.track(

            frame,

            persist=True,

            tracker="bytetrack.yaml",

            verbose=False
        )[0]

        tracked_players = []

        ball_detected = None

        # =========================================
        # DETECTION LOOP
        # =========================================

        for box in results.boxes:

            cls = int(box.cls[0])

            conf = float(box.conf[0])

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            cx = (x1 + x2) // 2

            cy = (y1 + y2) // 2

            # ROI FILTER

            if (
                cy < self.court_roi_y[0]
                or
                cy > self.court_roi_y[1]
            ):
                continue

            # =========================================
            # TRACK ID
            # =========================================

            track_id = -1

            if box.id is not None:

                track_id = int(
                    box.id[0]
                )

            # =========================================
            # PLAYER DETECTION
            # =========================================

            if (

                cls == self.CLASS_PERSON

                and

                conf >= self.CONFIDENCE_THRESHOLD
            ):

                tracked_players.append({

                    "cx": cx,

                    "cy": cy,

                    "bbox": (
                        x1,
                        y1,
                        x2,
                        y2
                    ),

                    "track_id": track_id,

                    "area": (
                        (x2 - x1)
                        *
                        (y2 - y1)
                    )
                })

            # =========================================
            # BALL DETECTION
            # =========================================

            elif (

                cls == self.CLASS_SPORTS_BALL

                and

                conf >= self.BALL_CONFIDENCE_THRESHOLD
            ):

                ball_detected = {

                    "cx": cx,

                    "cy": cy,

                    "bbox": (
                        x1,
                        y1,
                        x2,
                        y2
                    ),

                    "track_id": track_id
                }

        # =========================================
        # SELECT TOP 2 PLAYERS BY AREA
        # =========================================

        tracked_players.sort(

            key=lambda d: d["area"],

            reverse=True
        )

        selected = tracked_players[
            :self.MAX_PLAYERS
        ]

        selected.sort(
            key=lambda d: d["cy"],
            reverse=True
        )

        # =========================================
        # REGISTER NEW STABLE IDs
        # Only first 2 unique track_ids are kept
        # =========================================

        for player in selected:

            tid = player["track_id"]

            if (
                tid != -1
                and tid not in self.player_id_map
                and len(self.player_id_map) < 2
            ):

                self.player_id_map[tid] = (
                    f"P{self.next_player_slot}"
                )

                self.next_player_slot += 1

                self.log(
                    f"🎾 Registered "
                    f"{self.player_id_map[tid]} "
                    f"→ ByteTrack ID {tid}"
                )

        # =========================================
        # FILTER: ONLY REGISTERED PLAYERS
        # Ignores referees, ball boys, crowd, etc.
        # =========================================

        selected = [
            p for p in selected
            if p["track_id"] in self.player_id_map
        ]

        # =========================================
        # ASSIGN PLAYERS USING STABLE MAP
        # =========================================

        for player in selected:

            slot = self.player_id_map[
                player["track_id"]
            ]

            if slot == "P1":

                self._assign_player(

                    player,

                    f"P1-ID:{player['track_id']}",

                    (0, 255, 0),

                    self.player1_positions,

                    self.p1_trajectory_window,

                    self.p1_zone_stats,

                    self.p1_speeds,

                    annotated
                )

            else:

                self._assign_player(

                    player,

                    f"P2-ID:{player['track_id']}",

                    (255, 0, 0),

                    self.player2_positions,

                    self.p2_trajectory_window,

                    self.p2_zone_stats,

                    self.p2_speeds,

                    annotated
                )

        # =========================================
        # BALL TRACKING
        # =========================================

        if ball_detected:

            bx = ball_detected["cx"]

            by = ball_detected["cy"]

            x1, y1, x2, y2 = (
                ball_detected["bbox"]
            )

            self.ball_positions.append(
                (bx, by)
            )

            # TRACK WHICH HALF THE BALL IS IN
            # top half = P2 side, bottom = P1 side

            mid_y = self.height // 2

            if by < mid_y:
                self.last_ball_side = "P2"
            else:
                self.last_ball_side = "P1"

            # BALL BOX

            cv2.rectangle(

                annotated,

                (x1, y1),

                (x2, y2),

                (0, 255, 255),

                2
            )

            # BALL CENTER

            cv2.circle(

                annotated,

                (bx, by),

                6,

                (0, 255, 255),

                -1
            )

            # BALL LABEL

            cv2.putText(

                annotated,

                f"BALL-ID:{ball_detected['track_id']}",

                (x1, y1 - 10),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (0, 255, 255),

                2
            )

            # =========================================
            # BALL SPEED
            # =========================================

            if len(self.ball_positions) >= 2:

                prev_x, prev_y = (
                    self.ball_positions[-2]
                )

                speed = np.sqrt(

                    (bx - prev_x) ** 2 +

                    (by - prev_y) ** 2
                )

                self.ball_speeds.append(speed)

                cv2.putText(

                    annotated,

                    f"Ball Speed: {speed:.2f}",

                    (20, 40),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.8,

                    (0, 255, 255),

                    2
                )

            # =========================================
            # SCORE ESTIMATION (BONUS)
            # =========================================

            self._check_scoring_event(
                bx,
                by,
                annotated
            )

        # =========================================
        # DRAW SCORE ON FRAME
        # =========================================

        cv2.putText(

            annotated,

            f"P1: {self.p1_score}  |  P2: {self.p2_score}",

            (20, 80),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.9,

            (255, 255, 255),

            2
        )

        # SCORE COOLDOWN COUNTDOWN

        if self.score_cooldown > 0:
            self.score_cooldown -= 1

        return annotated

    # =========================================
    # SCORE ESTIMATION (BONUS)
    # =========================================

    def _check_scoring_event(
        self,
        bx,
        by,
        frame
    ):
        """
        Estimate a scoring event when the ball
        exits the court ROI boundaries.

        Logic:
        - Ball exits top boundary  → P1 scores
        - Ball exits bottom boundary → P2 scores
        - Ball exits left/right → opposite side scores
        - Cooldown prevents double-counting
        """

        if self.score_cooldown > 0:
            return

        margin = 15

        scored = False

        point_for = None

        # BALL EXITS TOP → P1 SCORES

        if by < self.court_roi_y[0] + margin:

            self.p1_score += 1

            point_for = "P1"

            scored = True

        # BALL EXITS BOTTOM → P2 SCORES

        elif by > self.court_roi_y[1] - margin:

            self.p2_score += 1

            point_for = "P2"

            scored = True

        # BALL EXITS LEFT OR RIGHT SIDE

        elif (
            bx < margin
            or
            bx > self.width - margin
        ):

            # Award point to opposite side

            if self.last_ball_side == "P1":

                self.p2_score += 1

                point_for = "P2"

            else:

                self.p1_score += 1

                point_for = "P1"

            scored = True

        if scored and point_for:

            # ~2 seconds cooldown

            self.score_cooldown = int(
                self.fps * 2
            )

            self.score_events.append({

                "frame": self.frame_count,

                "point_for": point_for,

                "p1_total": self.p1_score,

                "p2_total": self.p2_score
            })

            self.log(
                f"🎯 Point for {point_for}! "
                f"Score → P1:{self.p1_score} "
                f"P2:{self.p2_score}"
            )

            # FLASH POINT TEXT ON FRAME

            cv2.putText(

                frame,

                f"POINT → {point_for}!",

                (
                    self.width // 2 - 120,
                    self.height // 2
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                1.5,

                (0, 255, 255),

                3
            )

    # =========================================
    # PLAYER ASSIGNMENT
    # =========================================

    def _assign_player(
        self,
        player_data,
        label,
        color,
        pos_list,
        trajectory_window,
        stats,
        speeds,
        frame
    ):

        cx = player_data["cx"]

        cy = player_data["cy"]

        x1, y1, x2, y2 = (
            player_data["bbox"]
        )

        # SAVE POSITION

        pos_list.append((cx, cy))

        trajectory_window.append(
            (cx, cy)
        )

        # =========================================
        # SPEED
        # =========================================

        if len(trajectory_window) >= 2:

            prev_x, prev_y = (
                trajectory_window[-2]
            )

            speed = np.sqrt(

                (cx - prev_x) ** 2 +

                (cy - prev_y) ** 2
            )

            speeds.append(speed)

        # =========================================
        # ZONE ANALYSIS
        # =========================================

        if cy > self.height * 0.8:

            stats["baseline"] += 1

        elif cy < self.height * 0.4:

            stats["net"] += 1

        else:

            stats["mid"] += 1

        # =========================================
        # DRAW PLAYER
        # =========================================

        cv2.rectangle(

            frame,

            (x1, y1),

            (x2, y2),

            color,

            2
        )

        cv2.circle(

            frame,

            (cx, cy),

            5,

            color,

            -1
        )

        cv2.putText(

            frame,

            label,

            (x1, y1 - 10),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            color,

            2
        )

    # =========================================
    # MOVEMENT COVERAGE
    # =========================================

    def _calculate_coverage(self, positions):
        """
        Calculate what percentage of the court
        area the player covered during the match.
        Uses bounding box of all visited positions.
        """

        if len(positions) < 2:
            return 0.0

        xs = [p[0] for p in positions]

        ys = [p[1] for p in positions]

        coverage_area = (
            (max(xs) - min(xs))
            *
            (max(ys) - min(ys))
        )

        court_area = self.width * self.height

        if court_area == 0:
            return 0.0

        return round(
            (coverage_area / court_area) * 100,
            2
        )

    # =========================================
    # HEATMAPS
    # =========================================

    def _generate_heatmaps(self):

        for name, positions in [

            ("P1", self.player1_positions),

            ("P2", self.player2_positions)
        ]:

            if not positions:
                continue

            heatmap = np.zeros(

                (self.height, self.width),

                dtype=np.float32
            )

            for x, y in positions:

                if (
                    0 <= x < self.width
                    and
                    0 <= y < self.height
                ):

                    heatmap[y, x] += 1

            heatmap = cv2.GaussianBlur(

                heatmap,

                (
                    self.HEATMAP_BLUR_KERNEL,
                    self.HEATMAP_BLUR_KERNEL
                ),

                0
            )

            if heatmap.max() > 0:

                heatmap /= heatmap.max()

            plt.figure(figsize=(10, 6))

            plt.imshow(
                heatmap,
                cmap="hot"
            )

            plt.title(
                f"Heatmap - {name}"
            )

            plt.axis("off")

            save_path = os.path.join(

                self.output_dir,

                f"heatmap_{name}_{self.ts}.png"
            )

            plt.savefig(save_path)

            plt.close()

    # =========================================
    # TRAJECTORIES
    # =========================================

    def _generate_trajectories(self):

        plt.figure(figsize=(12, 8))

        for positions, color, label in [

            (
                self.player1_positions,
                "lime",
                "P1"
            ),

            (
                self.player2_positions,
                "red",
                "P2"
            )
        ]:

            if len(positions) > 1:

                xs, ys = zip(*positions)

                plt.plot(
                    xs,
                    ys,
                    color=color,
                    label=label
                )

        plt.gca().invert_yaxis()

        plt.legend()

        plt.title("Player Trajectories")

        save_path = os.path.join(

            self.output_dir,

            f"trajectories_{self.ts}.png"
        )

        plt.savefig(save_path)

        plt.close()

    # =========================================
    # BALL TRAJECTORY
    # =========================================

    def _generate_ball_trajectory(self):

        if not self.ball_positions:
            return

        plt.figure(figsize=(12, 8))

        xs, ys = zip(*self.ball_positions)

        plt.scatter(

            xs,

            ys,

            c=range(len(xs)),

            cmap="viridis",

            s=10
        )

        plt.gca().invert_yaxis()

        plt.title("Ball Trajectory")

        save_path = os.path.join(

            self.output_dir,

            f"ball_trajectory_{self.ts}.png"
        )

        plt.savefig(save_path)

        plt.close()

    # =========================================
    # ANALYSIS REPORT
    # =========================================

    def _generate_analysis_report(self):

        self.log(
            "📊 Generating analysis report..."
        )

        # =========================================
        # JSON REPORT
        # =========================================

        stats = {

            "frames_processed":
                self.frame_count,

            "ball_detections":
                len(self.ball_positions),

            "player1": {

                "positions_tracked":
                    len(self.player1_positions),

                "movement_coverage_%":
                    self._calculate_coverage(
                        self.player1_positions
                    ),

                "avg_speed": (
                    round(
                        sum(self.p1_speeds)
                        / len(self.p1_speeds),
                        2
                    )
                    if self.p1_speeds else 0
                ),

                "max_speed": (
                    round(max(self.p1_speeds), 2)
                    if self.p1_speeds else 0
                ),

                "play_style":
                    self._interpret_style(
                        self.p1_zone_stats
                    ),

                "zone_stats":
                    self.p1_zone_stats,

                "estimated_score":
                    self.p1_score
            },

            "player2": {

                "positions_tracked":
                    len(self.player2_positions),

                "movement_coverage_%":
                    self._calculate_coverage(
                        self.player2_positions
                    ),

                "avg_speed": (
                    round(
                        sum(self.p2_speeds)
                        / len(self.p2_speeds),
                        2
                    )
                    if self.p2_speeds else 0
                ),

                "max_speed": (
                    round(max(self.p2_speeds), 2)
                    if self.p2_speeds else 0
                ),

                "play_style":
                    self._interpret_style(
                        self.p2_zone_stats
                    ),

                "zone_stats":
                    self.p2_zone_stats,

                "estimated_score":
                    self.p2_score
            },

            "ball": {

                "total_detections":
                    len(self.ball_positions),

                "avg_speed": (
                    round(
                        sum(self.ball_speeds)
                        / len(self.ball_speeds),
                        2
                    )
                    if self.ball_speeds else 0
                ),

                "max_speed": (
                    round(max(self.ball_speeds), 2)
                    if self.ball_speeds else 0
                )
            },

            "score_events":
                self.score_events
        }

        report_path = os.path.join(

            self.output_dir,

            f"analysis_{self.ts}.json"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(

                stats,

                f,

                indent=4,

                ensure_ascii=False
            )

        # =========================================
        # TXT SUMMARY
        # =========================================

        summary_path = os.path.join(

            self.output_dir,

            f"summary_{self.ts}.txt"
        )

        with open(
            summary_path,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                "TENNIS ANALYTICS SUMMARY\n"
            )

            f.write("=" * 40 + "\n\n")

            f.write(
                f"Frames Processed  : "
                f"{self.frame_count}\n\n"
            )

            # ESTIMATED SCORE

            f.write("Estimated Score:\n")

            f.write("-" * 20 + "\n")

            f.write(
                f"  Player 1          : "
                f"{self.p1_score} pts\n"
            )

            f.write(
                f"  Player 2          : "
                f"{self.p2_score} pts\n\n"
            )

            # PLAYER 1

            f.write("Player 1:\n")

            f.write("-" * 20 + "\n")

            f.write(
                f"  Positions Tracked : "
                f"{len(self.player1_positions)}\n"
            )

            f.write(
                f"  Movement Coverage : "
                f"{self._calculate_coverage(self.player1_positions)}%\n"
            )

            f.write(
                f"  Avg Speed         : "
                + (
                    f"{sum(self.p1_speeds)/len(self.p1_speeds):.2f}\n"
                    if self.p1_speeds
                    else "N/A\n"
                )
            )

            f.write(
                f"  Max Speed         : "
                + (
                    f"{max(self.p1_speeds):.2f}\n"
                    if self.p1_speeds
                    else "N/A\n"
                )
            )

            f.write(
                f"  Play Style        : "
                f"{self._interpret_style(self.p1_zone_stats)}\n"
            )

            f.write(
                f"  Zone Stats        : "
                f"{self.p1_zone_stats}\n\n"
            )

            # PLAYER 2

            f.write("Player 2:\n")

            f.write("-" * 20 + "\n")

            f.write(
                f"  Positions Tracked : "
                f"{len(self.player2_positions)}\n"
            )

            f.write(
                f"  Movement Coverage : "
                f"{self._calculate_coverage(self.player2_positions)}%\n"
            )

            f.write(
                f"  Avg Speed         : "
                + (
                    f"{sum(self.p2_speeds)/len(self.p2_speeds):.2f}\n"
                    if self.p2_speeds
                    else "N/A\n"
                )
            )

            f.write(
                f"  Max Speed         : "
                + (
                    f"{max(self.p2_speeds):.2f}\n"
                    if self.p2_speeds
                    else "N/A\n"
                )
            )

            f.write(
                f"  Play Style        : "
                f"{self._interpret_style(self.p2_zone_stats)}\n"
            )

            f.write(
                f"  Zone Stats        : "
                f"{self.p2_zone_stats}\n\n"
            )

            # BALL

            f.write("Ball:\n")

            f.write("-" * 20 + "\n")

            f.write(
                f"  Total Detections  : "
                f"{len(self.ball_positions)}\n"
            )

            f.write(
                f"  Avg Speed         : "
                + (
                    f"{sum(self.ball_speeds)/len(self.ball_speeds):.2f}\n"
                    if self.ball_speeds
                    else "N/A\n"
                )
            )

            f.write(
                f"  Max Speed         : "
                + (
                    f"{max(self.ball_speeds):.2f}\n"
                    if self.ball_speeds
                    else "N/A\n"
                )
            )

        self.log(
            f"✅ Reports saved to "
            f"{self.output_dir}"
        )

    # =========================================
    # STYLE INTERPRETATION (ENHANCED)
    # =========================================

    def _interpret_style(self, stats):
        """
        Classify player tactical style based on
        zone distribution throughout the match.
        """

        total = sum(stats.values())

        if total == 0:
            return "N/A"

        net_ratio = (
            stats["net"] / total
        )

        baseline_ratio = (
            stats["baseline"] / total
        )

        mid_ratio = (
            stats["mid"] / total
        )

        if net_ratio > 0.35:

            return (
                "Aggressive Net-Rusher — "
                "frequently attacks near the net"
            )

        if baseline_ratio > 0.6:

            return (
                "Defensive Baseliner — "
                "stays back and plays long rallies"
            )

        if mid_ratio > 0.5:

            return (
                "All-Court Player — "
                "controls mid-court effectively"
            )

        return (
            "Balanced — "
            "adapts position based on situation"
        )

    # =========================================
    # SAVE RAW DATA
    # =========================================

    def _save_raw_data(self):

        save_path = os.path.join(

            self.output_dir,

            f"raw_data_{self.ts}.json"
        )

        data = {

            "player1_positions":
                self.player1_positions,

            "player2_positions":
                self.player2_positions,

            "ball_positions":
                self.ball_positions,

            "score_events":
                self.score_events,

            "final_score": {

                "P1": self.p1_score,

                "P2": self.p2_score
            }
        }

        with open(
            save_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                data,
                f,
                ensure_ascii=False
            )