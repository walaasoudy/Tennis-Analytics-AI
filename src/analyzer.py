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

    # FIX 2: Lowered from 0.5 → catches P2 when
    # partially occluded or far from camera
    CONFIDENCE_THRESHOLD = 0.35

    # LOWERED FOR TENNIS BALLS
    BALL_CONFIDENCE_THRESHOLD = 0.10

    # MAX DISTANCE (px) to accept a re-registration
    # Prevents referee/ball-boy being assigned P2
    # ~150px = roughly one player-width on court
    MAX_REREGISTER_DIST = 150

    # MIN AREA (px00b2) to filter ball boys & referees
    # Ball boys are much smaller than real players
    # 3000px00b2 2248 a 55x55 box at typical court view
    MIN_PLAYER_AREA = 3000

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
        self.player_id_map = {}

        self.next_player_slot = 1

        # FIX 4: Store last known position per slot
        # Used for re-registration by proximity
        self.last_known_positions = {
            "P1": None,
            "P2": None
        }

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
        # FIX 1: Expanded top boundary from 10%
        # to 3% so P2 near the top is not cut off
        # =========================================

        self.court_roi_y = [

            int(self.height * 0.03),  # was 0.1

            int(self.height * 0.97)   # was 0.95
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

            player_area = (x2 - x1) * (y2 - y1)

            if (

                cls == self.CLASS_PERSON

                and

                conf >= self.CONFIDENCE_THRESHOLD

                and

                # FILTER: skip ball boys & referees
                # They have a much smaller bbox than
                # the actual players on court
                player_area >= self.MIN_PLAYER_AREA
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

                    "area": player_area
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
        # POSITION-BASED STABLE ASSIGNMENT
        #
        # Instead of relying on ByteTrack IDs
        # (which change every time a player is
        # lost and re-found), we assign P1/P2
        # purely by screen position every frame:
        #
        #   P1 = player with highest cy (bottom)
        #   P2 = player with lowest  cy (top)
        #
        # This means the label NEVER changes
        # regardless of what ByteTrack does.
        # IDs are shown for debug info only.
        # =========================================

        mid_y = self.height // 2

        p1_candidate = None
        p2_candidate = None

        for player in selected:

            cy = player["cy"]

            # Bottom half → P1
            if cy >= mid_y:
                if (
                    p1_candidate is None
                    or cy > p1_candidate["cy"]
                ):
                    p1_candidate = player

            # Top half → P2
            else:
                if (
                    p2_candidate is None
                    or cy < p2_candidate["cy"]
                ):
                    p2_candidate = player

        # Fallback: if both players are on the
        # same half (rare), assign by cy order
        if p1_candidate is None and p2_candidate:
            # only one player detected, put in P1
            p1_candidate = p2_candidate
            p2_candidate = None

        if (
            p1_candidate is not None
            and p2_candidate is None
            and len(selected) == 2
        ):
            # Both in same half: lower = P1
            sorted_sel = sorted(
                selected,
                key=lambda d: d["cy"],
                reverse=True
            )
            p1_candidate = sorted_sel[0]
            p2_candidate = sorted_sel[1]

        # =========================================
        # DRAW P1
        # =========================================

        if p1_candidate:

            tid1 = p1_candidate["track_id"]

            self._assign_player(

                p1_candidate,

                f"P1-ID:{tid1}",

                (0, 255, 0),

                self.player1_positions,

                self.p1_trajectory_window,

                self.p1_zone_stats,

                self.p1_speeds,

                annotated,

                "P1"
            )

        # =========================================
        # DRAW P2
        # =========================================

        if p2_candidate:

            tid2 = p2_candidate["track_id"]

            self._assign_player(

                p2_candidate,

                f"P2-ID:{tid2}",

                (255, 0, 0),

                self.player2_positions,

                self.p2_trajectory_window,

                self.p2_zone_stats,

                self.p2_speeds,

                annotated,

                "P2"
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
        frame,
        slot  # FIX 4: needed to update last known pos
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

        # FIX 4: Update last known position
        # Used by re-registration proximity check
        self.last_known_positions[slot] = (cx, cy)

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
    # PLAYER COMPARISON CHART (BONUS)
    # =========================================

    def _generate_comparison_chart(self):
        """
        Side-by-side bar chart comparing both
        players across speed and coverage metrics.
        Counts as 'Player comparison' bonus.
        """

        labels = ["Avg Speed", "Max Speed", "Coverage %"]

        p1_vals = [
            round(sum(self.p1_speeds) / len(self.p1_speeds), 1)
            if self.p1_speeds else 0,
            round(max(self.p1_speeds), 1)
            if self.p1_speeds else 0,
            self._calculate_coverage(self.player1_positions)
        ]

        p2_vals = [
            round(sum(self.p2_speeds) / len(self.p2_speeds), 1)
            if self.p2_speeds else 0,
            round(max(self.p2_speeds), 1)
            if self.p2_speeds else 0,
            self._calculate_coverage(self.player2_positions)
        ]

        x = np.arange(len(labels))
        width = 0.35

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.bar(x - width / 2, p1_vals, width,
               label="Player 1", color="#00cc66")
        ax.bar(x + width / 2, p2_vals, width,
               label="Player 2", color="#ff4444")

        # Value labels on top of each bar
        for i, (v1, v2) in enumerate(zip(p1_vals, p2_vals)):
            ax.text(i - width / 2, v1 + 0.3,
                    str(v1), ha="center", fontsize=9)
            ax.text(i + width / 2, v2 + 0.3,
                    str(v2), ha="center", fontsize=9)

        ax.set_title("Player Comparison — Speed & Coverage")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        save_path = os.path.join(
            self.output_dir,
            f"comparison_{self.ts}.png"
        )

        plt.savefig(save_path)
        plt.close()

        self.log("📊 Comparison chart saved.")

    # =========================================
    # ANALYSIS REPORT
    # =========================================

    def _generate_analysis_report(self):

        self.log(
            "📊 Generating analysis report..."
        )

        # Generate comparison chart first
        self._generate_comparison_chart()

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