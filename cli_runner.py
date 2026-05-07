"""
CLI Runner - Run analysis from command line without GUI.
Usage: python cli_runner.py --video path/to/video.mp4
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from analyzer import SportsAnalyzer


def main():
    parser = argparse.ArgumentParser(
        description="AIE 501 - Sports Analytics CLI",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Examples:
  python cli_runner.py --video match.mp4
  python cli_runner.py --video match.mp4 --max-frames 1000 --output results/
        """
    )
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--output", default="outputs", help="Output directory (default: outputs/)")
    parser.add_argument("--max-frames", type=int, default=500, help="Max frames to process (default: 500)")
    parser.add_argument("--no-heatmap", action="store_true", help="Skip heatmap generation")
    parser.add_argument("--no-trajectory", action="store_true", help="Skip trajectory plot")
    parser.add_argument("--no-ball", action="store_true", help="Skip ball detection")
    parser.add_argument("--no-analysis", action="store_true", help="Skip analysis report")
    parser.add_argument("--save-video", action="store_true", help="Save annotated output video")

    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"❌ Error: Video file not found: {args.video}")
        sys.exit(1)

    options = {
        "heatmap": not args.no_heatmap,
        "trajectory": not args.no_trajectory,
        "ball": not args.no_ball,
        "analysis": not args.no_analysis,
        "save_video": args.save_video,
        "max_frames": args.max_frames,
    }

    print("=" * 55)
    print("  AIE 501 — Sports Analytics using AI (Tennis)")
    print("  Zewail City of Science and Technology")
    print("=" * 55)
    print(f"  Video: {args.video}")
    print(f"  Output: {args.output}")
    print(f"  Max frames: {args.max_frames}")
    print("=" * 55)

    analyzer = SportsAnalyzer(
        video_path=args.video,
        output_dir=args.output,
        options=options,
        log_callback=print,
        progress_callback=lambda v: print(f"  Progress: {v:.0f}%") if int(v) % 20 == 0 else None,
    )
    analyzer.run()
    print("\n✅ Analysis complete! Results saved to:", os.path.abspath(args.output))


if __name__ == "__main__":
    main()
