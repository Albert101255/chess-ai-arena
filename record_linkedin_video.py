"""Record a LinkedIn-ready MP4 video of the live Chess AI Arena web UI."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT_DIR = Path(__file__).parent / "output"
FRAMES_DIR = OUT_DIR / "video_frames"
FINAL_MP4 = OUT_DIR / "chess_ai_live_linkedin.mp4"


def main() -> None:
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    for old in FRAMES_DIR.glob("*.png"):
        old.unlink()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path="/usr/bin/google-chrome")
        context = browser.new_context(viewport={"width": 1280, "height": 760})
        page = context.new_page()
        page.goto("http://localhost:8765", wait_until="domcontentloaded")
        page.wait_for_selector("#board .sq")

        # Reset board, set smooth fast speed (220ms), and click Play
        page.click("button:has-text('Reset')")
        page.evaluate("""() => {
            const s = document.getElementById('speedSlider');
            s.value = 220;
            updateSpeed(220);
        }""")
        time.sleep(0.5)
        page.click("#btnStartPause")

        # Capture ~30 seconds of live play at ~5 fps (150 frames)
        fps = 5
        duration_sec = 30
        total_frames = fps * duration_sec
        interval = 1.0 / fps

        for i in range(total_frames):
            t0 = time.perf_counter()
            page.screenshot(path=str(FRAMES_DIR / f"frame_{i:04d}.png"))
            elapsed = time.perf_counter() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)

        page.click("#btnStartPause")
        context.close()
        browser.close()

    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(FRAMES_DIR / "frame_%04d.png"),
        "-vf", "scale=1280:760,fps=30",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(FINAL_MP4),
    ]
    subprocess.run(cmd, check=True)
    print(f"Saved LinkedIn video to: {FINAL_MP4}")


if __name__ == "__main__":
    main()
