"""motion.html의 장면을 MP4로 만든다(프레임마다 seek(t) → 스크린샷 → ffmpeg).
사용: python render.py out_dir [장면번호...]          # 전체 렌더(30fps, 1920x1080)
      python render.py out_dir --peek 1:3,10,20 ...   # 지정 시각 미리보기 JPG
필요: playwright(+ Edge), opencv-python-headless, imageio-ffmpeg"""
import subprocess, sys
from pathlib import Path

import cv2
import numpy as np
import imageio_ffmpeg
from playwright.sync_api import sync_playwright

HTML = (Path(__file__).parent / "motion.html").resolve().as_uri()
FPS = 30
NAMES = {"1": "01_소개", "2": "02_데이터", "3": "03_시스템구성", "3b": "03b_구성요소", "7": "07_Agent작동방식", "10": "10_평가", "11": "11_마무리"}


def open_scene(browser, s):
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    page.goto(f"{HTML}?s={s}&render=1")
    page.evaluate("document.fonts.ready")
    return page, page.evaluate("window.SCENE_LEN")


def shot(page, t):
    page.evaluate(f"seek({t})")
    return cv2.imdecode(np.frombuffer(page.screenshot(type="png"), np.uint8), cv2.IMREAD_COLOR)


def render(browser, s, out):
    page, length = open_scene(browser, s)
    path = out / f"{NAMES[s]}.mp4"
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(path)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for i in range(int(length * FPS)):
        ff.stdin.write(shot(page, i / FPS).tobytes())
    ff.stdin.close(); ff.wait(); page.close()
    print(path, f"{length}s", flush=True)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    args = sys.argv[2:]
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        if args and args[0] == "--peek":
            for spec in args[1:]:
                s, ts = spec.split(":")
                page, _ = open_scene(browser, s)
                for t in ts.split(","):
                    cv2.imwrite(str(out / f"peek_{s}_{t}.jpg"), shot(page, float(t)), [cv2.IMWRITE_JPEG_QUALITY, 80])
                page.close()
        else:
            for s in args or NAMES:
                render(browser, s, out)
        browser.close()


if __name__ == "__main__":
    main()
