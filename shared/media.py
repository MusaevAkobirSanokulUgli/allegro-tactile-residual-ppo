"""Capture actual renderer images with measured telemetry; never draw fake robot footage."""

from pathlib import Path
import subprocess, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def panel(
    main,
    sensor,
    title,
    lines,
    time_s,
    caption="Isaac Sim 4.5 | simulated sensors and physical robot state",
):
    canvas = Image.new("RGB", (1440, 900), (12, 20, 26))
    d = ImageDraw.Draw(canvas)
    f = lambda n: ImageFont.truetype(FONT, n)
    d.text((28, 15), "PHYSICAL AI / PORTFOLIO P2", font=f(23), fill=(73, 195, 221))
    d.text((28, 50), title, font=f(21), fill=(235, 240, 244))
    if main is not None:
        canvas.paste(
            Image.fromarray(np.asarray(main, dtype=np.uint8)[:, :, :3]).resize(
                (960, 600)
            ),
            (0, 90),
        )
    if sensor is not None:
        canvas.paste(
            Image.fromarray(np.asarray(sensor, dtype=np.uint8)[:, :, :3]).resize(
                (440, 300)
            ),
            (984, 90),
        )
    for i, line in enumerate(lines):
        d.text((984, 410 + 31 * i), str(line), font=f(16), fill=(224, 234, 238))
    d.text((28, 722), caption, font=f(19), fill=(207, 219, 225))
    d.text(
        (28, 760),
        "Rendered observations | measured outcomes | reproducible evaluation",
        font=f(18),
        fill=(163, 186, 198),
    )
    d.text(
        (28, 816), f"Simulation time: {time_s:.2f} s", font=f(19), fill=(235, 190, 103)
    )
    return np.array(canvas)


class Recorder:
    def __init__(self, path, fps=10):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temp = self.path.with_suffix(".raw.mp4")
        self.writer = cv2.VideoWriter(
            str(self.temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1440, 900)
        )
        assert self.writer.isOpened()
        self.count = 0

    def write(self, frame):
        self.writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self.count += 1

    def close(self):
        self.writer.release()
        if self.count:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(self.temp),
                    "-c:v",
                    "libx264",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.path),
                ],
                check=True,
            )
            self.temp.unlink()
