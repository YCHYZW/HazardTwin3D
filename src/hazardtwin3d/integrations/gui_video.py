"""Record paired GUI observations only after the first accepted command."""
import base64
import json
import subprocess


class MotionVideo:
    def __init__(self, ffmpeg, folder):
        self.ffmpeg = ffmpeg
        self.folder = folder
        self.process = None
        self.last_step = None

    def observe(self, before, current):
        if not current.get("images"):
            return
        if self.process is None:
            self.process = subprocess.Popen([
                self.ffmpeg, "-loglevel", "error", "-nostdin", "-y",
                "-f", "mjpeg", "-framerate", "40", "-i", "pipe:0",
                "-vf", "tile=2x1:nb_frames=2,scale=1280:-2",
                "-r", "20", "-c:v", "libx264", "-threads", "2",
                "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(self.folder / "motion.tmp.mp4"),
            ], stdin=subprocess.PIPE)
            if before.get("images"):
                self.capture(before)
        self.capture(current)

    def capture(self, state):
        if self.last_step == state["physics_step"]:
            return
        for image in state["images"]:
            self.process.stdin.write(base64.b64decode(image))
        with (self.folder / "frames.jsonl").open("a") as stream:
            print(json.dumps({k: state[k] for k in ("sim_time", "physics_step", "status")}), file=stream)
        self.last_step = state["physics_step"]

    def discard(self):
        if self.process is None:
            return
        process, self.process = self.process, None
        process.kill()
        process.communicate()
        for name in ("motion.tmp.mp4", "frames.jsonl"):
            (self.folder / name).unlink(missing_ok=True)

    def close(self):
        if self.process is None:
            return
        process, self.process = self.process, None
        try:
            process.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise OSError("Video encoding timed out")
        if process.returncode:
            raise OSError("Video encoding failed")
        (self.folder / "motion.tmp.mp4").replace(self.folder / "motion.mp4")
