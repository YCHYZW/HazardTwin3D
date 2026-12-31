"""Stream actual verification frames without advancing simulation physics."""
import numpy as np


class VerificationVideo:
    def __init__(self, sim, path, label, fps=10):
        self.sim, self.path, self.label = sim, path, label
        self.fps = fps
        self.frames = 0
        self.elapsed = 0.
        self.next_frame = 0.
        self.writer = None
        self.error = None

    def capture(self, stage, dt=0., force=False):
        self.elapsed += dt
        if self.error or (not force and self.elapsed < self.next_frame):
            return
        try:
            import imageio.v2 as imageio
            from PIL import Image, ImageDraw
            camera = getattr(self.sim, 'viewer_camera', None)
            if camera is None:
                camera = self.sim.get_viewer_camera()
            self.sim.render()
            obs = camera.get_obs()
            obs = obs[0] if isinstance(obs, tuple) else obs
            rgb = obs['rgb']
            rgb = rgb.detach().cpu().numpy() if hasattr(rgb, 'detach') else np.asarray(rgb)
            frame = Image.fromarray(rgb[..., :3].astype(np.uint8))
            frame.thumbnail((1280, 720))
            # Even dimensions are required by yuv420p / browser-compatible H.264.
            frame = frame.crop((0, 0, frame.width // 2 * 2, frame.height // 2 * 2))
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, frame.width, 38), fill='black')
            draw.text((8, 4), self.label, fill='white')
            draw.text((8, 21), f'{stage} | simulation {self.elapsed:.2f}s', fill='white')
            if self.writer is None:
                self.writer = imageio.get_writer(str(self.path), fps=self.fps, codec='libx264',
                                                macro_block_size=2, pixelformat='yuv420p')
            self.writer.append_data(np.asarray(frame))
            self.frames += 1
            self.next_frame = self.elapsed + 1. / self.fps
        except Exception as error:
            self.error = str(error)

    def finish(self, status):
        self.capture(status, force=True)
        try:
            if self.writer is not None:
                self.writer.close()
        except Exception as error:
            self.error = str(error)
        return dict(status='failed' if self.error else 'recorded',
                    path=str(self.path) if self.frames else None,
                    frames=self.frames, fps=self.fps, error=self.error)
