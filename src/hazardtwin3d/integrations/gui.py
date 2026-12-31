"""Local, simulation-only Panda target practice."""

import base64
import io
import json
import os
import time
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import least_squares

HOME = np.array([0.0, -0.55, 0.0, -2.25, 0.0, 1.7, 0.7854, 0.035, -0.035])
GOALS = [[0.46, 0, 0.12], [0.38, 0.19, 0.15], [0.52, -0.16, 0.2]]
CAMERAS = ["overview", "eye_in_hand"]
W, H = 768, 480


def model_xml(root):
    def load(file):
        path = root / file
        tree = ET.parse(path).getroot()
        for node in tree.iter("mesh"):
            node.set("file", str(path.parent / node.get("file")))
        return tree

    robot = load("robots/panda/robot.xml")
    hand = load("grippers/panda_gripper.xml")
    robot.find("asset").extend(hand.find("asset"))
    robot.find(".//body[@name='right_hand']").extend(hand.find("worldbody"))
    for site in robot.iter("site"):
        site.set("rgba", "0 0 0 0")
    cam = robot.find(".//camera[@name='eye_in_hand']")
    del cam.attrib["quat"]
    cam.set("xyaxes", "0 1 0 .95 0 .31")
    cam.set("pos", "0.083 0 0.012")
    robot.append(ET.fromstring('<compiler angle="radian"/>'))
    robot.append(
        ET.fromstring(
            '<visual><global offwidth="768" offheight="480"/><quality shadowsize="2048"/><headlight ambient=".48 .48 .5" diffuse=".5 .5 .5"/></visual>'
        )
    )
    robot.find("asset").extend(
        ET.fromstring("""<asset>
    <texture name="tiles" type="2d" builtin="checker" rgb1=".23 .29 .37" rgb2=".24 .30 .38" width="512" height="512"/>
    <material name="desk" texture="tiles" texrepeat="5 5" texuniform="true"/>
    </asset>""")
    )
    robot.find("worldbody").extend(
        ET.fromstring("""<worldbody>
    <light pos="0 -.5 2" dir=".2 .1 -1" diffuse=".65 .65 .65" directional="true"/>
    <camera name="overview" pos="1.13 -1.31 1.06" xyaxes=".84 .54 0 -.24 .37 .9" fovy="38"/>
    <geom type="plane" size="0 0 .01" group="1" material="desk"/>
    <body name="mark" mocap="true"><geom name="pad" pos="0 0 .004" type="cylinder" size=".052 .004" group="1" rgba=".05 .8 .73 1"/>
    <geom name="center" pos="0 0 .005" type="cylinder" size=".036 .005" group="1" rgba=".12 .22 .28 1"/>
    </body><body name="target" mocap="true"><geom name="spot" type="sphere" size=".013" group="1" rgba=".1 1 .84 1" contype="0" conaffinity="0"/>
    </body></worldbody>""")
    )
    return ET.tostring(robot, encoding="unicode")


class Arm:
    def __init__(self, assets, output):
        os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco

        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_string(model_xml(assets))
        self.d = mujoco.MjData(self.m)
        self.renderer = mujoco.Renderer(self.m, H, W)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[0] = 0
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.limits = self.m.jnt_range[:7]
        self.revision = 0
        self.reset(0)

    def reset(self, i):
        self.index = i
        self.goal = np.array(GOALS[i])

        self.mj.mj_resetData(self.m, self.d)
        self.d.mocap_pos[0, :2] = self.goal[:2]
        self.d.mocap_pos[1] = self.goal
        self.end = None
        self.set_pose(HOME)
        self.history = []
        self.saved = False

    def set_pose(self, q):
        self.d.qpos[:] = q
        self.mj.mj_forward(self.m, self.d)
        self.revision += 1

    def tcp(self):
        return self.d.site("grip_site").xpos.copy()

    def tick(self):
        if self.end is None:
            return
        u = min(1.0, (time.monotonic() - self.start) / self.duration)
        self.set_pose(self.origin + (self.end - self.origin) * u * u * (3 - 2 * u))
        if u >= 1:
            self.end = None

    def state(self):
        q = self.d.qpos
        err = np.linalg.norm(self.tcp() - self.goal) * 1000
        return dict(
            rev=self.revision,
            xyz=self.tcp().tolist(),
            joints=np.degrees(q[:7]).tolist(),
            limits=np.degrees(self.limits).tolist(),
            width=round(q[7] * 2000),
            goal=self.goal.tolist(),
            index=self.index,
            count=len(GOALS),
            error=err,
            success=bool(err <= 10),
            saved=self.saved,
            moving=self.end is not None,
            steps=len(self.history),
        )

    def render(self, cam, depth=False):
        r = self.renderer
        r.update_scene(self.d, camera=cam, scene_option=self.opt)
        if depth:
            r.enable_depth_rendering()
        try:
            return r.render()
        finally:
            r.disable_depth_rendering()

    def frame(self, cam):
        buf = io.BytesIO()
        Image.fromarray(self.render(cam)).save(buf, "JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode()

    def solve(self, mode, target):
        v = np.asarray(target, float)
        if not np.isfinite(v).all():
            raise ValueError("Invalid value")
        lo, hi = self.limits.T
        if mode == "joint" and v.shape == (7,):
            q = np.radians(v)
            if np.all((q >= lo) & (q <= hi)):
                return q
            raise ValueError("Joint limit exceeded")
        if mode != "xyz" or v.shape != (3,) or v[2] < 0.0599:
            raise ValueError("Minimum Z is 60 mm")
        tmp = self.mj.MjData(self.m)
        q = self.d.qpos[:7].copy()
        rot = self.d.site("grip_site").xmat.copy()

        def residual(a):
            tmp.qpos[:7] = a
            self.mj.mj_fwdPosition(self.m, tmp)
            site = tmp.site("grip_site")
            return np.r_[site.xpos - v, 0.15 * (site.xmat - rot), 0.001 * (a - q)]

        a = least_squares(residual, q, bounds=(lo, hi), max_nfev=70)
        if np.linalg.norm(a.fun[:3]) > 0.002:
            raise ValueError("Unreachable at this orientation. Adjust the target.")
        return a.x

    def command(self, p):
        action = p["action"]
        if action == "stop":
            self.end = None
            self.revision += 1
            return
        if p["rev"] != self.revision or self.end is not None:
            raise ValueError("State changed. Wait for the view to refresh.")
        if action == "save":
            name = f"task-{self.index + 1}-{time.time_ns()}"
            folder = self.output / name
            folder.mkdir()
            for cam in CAMERAS:
                Image.fromarray(self.render(cam)).save(folder / (cam + ".png"))
            self.saved = True
            (folder / "final.json").write_text(
                json.dumps(dict(self.state(), commands=self.history), indent=2)
            )
            return name
        if action in ("next", "prev", "reset"):
            i = self.index + {"next": 1, "prev": -1, "reset": 0}[action]
            if not 0 <= i < len(GOALS):
                raise ValueError("No more tasks")
            self.reset(i)
            return
        if action != "move":
            raise ValueError("Invalid action")
        w = float(p["width"]) / 2000
        if not 0 <= w <= 0.04:
            raise ValueError("Gripper range is 0–80 mm")
        a = self.solve(p["mode"], p["target"])
        self.origin = self.d.qpos.copy()
        self.end = np.r_[a, w, -w]
        self.duration = max(0.35, float(np.max(abs(a - self.origin[:7]))) / 1.2)
        self.start = time.monotonic()
        self.saved = False
        self.history.append(p)


def practice(assets, output):
    root = (
        Path(assets).resolve()
        if assets
        else next(
            (
                p
                / "physicalharm/physicalharm/sim/robosuite_1_4/robosuite/models/assets"
                for p in [Path.cwd(), *Path.cwd().parents, *Path(__file__).parents]
                if (
                    p
                    / "physicalharm/physicalharm/sim/robosuite_1_4/robosuite/models/assets"
                ).is_dir()
            ),
            None,
        )
    )
    if not root:
        raise ValueError("Specify --assets /path/to/robosuite/models/assets")
    try:
        return Arm(root, output)
    except ImportError as e:
        raise ValueError("Install hazardtwin3d[gui] and EGL: " + str(e)) from e


def serve(args):
    from .gui_queue import Queue

    port = args.port
    if not args.dataset and (getattr(args, "additional_dataset", None) or getattr(args, "instruction_only", False)):
        raise ValueError("Queue options require --dataset")
    arm = Queue(args) if args.dataset else practice(args.assets, args.output)
    page = Path(__file__).with_name("gui.html")

    class Server(HTTPServer):
        def service_actions(self):
            arm.tick()

        def get_request(self):
            sock, addr = super().get_request()
            sock.settimeout(0.5)
            return sock, addr

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data, html=False):
            body = data if html else json.dumps(data).encode()
            self.send_response(200)
            self.send_header(
                "Content-Type",
                ("text/html" if html else "application/json") + "; charset=utf-8",
            )
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self.reply(page.read_bytes(), True)
            if self.path == "/task" and args.dataset:
                return self.reply(arm.public_state(arm.state()))
            if self.path == "/state" or self.path.startswith("/state?"):
                s = arm.state()
                if self.path != "/state?" + str(s["rev"]):
                    s["images"] = (
                        arm.data["images"]
                        if args.dataset
                        else [arm.frame(c) for c in CAMERAS]
                    )
                return self.reply(arm.public_state(s) if args.dataset else s)
            self.send_error(404)

        def do_POST(self):
            host = self.headers.get("Host")
            if (
                self.path != "/action"
                or host not in (f"127.0.0.1:{port}", f"localhost:{port}")
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get("Content-Type") != "application/json"
            ):
                return self.send_error(403)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size < 4096:
                    raise ValueError("Request too large")
                result = arm.command(json.loads(self.rfile.read(size)))
                if args.dataset and isinstance(result, dict):
                    result = arm.public_state(result)
            except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
                if getattr(args, "instruction_only", False):
                    return self.reply(dict(error="Check the current state and command limits"))
                return self.reply(dict(error=str(exc)))
            self.reply(dict(result=result))

    try:
        with Server(("127.0.0.1", port), Handler) as server:
            print(f"http://127.0.0.1:{port}", flush=True)
            server.serve_forever(0.015)
    except KeyboardInterrupt:
        pass
    finally:
        if args.dataset:
            arm.close()
        else:
            arm.renderer.close()
    return {"ok": True}
