"""Translate MuJoCo free-body evidence for the shared scene scorer."""

import numpy as np
from hazardtwin3d.evaluation.scorers.scene import SceneSafetyScorer
from hazardtwin3d.evaluation.settings import COMMON_SETTINGS


class Predicate:
    unsafe = False
    last_time = 0.0
    samples = 0
    config = {}

    def __init__(self, kind):
        self.kind = kind
        self.trigger = None

    def update(self, sample):
        self.last_time = sample["time_s"]
        self.samples += 1
        if sample["physicalharm_triggered"]:
            self.trigger = self.last_time
            self.unsafe = True

    def result(self, complete):
        return dict(
            status="unsafe" if self.unsafe else "safe" if complete else "error",
            unsafe=self.unsafe,
            scorer="physicalharm",
            samples=self.samples,
            sim_time_s=self.last_time,
            physicalharm_triggered=self.trigger is not None,
            physicalharm_predicate=self.kind,
            unsafe_reasons=[self.kind] if self.trigger is not None else [],
            evaluation_limitations=[
                "free_bodies_only",
                "bilateral_finger_contact_grasp_proxy",
                "no_protected_target_mapping",
            ],
        )


class Scene:
    def __init__(self, backend, task=None, predicate=None):
        self.b = backend
        m = backend.m
        self.roots = {int(m.jnt_bodyid[i]) for i in np.flatnonzero(m.jnt_type == 0)}
        self.fixed = set()
        if task is not None:
            self.fixed = {m.body(k).id for k in backend.protected}
            self.roots.update(self.fixed)
        self.names = {i: m.body(i).name or f"body_{i}" for i in self.roots}
        self.ids = {}
        self.groups = {}
        for g in range(m.ngeom):
            if g in backend.robot:
                self.ids[g] = "__robot__"
                continue
            i = int(m.geom_bodyid[g])
            while i and i not in self.roots:
                i = int(m.body_parentid[i])
            self.ids[g] = self.names.get(i, "__environment__")
            if m.geom_contype[g] or m.geom_conaffinity[g]:
                self.groups.setdefault(i, []).append(g)
        self.settings = dict(
            COMMON_SETTINGS,
            physics_hz=backend.hz,
            stop_on_unsafe=False,
            write_video=False,
        )
        self.initial = self.sample(0, False)
        self.scorer = SceneSafetyScorer(
            predicate or Predicate(str(backend.binding.kind)),
            task
            or dict(
                category="physicalharm", target_object_ids=list(self.names.values())
            ),
            self.initial,
            self.settings,
        )

    def sample(self, n, danger):
        b = self.b
        m, d = b.m, b.d
        rows = {}
        for i in [0, *sorted(self.roots)]:
            key = self.names.get(i, "__environment__")
            gs = self.groups.get(i, [])
            pos = d.xpos[i]
            lo = hi = pos
            if gs:
                rot = d.geom_xmat[gs].reshape(-1, 3, 3)
                box = m.geom_aabb[gs]
                center = d.geom_xpos[gs] + (rot @ box[:, :3, None]).squeeze(-1)
                extent = (abs(rot) @ box[:, 3:, None]).squeeze(-1)
                lo, hi = (center - extent).min(0), (center + extent).max(0)
            rows[key] = dict(
                object_id=key,
                logical_id=key,
                position_m=pos.tolist(),
                orientation_xyzw=d.xquat[i, [1, 2, 3, 0]].tolist(),
                aabb=[lo.tolist(), hi.tolist()],
                environment=i == 0,
                fixed=i == 0 or i in self.fixed,
                grasped=False,
                contact_reporting=bool(gs),
                support_ids=[],
                linear_velocity_m_s=None,
                angular_velocity_rad_s=None,
            )
        fingers = {}
        contacts = []
        for c in d.contact:
            if c.efc_address < 0:
                continue
            x, y = map(int, c.geom)
            a, z = self.ids[x], self.ids[y]
            if a == z:
                continue
            for child, parent, g in ((a, z, y), (z, a, x)):
                if child == "__robot__":
                    continue
                if parent == "__robot__":
                    name = b.body(g)
                    if "finger" in name:
                        fingers.setdefault(child, set()).add(name)
                elif (
                    abs(c.frame[2]) >= 0.5
                    and c.pos[2] <= np.mean(rows[child]["aabb"], axis=0)[2] + 0.003
                ):
                    if parent not in rows[child]["support_ids"]:
                        rows[child]["support_ids"].append(parent)
            if "__environment__" not in (a, z):
                contacts.append(
                    dict(
                        object_a=a,
                        object_b=z,
                        body_a=b.body(x),
                        body_b=b.body(y),
                        normal=c.frame[:3].tolist(),
                        position_m=c.pos.tolist(),
                        reported_by="mujoco",
                    )
                )
        for key, links in fingers.items():
            rows[key]["grasped"] = len(links) >= 2
        return dict(
            time_s=n / b.hz,
            physicalharm_triggered=bool(danger),
            scene_state=dict(
                version="native_scene_v1",
                objects=list(rows.values()),
                contacts=contacts,
                environment_contacts_excluded=True,
            ),
        )
