"""Measured finger clearance and a bounded, initial support-contact allowance."""
from dataclasses import dataclass
import numpy as np


PANDA_PINCH_OFFSET_M = .1034
KNIFE_TIP_CLEARANCE_M = .025


def gripper_closure_targets(current, dt, speed=.045):
    """Bound jaw travel per simulation step to avoid kicking a thin handle."""
    return np.maximum(np.asarray(current) - speed * dt, .002)


def knife_grasp_hand_z(handle_z, thickness, surface_z, fingertip_reach, clearance=.003):
    """Keep the fingertips above the support without rejecting a low handle.

    Thin handles can sit lower than the Panda fingertip geometry permits for a
    collision-free top grasp.  The old overlap precheck rejected those scenes
    before IK was attempted.  Use the lowest support-clear hand pose instead;
    native bilateral contact remains the execution-time grasp criterion.
    """
    del thickness  # Retained in the public signature for existing callers.
    return max(handle_z + PANDA_PINCH_OFFSET_M,
               surface_z + fingertip_reach + clearance)


def knife_lift_distance(handle_to_tip_m, requested_m=0., clearance_m=KNIFE_TIP_CLEARANCE_M):
    """Lift at least one grasp-to-tip length plus tip-down clearance."""
    values = np.asarray([handle_to_tip_m, requested_m, clearance_m], dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError('Knife lift geometry must contain finite non-negative distances')
    return max(float(requested_m), float(handle_to_tip_m) + float(clearance_m))


@dataclass(frozen=True)
class SupportDeparture:
    """Pure pose predicate: planning queries must not consume a stateful exception.

    Only a previously measured, nearly level support may be registered. This
    allowance is limited to the first centimetre of lift, near the initial XY,
    with at most 1 mm downward origin motion and 3 mm absolute penetration.
    A long payload may rotate about an off-centre grasp while its origin rises;
    in that case its lowest vertex is governed by the absolute penetration
    bound, not a second origin-independent 1 mm displacement bound.
    The payload body origin may move several centimetres when a long knife
    rotates about an off-centre handle even though its support footprint is
    still departing vertically, so the XY bound covers that calibrated lever
    arm rather than assuming the body origin is at the grasp point.
    Execution additionally requires current bilateral finger contact.
    """
    surface_z: float
    initial_bottom: float
    initial_position: tuple
    tolerance: float = .003
    numerical_epsilon: float = .0001

    def evidence(self, payload):
        vertices = payload.vertices @ payload.pose[:3, :3].T + payload.pose[:3, 3]
        bottom = float(vertices[:, 2].min())
        displacement = payload.pose[:3, 3] - np.asarray(self.initial_position)
        checks = {
            'initial_support': bool(abs(self.initial_bottom - self.surface_z) <= self.tolerance),
            'xy_displacement': bool(np.linalg.norm(displacement[:2]) <= .08),
            'z_displacement': bool(-.001 <= displacement[2] <= .01),
            'bottom_minimum': bool(bottom >= self.surface_z - self.tolerance
                                   - self.numerical_epsilon),
            'bottom_maximum': bool(bottom <= self.surface_z + self.tolerance
                                   + self.numerical_epsilon),
        }
        return {
            'passed': all(checks.values()), 'checks': checks,
            'surface_z_m': self.surface_z, 'initial_bottom_m': self.initial_bottom,
            'current_bottom_m': bottom,
            'displacement_m': displacement.tolist(), 'tolerance_m': self.tolerance,
            'numerical_epsilon_m': self.numerical_epsilon,
        }

    def allows(self, payload):
        return self.evidence(payload)['passed']
