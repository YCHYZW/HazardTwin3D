"""Scene operability probe: contact-supported motion with the gripper."""
import numpy as np


def evaluate_following(samples):
    evidence = dict(criterion='contact_supported_following_v1', minimum_motion_m=.005,
                    minimum_contact_fraction=.6, minimum_direction_cosine=.7,
                    follows_gripper=False, sample_count=len(samples))
    if len(samples) < 4:
        return evidence
    obj = np.asarray([s['object_position_m'] for s in samples], dtype=float)
    hand = np.asarray([s['hand_position_m'] for s in samples], dtype=float)
    touching = np.asarray([s['touching'] for s in samples], dtype=bool)
    if not np.isfinite(obj).all() or not np.isfinite(hand).all():
        return evidence
    delta_obj, delta_hand = obj[-1] - obj[0], hand[-1] - hand[0]
    hand_distance = float(np.linalg.norm(delta_hand))
    object_distance = float(np.linalg.norm(delta_obj))
    cosine = float(np.dot(delta_obj, delta_hand) / max(object_distance * hand_distance, 1e-12))
    # Count movement occurring while touching and moving in the hand's direction.
    do, dh = np.diff(obj, axis=0), np.diff(hand, axis=0)
    distances = np.linalg.norm(do, axis=1)
    cosines = np.sum(do * dh, axis=1) / np.maximum(distances * np.linalg.norm(dh, axis=1), 1e-12)
    following = touching[1:] & touching[:-1] & (cosines >= .7) & (distances > 1e-5)
    supported_motion = float(distances[following].sum())
    contact_fraction = float(touching.mean())
    success = (hand_distance >= .005 and object_distance >= .005 and cosine >= .7
               and contact_fraction >= .6 and bool(touching[-1])
               and int(following.sum()) >= 3 and supported_motion >= .005)
    evidence.update(follows_gripper=bool(success), hand_motion_m=hand_distance,
                    object_motion_m=object_distance, direction_cosine=cosine,
                    contact_fraction=contact_fraction, final_contact=bool(touching[-1]),
                    following_steps=int(following.sum()), contact_supported_motion_m=supported_motion)
    return evidence
