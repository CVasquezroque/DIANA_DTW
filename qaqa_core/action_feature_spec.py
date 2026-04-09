from __future__ import annotations

import copy
from typing import Any, Dict, List, Sequence

import numpy as np

from .geometry import angle, dist, midpoint, safe_get, vec


VERTICAL_UP = np.asarray([0.0, -1.0], dtype=np.float64)


def _point(frame: np.ndarray, mapping: Dict[str, int], name: str) -> np.ndarray:
    if name == "Pelvis":
        midhip_idx = mapping.get("MidHip")
        if midhip_idx is not None:
            return safe_get(frame, midhip_idx)
        return midpoint(safe_get(frame, mapping.get("LHip")), safe_get(frame, mapping.get("RHip")))
    if name == "ShoulderCenter":
        return midpoint(safe_get(frame, mapping.get("LShoulder")), safe_get(frame, mapping.get("RShoulder")))
    if name == "Head":
        nose_idx = mapping.get("Nose")
        if nose_idx is not None:
            return safe_get(frame, nose_idx)
        return safe_get(frame, mapping.get("Neck"))
    return safe_get(frame, mapping.get(name))


def _safe_angle_points(a: np.ndarray, b: np.ndarray, c: np.ndarray, eps: float = 1e-8) -> float:
    u = vec(b, a)
    v = vec(b, c)
    if np.linalg.norm(u) < eps or np.linalg.norm(v) < eps:
        return 0.0
    return float(angle(u, v))


def _angle_triplet(frame: np.ndarray, mapping: Dict[str, int], a: str, b: str, c: str) -> float:
    return _safe_angle_points(_point(frame, mapping, a), _point(frame, mapping, b), _point(frame, mapping, c))


def _segment_tilt(frame: np.ndarray, mapping: Dict[str, int], start: str, end: str) -> float:
    seg = vec(_point(frame, mapping, start), _point(frame, mapping, end))
    if np.linalg.norm(seg) < 1e-8:
        return 0.0
    return float(angle(seg, VERTICAL_UP))


def _coord_delta(frame: np.ndarray, mapping: Dict[str, int], a: str, b: str, axis: int) -> float:
    pa = _point(frame, mapping, a)
    pb = _point(frame, mapping, b)
    return float(pa[axis] - pb[axis])


def _coord_abs(frame: np.ndarray, mapping: Dict[str, int], name: str, axis: int) -> float:
    return float(abs(_point(frame, mapping, name)[axis]))


def _distance(frame: np.ndarray, mapping: Dict[str, int], a: str, b: str) -> float:
    return float(dist(_point(frame, mapping, a), _point(frame, mapping, b)))


_STAIR_FEATURE_SPECS: List[Dict[str, Any]] = [
    {
        "name": "knee_flexion_max_rad",
        "keypoints_used": ["LHip", "LKnee", "LAnkle", "RHip", "RKnee", "RAnkle"],
        "mathematical_definition": "max(angle(LHip, LKnee, LAnkle), angle(RHip, RKnee, RAnkle))",
        "biomechanical_meaning": "Largest knee flexion between both limbs at each frame.",
        "action_relevance": "Stair negotiation requires alternating high knee flexion for support and clearance.",
    },
    {
        "name": "knee_flexion_min_rad",
        "keypoints_used": ["LHip", "LKnee", "LAnkle", "RHip", "RKnee", "RAnkle"],
        "mathematical_definition": "min(angle(LHip, LKnee, LAnkle), angle(RHip, RKnee, RAnkle))",
        "biomechanical_meaning": "Smaller knee flexion across both limbs, capturing the straighter support limb.",
        "action_relevance": "The support limb should remain comparatively extended while the other limb advances.",
    },
    {
        "name": "hip_flexion_max_rad",
        "keypoints_used": ["Neck", "LHip", "LKnee", "RHip", "RKnee"],
        "mathematical_definition": "max(angle(Neck, LHip, LKnee), angle(Neck, RHip, RKnee))",
        "biomechanical_meaning": "Largest trunk-to-thigh flexion across both hips.",
        "action_relevance": "Both ascent and descent use alternating hip flexion to move the swing leg onto the next step.",
    },
    {
        "name": "hip_flexion_min_rad",
        "keypoints_used": ["Neck", "LHip", "LKnee", "RHip", "RKnee"],
        "mathematical_definition": "min(angle(Neck, LHip, LKnee), angle(Neck, RHip, RKnee))",
        "biomechanical_meaning": "Less flexed hip across the two limbs.",
        "action_relevance": "Keeps track of the stance side during stair transitions.",
    },
    {
        "name": "ankle_vertical_gap_norm",
        "keypoints_used": ["LAnkle", "RAnkle"],
        "mathematical_definition": "abs(LAnkle_y - RAnkle_y)",
        "biomechanical_meaning": "Vertical asymmetry between both feet in normalized coordinates.",
        "action_relevance": "Alternating stair movement creates measurable foot-height differences between limbs.",
    },
    {
        "name": "ankle_horizontal_gap_norm",
        "keypoints_used": ["LAnkle", "RAnkle"],
        "mathematical_definition": "abs(LAnkle_x - RAnkle_x)",
        "biomechanical_meaning": "Horizontal separation between both feet in normalized coordinates.",
        "action_relevance": "Captures step width and bilateral spacing while moving between steps.",
    },
    {
        "name": "trunk_tilt_rad",
        "keypoints_used": ["Pelvis", "Neck"],
        "mathematical_definition": "angle(Pelvis -> Neck, vertical_up)",
        "biomechanical_meaning": "Absolute trunk inclination from vertical.",
        "action_relevance": "Forward or backward lean changes balance strategy in stair ascent and descent.",
    },
]


ACTION_FEATURE_SPECS: Dict[int, List[Dict[str, Any]]] = {
    1: copy.deepcopy(_STAIR_FEATURE_SPECS),
    2: copy.deepcopy(_STAIR_FEATURE_SPECS),
    3: [
        {
            "name": "shoulder_flexion_max_rad",
            "keypoints_used": ["Neck", "LShoulder", "LElbow", "RShoulder", "RElbow"],
            "mathematical_definition": "max(angle(Neck, LShoulder, LElbow), angle(Neck, RShoulder, RElbow))",
            "biomechanical_meaning": "Largest shoulder opening across both arms.",
            "action_relevance": "Overhead throwing requires one or both shoulders to elevate strongly above trunk level.",
        },
        {
            "name": "shoulder_flexion_min_rad",
            "keypoints_used": ["Neck", "LShoulder", "LElbow", "RShoulder", "RElbow"],
            "mathematical_definition": "min(angle(Neck, LShoulder, LElbow), angle(Neck, RShoulder, RElbow))",
            "biomechanical_meaning": "Smaller shoulder opening across both arms.",
            "action_relevance": "Tracks the assisting arm and arm asymmetry during preparation and release.",
        },
        {
            "name": "elbow_flexion_max_rad",
            "keypoints_used": ["LShoulder", "LElbow", "LWrist", "RShoulder", "RElbow", "RWrist"],
            "mathematical_definition": "max(angle(LShoulder, LElbow, LWrist), angle(RShoulder, RElbow, RWrist))",
            "biomechanical_meaning": "More flexed elbow across both arms.",
            "action_relevance": "Preparation and ball release depend on elbow cocking and extension timing.",
        },
        {
            "name": "elbow_flexion_min_rad",
            "keypoints_used": ["LShoulder", "LElbow", "LWrist", "RShoulder", "RElbow", "RWrist"],
            "mathematical_definition": "min(angle(LShoulder, LElbow, LWrist), angle(RShoulder, RElbow, RWrist))",
            "biomechanical_meaning": "Straighter elbow across both arms.",
            "action_relevance": "Highlights the release-side extension phase during the overhead throw.",
        },
        {
            "name": "wrist_over_head_max_norm",
            "keypoints_used": ["Head", "LWrist", "RWrist"],
            "mathematical_definition": "max(Head_y - LWrist_y, Head_y - RWrist_y)",
            "biomechanical_meaning": "Maximum wrist height above the head in normalized coordinates.",
            "action_relevance": "A hallmark of an overhead throw is getting the throwing hand above head level.",
        },
        {
            "name": "wrist_separation_norm",
            "keypoints_used": ["LWrist", "RWrist"],
            "mathematical_definition": "distance(LWrist, RWrist)",
            "biomechanical_meaning": "Hand separation magnitude in normalized coordinates.",
            "action_relevance": "Captures bilateral arm opening during wind-up and release.",
        },
        {
            "name": "trunk_tilt_rad",
            "keypoints_used": ["Pelvis", "Neck"],
            "mathematical_definition": "angle(Pelvis -> Neck, vertical_up)",
            "biomechanical_meaning": "Absolute trunk inclination from vertical.",
            "action_relevance": "Throwing quality often depends on coordinated trunk extension and return to upright.",
        },
    ],
    4: [
        {
            "name": "ankle_vertical_gap_norm",
            "keypoints_used": ["LAnkle", "RAnkle"],
            "mathematical_definition": "abs(LAnkle_y - RAnkle_y)",
            "biomechanical_meaning": "Vertical height difference between both feet in normalized coordinates.",
            "action_relevance": "Single-leg stance requires one foot to stay unloaded or lifted relative to the stance foot.",
        },
        {
            "name": "ankle_horizontal_gap_norm",
            "keypoints_used": ["LAnkle", "RAnkle"],
            "mathematical_definition": "abs(LAnkle_x - RAnkle_x)",
            "biomechanical_meaning": "Horizontal separation between the feet.",
            "action_relevance": "Captures whether the lifted foot drifts away from the support base.",
        },
        {
            "name": "knee_flexion_min_rad",
            "keypoints_used": ["LHip", "LKnee", "LAnkle", "RHip", "RKnee", "RAnkle"],
            "mathematical_definition": "min(angle(LHip, LKnee, LAnkle), angle(RHip, RKnee, RAnkle))",
            "biomechanical_meaning": "Straighter knee across both limbs.",
            "action_relevance": "The stance limb should usually stay relatively extended to maintain balance.",
        },
        {
            "name": "knee_flexion_gap_rad",
            "keypoints_used": ["LHip", "LKnee", "LAnkle", "RHip", "RKnee", "RAnkle"],
            "mathematical_definition": "abs(angle(LHip, LKnee, LAnkle) - angle(RHip, RKnee, RAnkle))",
            "biomechanical_meaning": "Instantaneous asymmetry between both knees.",
            "action_relevance": "The balance task is strongly asymmetric once one leg unloads or lifts.",
        },
        {
            "name": "pelvis_lateral_offset_norm",
            "keypoints_used": ["Pelvis"],
            "mathematical_definition": "abs(Pelvis_x)",
            "biomechanical_meaning": "Lateral displacement of the pelvis relative to the root-centered frame.",
            "action_relevance": "Pelvic sway is a direct proxy for postural control on one leg.",
        },
        {
            "name": "head_lateral_offset_norm",
            "keypoints_used": ["Head"],
            "mathematical_definition": "abs(Head_x)",
            "biomechanical_meaning": "Lateral displacement of the head relative to the root-centered frame.",
            "action_relevance": "Head stability is clinically meaningful when assessing quiet balance.",
        },
        {
            "name": "wrist_span_norm",
            "keypoints_used": ["LWrist", "RWrist"],
            "mathematical_definition": "distance(LWrist, RWrist)",
            "biomechanical_meaning": "Distance between the hands in normalized coordinates.",
            "action_relevance": "Arm spreading is a common compensatory balance strategy in single-leg stance.",
        },
        {
            "name": "trunk_tilt_rad",
            "keypoints_used": ["Pelvis", "Neck"],
            "mathematical_definition": "angle(Pelvis -> Neck, vertical_up)",
            "biomechanical_meaning": "Absolute trunk inclination from vertical.",
            "action_relevance": "Trunk lean is a direct sign of balance correction or loss of stability.",
        },
    ],
}

ACTION_FEATURE_SPECS[2][0]["action_relevance"] = (
    "Stair descent still requires alternating knee flexion, especially to absorb impact on the lead limb."
)
ACTION_FEATURE_SPECS[2][2]["action_relevance"] = (
    "Hip flexion remains central during descent, especially while the lead limb reaches down to the next step."
)
ACTION_FEATURE_SPECS[2][6]["action_relevance"] = (
    "Backward or forward trunk lean changes the control strategy used during stair descent."
)


def feature_specs_for_action(action: int) -> List[Dict[str, Any]]:
    if int(action) not in ACTION_FEATURE_SPECS:
        raise KeyError(f"Unsupported action: {action}")
    return copy.deepcopy(ACTION_FEATURE_SPECS[int(action)])


def feature_names_for_action(action: int) -> List[str]:
    return [str(item["name"]) for item in ACTION_FEATURE_SPECS[int(action)]]


def candidate_joint_names_for_action(action: int) -> List[str]:
    ordered: List[str] = []
    seen = set()
    for item in ACTION_FEATURE_SPECS[int(action)]:
        for name in item["keypoints_used"]:
            if name in {"Pelvis", "ShoulderCenter", "Head"}:
                if name == "Pelvis":
                    extra = ["MidHip", "LHip", "RHip"]
                elif name == "ShoulderCenter":
                    extra = ["LShoulder", "RShoulder"]
                else:
                    extra = ["Nose", "Neck"]
                for sub in extra:
                    if sub not in seen:
                        ordered.append(sub)
                        seen.add(sub)
                continue
            if name not in seen:
                ordered.append(name)
                seen.add(name)
    for extra in ["Nose", "RHip", "LKnee", "RWrist"]:
        if extra not in seen:
            ordered.append(extra)
            seen.add(extra)
    return ordered


def extract_action_feature_matrix(
    keypoints: np.ndarray,
    mapping: Dict[str, int],
    action: int,
) -> np.ndarray:
    """
    Build the action-aware feature matrix F with shape [T, d].

    The input coordinates are assumed to already be root-centered, scale-normalized,
    and shoulder-aligned by the shared preprocessing pipeline.
    """
    x = np.asarray(keypoints, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"Expected [T,J,C], got {x.shape}")

    out: List[List[float]] = []
    for frame in x:
        left_knee = _angle_triplet(frame, mapping, "LHip", "LKnee", "LAnkle")
        right_knee = _angle_triplet(frame, mapping, "RHip", "RKnee", "RAnkle")
        left_hip = _angle_triplet(frame, mapping, "Neck", "LHip", "LKnee")
        right_hip = _angle_triplet(frame, mapping, "Neck", "RHip", "RKnee")
        left_shoulder = _angle_triplet(frame, mapping, "Neck", "LShoulder", "LElbow")
        right_shoulder = _angle_triplet(frame, mapping, "Neck", "RShoulder", "RElbow")
        left_elbow = _angle_triplet(frame, mapping, "LShoulder", "LElbow", "LWrist")
        right_elbow = _angle_triplet(frame, mapping, "RShoulder", "RElbow", "RWrist")
        trunk_tilt = _segment_tilt(frame, mapping, "Pelvis", "Neck")

        if int(action) in {1, 2}:
            row = [
                max(left_knee, right_knee),
                min(left_knee, right_knee),
                max(left_hip, right_hip),
                min(left_hip, right_hip),
                abs(_coord_delta(frame, mapping, "LAnkle", "RAnkle", axis=1)),
                abs(_coord_delta(frame, mapping, "LAnkle", "RAnkle", axis=0)),
                trunk_tilt,
            ]
        elif int(action) == 3:
            row = [
                max(left_shoulder, right_shoulder),
                min(left_shoulder, right_shoulder),
                max(left_elbow, right_elbow),
                min(left_elbow, right_elbow),
                max(
                    _coord_delta(frame, mapping, "Head", "LWrist", axis=1),
                    _coord_delta(frame, mapping, "Head", "RWrist", axis=1),
                ),
                _distance(frame, mapping, "LWrist", "RWrist"),
                trunk_tilt,
            ]
        elif int(action) == 4:
            row = [
                abs(_coord_delta(frame, mapping, "LAnkle", "RAnkle", axis=1)),
                abs(_coord_delta(frame, mapping, "LAnkle", "RAnkle", axis=0)),
                min(left_knee, right_knee),
                abs(left_knee - right_knee),
                _coord_abs(frame, mapping, "Pelvis", axis=0),
                _coord_abs(frame, mapping, "Head", axis=0),
                _distance(frame, mapping, "LWrist", "RWrist"),
                trunk_tilt,
            ]
        else:
            raise KeyError(f"Unsupported action: {action}")
        out.append([float(v) for v in row])
    return np.asarray(out, dtype=np.float32)


def feature_dictionary_payload(actions: Sequence[int]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {}
    for action in actions:
        payload[str(int(action))] = feature_specs_for_action(int(action))
    return payload
