"""Dedicated 21-keypoint Mystic Hand Pose Classifier + lightweight calibrated trainer."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from detector import (
    INDEX_MCP_IDX,
    MIDDLE_MCP_IDX,
    PINKY_MCP_IDX,
    RING_MCP_IDX,
    WRIST_IDX,
    HandDetection,
    compute_palm_size,
)

THUMB_CMC_IDX, THUMB_MCP_IDX, THUMB_IP_IDX, THUMB_TIP_IDX = 1, 2, 3, 4
INDEX_PIP_IDX, INDEX_DIP_IDX, INDEX_TIP_IDX = 6, 7, 8
MIDDLE_PIP_IDX, MIDDLE_DIP_IDX, MIDDLE_TIP_IDX = 10, 11, 12
RING_PIP_IDX, RING_DIP_IDX, RING_TIP_IDX = 14, 15, 16
PINKY_PIP_IDX, PINKY_DIP_IDX, PINKY_TIP_IDX = 18, 19, 20

FINGER_SPECS: dict[str, tuple[int, int, int]] = {
    "index": (INDEX_MCP_IDX, INDEX_PIP_IDX, INDEX_TIP_IDX),
    "middle": (MIDDLE_MCP_IDX, MIDDLE_PIP_IDX, MIDDLE_TIP_IDX),
    "ring": (RING_MCP_IDX, RING_PIP_IDX, RING_TIP_IDX),
    "pinky": (PINKY_MCP_IDX, PINKY_PIP_IDX, PINKY_TIP_IDX),
}


class MysticSpell(str, Enum):
    NONE = "NONE"
    WARD_SEAL = "WARD_SEAL"
    MIRROR_DIMENSION = "MIRROR_DIMENSION"
    SLING_RING = "SLING_RING"
    ASTRAL_PROJECTION = "ASTRAL_PROJECTION"
    ELDRITCH_SHIELD = "ELDRITCH_SHIELD"
    MYSTICAL_CHANNELING = "MYSTICAL_CHANNELING"
    FIST = "FIST"


SIX_SPELLS: tuple[MysticSpell, ...] = (
    MysticSpell.WARD_SEAL,
    MysticSpell.MIRROR_DIMENSION,
    MysticSpell.SLING_RING,
    MysticSpell.ASTRAL_PROJECTION,
    MysticSpell.ELDRITCH_SHIELD,
    MysticSpell.MYSTICAL_CHANNELING,
)

TRAINABLE_LABELS: tuple[MysticSpell, ...] = (
    MysticSpell.NONE,
    *SIX_SPELLS,
)

SPELL_DISPLAY_NAMES: dict[MysticSpell, str] = {
    MysticSpell.NONE: "NO SPELL",
    MysticSpell.WARD_SEAL: "WARD SEAL",
    MysticSpell.MIRROR_DIMENSION: "MIRROR DIMENSION SEAL",
    MysticSpell.SLING_RING: "SLING RING GESTURE",
    MysticSpell.ASTRAL_PROJECTION: "ASTRAL PROJECTION SEAL",
    MysticSpell.ELDRITCH_SHIELD: "ELDRITCH SHIELD GESTURE",
    MysticSpell.MYSTICAL_CHANNELING: "MYSTICAL CHANNELING SEAL",
    MysticSpell.FIST: "DISPEL (FIST)",
}

FEATURE_DIM = 118


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _ramp(val: float, low: float, high: float) -> float:
    if high <= low:
        return 1.0 if val >= high else 0.0
    return _clamp01((val - low) / (high - low))


def _inv_ramp(val: float, low: float, high: float) -> float:
    return 1.0 - _ramp(val, low, high)


def _norm_dist(pts: np.ndarray, idx_a: int, idx_b: int, palm_size: float) -> float:
    return float(np.linalg.norm(pts[idx_a] - pts[idx_b])) / max(palm_size, 1e-6)


def _angle_deg(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    na = float(np.linalg.norm(vec_a))
    nb = float(np.linalg.norm(vec_b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    cos_a = max(-1.0, min(1.0, float(np.dot(vec_a, vec_b)) / (na * nb)))
    return math.degrees(math.acos(cos_a))


@dataclass
class HandPoseFeatures:
    """Extracted palm-normalized geometric descriptors from 21 keypoints."""

    palm_size: float
    ext_scores: dict[str, float]
    curl_scores: dict[str, float]
    tip_wrist: dict[str, float]
    thumb_ext: float
    thumb_tuck: float
    thumb_span: float
    thumb_index_tip: float
    thumb_middle_tip: float
    thumb_index_pip: float
    thumb_index_mcp: float
    thumb_pinky_mcp: float
    thumb_index_angle_deg: float
    index_middle_tip_dist: float
    middle_ring_tip_dist: float
    tilt_from_vertical_deg: float
    index_pinky_angle_deg: float
    axis_dx_abs: float
    axis_up_cos: float


def extract_hand_features(
    keypoints: np.ndarray,
    palm_size: Optional[float] = None,
) -> Optional[HandPoseFeatures]:
    """Compute palm-normalized extension, curl, thumb, contact, and orientation features."""
    pts = np.asarray(keypoints, dtype=np.float32)
    if pts.shape != (21, 2):
        raise ValueError(f"Expected keypoints shape (21, 2), got {pts.shape}")

    ps = compute_palm_size(pts) if palm_size is None else float(palm_size)
    if ps < 1e-3:
        return None

    ext_scores: dict[str, float] = {}
    curl_scores: dict[str, float] = {}
    tip_wrist_map: dict[str, float] = {}

    for name, (mcp, pip, tip) in FINGER_SPECS.items():
        tw = _norm_dist(pts, tip, WRIST_IDX, ps)
        pw = _norm_dist(pts, pip, WRIST_IDX, ps)
        tm = _norm_dist(pts, tip, mcp, ps)
        tip_wrist_map[name] = tw

        ratio = tw / max(pw, 1e-6)
        tw_low, tw_high = (1.12, 1.56) if name == "pinky" else (1.22, 1.72)
        tm_low, tm_high = (0.36, 0.70) if name == "pinky" else (0.42, 0.82)
        ext = min(_ramp(tw, tw_low, tw_high), _ramp(ratio, 1.02, 1.20), _ramp(tm, tm_low, tm_high))
        curl = max(
            _inv_ramp(tw, 1.05, 1.42),
            min(_inv_ramp(ratio, 0.92, 1.12), _inv_ramp(tm, 0.42, 0.72)),
        )
        ext_scores[name] = ext
        curl_scores[name] = curl

    t_idx_mcp = _norm_dist(pts, THUMB_TIP_IDX, INDEX_MCP_IDX, ps)
    t_pnk_mcp = _norm_dist(pts, THUMB_TIP_IDX, PINKY_MCP_IDX, ps)
    t_idx_tip = _norm_dist(pts, THUMB_TIP_IDX, INDEX_TIP_IDX, ps)
    t_mid_tip = _norm_dist(pts, THUMB_TIP_IDX, MIDDLE_TIP_IDX, ps)
    t_idx_pip = _norm_dist(pts, THUMB_TIP_IDX, INDEX_PIP_IDX, ps)
    t_span = _norm_dist(pts, THUMB_TIP_IDX, THUMB_MCP_IDX, ps)

    v_thumb = pts[THUMB_TIP_IDX] - pts[THUMB_MCP_IDX]
    v_idx = pts[INDEX_TIP_IDX] - pts[INDEX_MCP_IDX]
    v_pnk = pts[PINKY_TIP_IDX] - pts[PINKY_MCP_IDX]
    thumb_index_ang = _angle_deg(v_thumb, v_idx)
    splay_deg = _angle_deg(v_idx, v_pnk)

    # Thumb extension handles both upright spread (Eldritch Shield) and raised sideways
    # thumb-up (Astral Projection), where thumb_tip is far from index_pip and angled away.
    thumb_ext = max(
        min(_ramp(t_idx_mcp, 0.48, 0.76), _ramp(t_pnk_mcp, 0.85, 1.25)),
        min(_ramp(t_idx_pip, 0.68, 1.05), _ramp(thumb_index_ang, 25.0, 58.0), _ramp(t_span, 0.35, 0.68)),
    )
    thumb_tuck = min(
        _inv_ramp(t_idx_pip, 0.58, 0.92),
        _inv_ramp(t_pnk_mcp, 0.82, 1.18),
    )

    axis = pts[MIDDLE_MCP_IDX] - pts[WRIST_IDX]
    axis_len = max(float(np.linalg.norm(axis)), 1e-6)
    axis_dx_abs = abs(float(axis[0])) / axis_len
    axis_up_cos = -float(axis[1]) / axis_len
    tilt_deg = math.degrees(math.atan2(abs(float(axis[0])), max(1e-6, -float(axis[1]))))

    return HandPoseFeatures(
        palm_size=ps,
        ext_scores=ext_scores,
        curl_scores=curl_scores,
        tip_wrist=tip_wrist_map,
        thumb_ext=thumb_ext,
        thumb_tuck=thumb_tuck,
        thumb_span=t_span,
        thumb_index_tip=t_idx_tip,
        thumb_middle_tip=t_mid_tip,
        thumb_index_pip=t_idx_pip,
        thumb_index_mcp=t_idx_mcp,
        thumb_pinky_mcp=t_pnk_mcp,
        thumb_index_angle_deg=thumb_index_ang,
        index_middle_tip_dist=_norm_dist(pts, INDEX_TIP_IDX, MIDDLE_TIP_IDX, ps),
        middle_ring_tip_dist=_norm_dist(pts, MIDDLE_TIP_IDX, RING_TIP_IDX, ps),
        tilt_from_vertical_deg=tilt_deg,
        index_pinky_angle_deg=splay_deg,
        axis_dx_abs=axis_dx_abs,
        axis_up_cos=axis_up_cos,
    )


def _mirror_single_hand_score(feat: HandPoseFeatures) -> float:
    """Confidence that one hand forms the OK-pinch half of Mirror Dimension Seal."""
    ok_pinch = _inv_ramp(feat.thumb_index_tip, 0.30, 0.62)
    three = sorted((feat.ext_scores["middle"], feat.ext_scores["ring"], feat.ext_scores["pinky"]), reverse=True)
    top_two = 0.5 * (three[0] + three[1])
    mean_three = sum(three) / 3.0
    return _clamp01(min(ok_pinch, top_two) * (0.45 + 0.55 * mean_three))


_LANDMARK_PAIRS: tuple[tuple[int, int], ...] = (
    (4, 0), (8, 0), (12, 0), (16, 0), (20, 0),
    (4, 5), (4, 9), (4, 13), (4, 17),
    (4, 8), (4, 12), (4, 16), (4, 20),
    (8, 5), (12, 9), (16, 13), (20, 17),
    (8, 6), (12, 10), (16, 14), (20, 18),
    (8, 12), (12, 16), (16, 20), (4, 2),
    (6, 0), (10, 0), (14, 0), (18, 0),
)


def extract_frame_feature_vector(detections: Sequence[HandDetection]) -> np.ndarray:
    """Convert 0..2 HandDetections into a fixed 118-D landmark, distance, and 2-hand vector."""
    if not detections:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    primary = ordered[0]
    pts = np.asarray(primary.keypoints, dtype=np.float32)
    ps = max(float(primary.palm_size), 1.0)
    rel = (pts - pts[WRIST_IDX]) / ps

    dists = np.array([float(np.linalg.norm(rel[a] - rel[b])) for a, b in _LANDMARK_PAIRS], dtype=np.float32)

    axis = rel[MIDDLE_MCP_IDX]
    ang = float(math.atan2(float(axis[0]), -float(axis[1])))
    ca, sa = math.cos(-ang), math.sin(-ang)
    rot = np.column_stack(
        [rel[:, 0] * ca - rel[:, 1] * sa, rel[:, 0] * sa + rel[:, 1] * ca]
    ).astype(np.float32).flatten()

    has_two = 1.0 if len(ordered) >= 2 else 0.0
    if has_two:
        w_dist = float(np.linalg.norm(ordered[0].keypoints[WRIST_IDX] - ordered[1].keypoints[WRIST_IDX])) / ps
        p_dist = float(
            math.hypot(
                ordered[0].palm_center[0] - ordered[1].palm_center[0],
                ordered[0].palm_center[1] - ordered[1].palm_center[1],
            )
        ) / ps
    else:
        w_dist = 0.0
        p_dist = 0.0

    return np.concatenate(
        [
            rel.flatten().astype(np.float32),
            rot,
            dists,
            np.array([math.sin(ang), math.cos(ang), has_two, w_dist, p_dist], dtype=np.float32),
        ]
    )


class CalibratedPoseModel:
    """Lightweight pure-NumPy 2-layer ReLU MLP classifier for real-hand calibration."""

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        labels: Sequence[str],
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.maximum(np.asarray(std, dtype=np.float32), 1e-3)
        self.w1 = np.asarray(w1, dtype=np.float32)
        self.b1 = np.asarray(b1, dtype=np.float32)
        self.w2 = np.asarray(w2, dtype=np.float32)
        self.b2 = np.asarray(b2, dtype=np.float32)
        self.labels = [MysticSpell(lbl) for lbl in labels]

    def predict_proba(self, features: np.ndarray) -> dict[MysticSpell, float]:
        x = (np.asarray(features, dtype=np.float32) - self.mean) / self.std
        h = np.maximum(0.0, x @ self.w1 + self.b1)
        logits = h @ self.w2 + self.b2
        logits = logits - float(np.max(logits))
        exp_l = np.exp(logits)
        probs = exp_l / max(float(np.sum(exp_l)), 1e-9)
        return {lbl: float(probs[i]) for i, lbl in enumerate(self.labels)}

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            mean=self.mean,
            std=self.std,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            labels=np.array([lbl.value for lbl in self.labels]),
        )

    @classmethod
    def load(cls, path: str | Path) -> "CalibratedPoseModel":
        data = np.load(Path(path), allow_pickle=False)
        return cls(
            mean=data["mean"],
            std=data["std"],
            w1=data["w1"],
            b1=data["b1"],
            w2=data["w2"],
            b2=data["b2"],
            labels=[str(v) for v in data["labels"].tolist()],
        )

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y_labels: Sequence[str | MysticSpell],
        epochs: int = 600,
        lr: float = 0.08,
        l2_reg: float = 5e-3,
        hidden_dim: int = 64,
    ) -> "CalibratedPoseModel":
        """Train standardized 2-layer ReLU MLP on real-hand feature vectors."""
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 2 or X_arr.shape[0] < 2:
            raise ValueError("Need at least 2 feature rows to fit CalibratedPoseModel.")

        classes = [lbl.value for lbl in TRAINABLE_LABELS]
        label_to_idx = {name: i for i, name in enumerate(classes)}
        y_idx = np.array(
            [label_to_idx[lbl.value if isinstance(lbl, MysticSpell) else str(lbl)] for lbl in y_labels],
            dtype=np.int64,
        )

        mean = X_arr.mean(axis=0)
        std = np.maximum(X_arr.std(axis=0), 1e-3)
        Xn = (X_arr - mean) / std

        n_samples, n_feat = Xn.shape
        n_classes = len(classes)
        rng = np.random.default_rng(42)
        w1 = rng.normal(0.0, 0.08, size=(n_feat, hidden_dim)).astype(np.float32)
        b1 = np.zeros(hidden_dim, dtype=np.float32)
        w2 = rng.normal(0.0, 0.08, size=(hidden_dim, n_classes)).astype(np.float32)
        b2 = np.zeros(n_classes, dtype=np.float32)

        one_hot = np.zeros((n_samples, n_classes), dtype=np.float32)
        one_hot[np.arange(n_samples), y_idx] = 1.0

        counts = np.bincount(y_idx, minlength=n_classes).astype(np.float32)
        sample_weights = np.where(counts[y_idx] > 0, n_samples / (n_classes * np.maximum(counts[y_idx], 1.0)), 1.0)
        sample_weights /= max(float(sample_weights.mean()), 1e-6)

        for _ in range(epochs):
            h_pre = Xn @ w1 + b1
            h = np.maximum(0.0, h_pre)
            logits = h @ w2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / np.maximum(exp_l.sum(axis=1, keepdims=True), 1e-9)

            dlog = ((probs - one_hot) * sample_weights[:, None]) / n_samples
            gw2 = h.T @ dlog + l2_reg * w2
            gb2 = dlog.sum(axis=0)
            dh = (dlog @ w2.T) * (h_pre > 0.0)
            gw1 = Xn.T @ dh + l2_reg * w1
            gb1 = dh.sum(axis=0)

            w2 -= lr * gw2
            b2 -= lr * gb2
            w1 -= lr * gw1
            b1 -= lr * gb1

        return cls(mean=mean, std=std, w1=w1, b1=b1, w2=w2, b2=b2, labels=classes)


@dataclass
class PoseClassificationResult:
    """Per-frame classification output with confidence scores for all 6 mystic spells."""

    spell: MysticSpell
    confidence: float
    scores: dict[MysticSpell, float] = field(default_factory=dict)
    fist_confidence: float = 0.0


class MysticPoseClassifier:
    """Multi-feature 21-keypoint pose classifier with optional real-hand calibrated model."""

    def __init__(
        self,
        min_confidence: float = 0.55,
        min_margin: float = 0.08,
        mirror_max_wrist_dist_norm: float = 4.2,
        enable_stage2_only: bool = False,
        calibrated_model: Optional[CalibratedPoseModel] = None,
        exclude_mystical_channeling: bool = True,
        calibrated_confidence_threshold: float = 0.65,
    ) -> None:
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self.mirror_max_wrist_dist_norm = mirror_max_wrist_dist_norm
        self.enable_stage2_only = enable_stage2_only
        self.calibrated_model = calibrated_model
        self.exclude_mystical_channeling = exclude_mystical_channeling
        self.calibrated_confidence_threshold = float(calibrated_confidence_threshold)

    def score_single_hand(self, feat: HandPoseFeatures) -> tuple[dict[MysticSpell, float], float, float]:
        """Compute reference-aligned heuristic scores in [0, 1] for single-hand poses."""
        e = feat.ext_scores
        c = feat.curl_scores

        # 1. WARD SEAL: upright index + pinky up, middle + ring curled tightly, thumb tucked
        upright_score = _inv_ramp(feat.tilt_from_vertical_deg, 28.0, 58.0)
        ward_core = min(e["index"], e["pinky"], c["middle"], c["ring"])
        ward_tight_curl = _inv_ramp(feat.tip_wrist["middle"], 0.95, 1.26)
        ward_narrow = _inv_ramp(feat.index_pinky_angle_deg, 32.0, 62.0)
        ward_conf = _clamp01(
            ward_core
            * (0.45 + 0.25 * upright_score + 0.15 * ward_tight_curl + 0.15 * ward_narrow)
            * (0.65 + 0.35 * feat.thumb_tuck)
        )

        # 2. MIRROR DIMENSION single-hand OK-pinch half
        mirror_hand_conf = _mirror_single_hand_score(feat)

        # 3 & 4. SLING RING vs ASTRAL PROJECTION (both index + middle extended, ring + pinky curled)
        two_ext = 0.65 * min(e["index"], e["middle"]) + 0.35 * 0.5 * (e["index"] + e["middle"])
        two_curl = min(c["ring"], c["pinky"])
        two_base = min(two_ext, two_curl)
        fingers_together = _inv_ramp(feat.index_middle_tip_dist, 0.45, 0.95)
        sling_conf = _clamp01(
            two_base * (0.28 + 0.72 * feat.thumb_tuck) * (0.70 + 0.30 * fingers_together)
        )
        astral_conf = _clamp01(
            two_base * (0.18 + 0.82 * feat.thumb_ext)
        )

        shield_conf = 0.0
        channel_conf = 0.0
        if not self.enable_stage2_only:
            # 5. ELDRITCH SHIELD GESTURE (all 5 digits extended & spread)
            all_four = min(e["index"], e["middle"], e["ring"], e["pinky"])
            spread = _ramp(feat.index_middle_tip_dist + feat.middle_ring_tip_dist, 0.35, 0.80)
            shield_conf = _clamp01(min(all_four, 0.35 + 0.65 * feat.thumb_ext) * (0.70 + 0.30 * spread))

            # 6. MYSTICAL CHANNELING SEAL (index + pinky extended, ring curled,
            # diagonal/horizontal orientation + wide splay + thumb-middle mudra)
            tilt_diag = _ramp(feat.tilt_from_vertical_deg, 22.0, 50.0)
            splay = _ramp(feat.index_pinky_angle_deg, 26.0, 54.0)
            thumb_mid_loop = _inv_ramp(feat.thumb_middle_tip, 0.24, 0.58)
            mid_forward = _ramp(feat.tip_wrist["middle"], 0.78, 1.12)
            orient_cue = max(tilt_diag, 0.60 * tilt_diag + 0.40 * splay)
            mudra_cue = 0.55 * thumb_mid_loop + 0.45 * mid_forward
            idx_pnk = 0.65 * min(e["index"], e["pinky"]) + 0.35 * 0.5 * (e["index"] + e["pinky"])
            channel_core = min(
                idx_pnk,
                c["ring"],
                _inv_ramp(feat.tip_wrist["middle"], 1.25, 1.62),
            )
            channel_conf = _clamp01(channel_core * (0.35 * orient_cue + 0.65 * orient_cue * (0.45 + 0.55 * mudra_cue)))

        fist_conf = _clamp01(min(c["index"], c["middle"], c["ring"], c["pinky"]))

        scores = {
            MysticSpell.WARD_SEAL: ward_conf,
            MysticSpell.MIRROR_DIMENSION: 0.0,
            MysticSpell.SLING_RING: sling_conf,
            MysticSpell.ASTRAL_PROJECTION: astral_conf,
            MysticSpell.ELDRITCH_SHIELD: shield_conf,
            MysticSpell.MYSTICAL_CHANNELING: 0.0 if self.exclude_mystical_channeling else channel_conf,
        }
        return scores, mirror_hand_conf, fist_conf

    def classify_frame(
        self,
        detections: Sequence[HandDetection],
        circle_tracking_hand_id: Optional[int] = None,
    ) -> tuple[PoseClassificationResult, dict[int, PoseClassificationResult]]:
        """Classify single-hand and two-hand (Mirror Dimension) mystic gestures."""
        empty_scores = {sp: 0.0 for sp in SIX_SPELLS}
        if not detections:
            return PoseClassificationResult(MysticSpell.NONE, 0.0, empty_scores, 0.0), {}

        per_hand_results: dict[int, PoseClassificationResult] = {}
        mirror_candidates: list[tuple[HandDetection, float]] = []

        for det in detections:
            feat = extract_hand_features(det.keypoints, palm_size=det.palm_size)
            if feat is None:
                per_hand_results[det.hand_id] = PoseClassificationResult(
                    MysticSpell.NONE, 0.0, dict(empty_scores), 0.0
                )
                continue

            scores, mirror_hand_conf, fist_conf = self.score_single_hand(feat)

            if circle_tracking_hand_id == det.hand_id and feat.ext_scores["index"] >= 0.45:
                if feat.curl_scores["ring"] >= 0.45 and feat.curl_scores["pinky"] >= 0.45:
                    scores[MysticSpell.SLING_RING] = max(scores[MysticSpell.SLING_RING], 0.65)

            mirror_candidates.append((det, mirror_hand_conf))
            chosen, conf = self._pick_winner(scores, fist_conf)
            per_hand_results[det.hand_id] = PoseClassificationResult(
                spell=chosen,
                confidence=conf,
                scores=scores,
                fist_confidence=fist_conf,
            )

        # Heuristic two-hand Mirror Dimension score
        mirror_pair_conf = 0.0
        if len(mirror_candidates) >= 2:
            for i in range(len(mirror_candidates)):
                for j in range(i + 1, len(mirror_candidates)):
                    d0, c0 = mirror_candidates[i]
                    d1, c1 = mirror_candidates[j]
                    pair_min = min(c0, c1)
                    avg_ps = max(1.0, 0.5 * (d0.palm_size + d1.palm_size))
                    wrist_dist = float(np.linalg.norm(d0.keypoints[WRIST_IDX] - d1.keypoints[WRIST_IDX])) / avg_ps
                    prox = _inv_ramp(wrist_dist, 2.4, self.mirror_max_wrist_dist_norm + 1.4)
                    cand_conf = _clamp01(pair_min * (0.45 + 0.55 * prox))
                    mirror_pair_conf = max(mirror_pair_conf, cand_conf)

        # If a real-hand CalibratedPoseModel is loaded, use it ONLY when top probability is confident;
        # otherwise fall back to the heuristic classifier.
        if self.calibrated_model is not None:
            vec = extract_frame_feature_vector(detections)
            probs = self.calibrated_model.predict_proba(vec)
            cal_scores = {sp: float(probs.get(sp, 0.0)) for sp in SIX_SPELLS}
            if self.exclude_mystical_channeling:
                cal_scores[MysticSpell.MYSTICAL_CHANNELING] = 0.0
            if len(detections) < 2:
                cal_scores[MysticSpell.MIRROR_DIMENSION] = 0.0
            none_prob = float(probs.get(MysticSpell.NONE, 0.0))
            max_fist = max((r.fist_confidence for r in per_hand_results.values()), default=0.0)

            ranked = sorted(cal_scores.items(), key=lambda kv: kv[1], reverse=True)
            top_spell, top_conf = ranked[0]
            second_conf = ranked[1][1] if len(ranked) > 1 else 0.0

            if top_conf >= self.calibrated_confidence_threshold and none_prob <= top_conf:
                if max_fist >= max(0.70, top_conf + 0.12):
                    chosen_spell, chosen_conf = MysticSpell.FIST, max_fist
                elif (top_conf - second_conf) < self.min_margin:
                    chosen_spell, chosen_conf = MysticSpell.NONE, top_conf
                else:
                    chosen_spell, chosen_conf = top_spell, top_conf

                if chosen_spell == MysticSpell.MIRROR_DIMENSION and len(detections) >= 2:
                    for hid in per_hand_results:
                        per_hand_results[hid].spell = MysticSpell.MIRROR_DIMENSION
                        per_hand_results[hid].confidence = chosen_conf
                        per_hand_results[hid].scores[MysticSpell.MIRROR_DIMENSION] = chosen_conf

                return (
                    PoseClassificationResult(
                        spell=chosen_spell,
                        confidence=chosen_conf,
                        scores=cal_scores,
                        fist_confidence=max_fist,
                    ),
                    per_hand_results,
                )

        agg_scores = {sp: 0.0 for sp in SIX_SPELLS}
        max_fist = 0.0
        for res in per_hand_results.values():
            max_fist = max(max_fist, res.fist_confidence)
            for sp in SIX_SPELLS:
                agg_scores[sp] = max(agg_scores[sp], res.scores.get(sp, 0.0))
        agg_scores[MysticSpell.MIRROR_DIMENSION] = mirror_pair_conf

        if mirror_pair_conf >= self.min_confidence:
            for hid in per_hand_results:
                per_hand_results[hid].spell = MysticSpell.MIRROR_DIMENSION
                per_hand_results[hid].confidence = mirror_pair_conf
                per_hand_results[hid].scores[MysticSpell.MIRROR_DIMENSION] = mirror_pair_conf
            return (
                PoseClassificationResult(
                    spell=MysticSpell.MIRROR_DIMENSION,
                    confidence=mirror_pair_conf,
                    scores=agg_scores,
                    fist_confidence=max_fist,
                ),
                per_hand_results,
            )

        best_spell, best_conf = self._pick_winner(agg_scores, max_fist)
        return (
            PoseClassificationResult(
                spell=best_spell,
                confidence=best_conf,
                scores=agg_scores,
                fist_confidence=max_fist,
            ),
            per_hand_results,
        )

    def _pick_winner(
        self,
        scores: dict[MysticSpell, float],
        fist_conf: float,
    ) -> tuple[MysticSpell, float]:
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_spell, top_conf = ranked[0]
        second_conf = ranked[1][1] if len(ranked) > 1 else 0.0

        if fist_conf >= max(0.68, top_conf + 0.10):
            return MysticSpell.FIST, fist_conf

        if top_conf < self.min_confidence:
            return MysticSpell.NONE, top_conf

        if (top_conf - second_conf) < self.min_margin and second_conf >= self.min_confidence:
            return MysticSpell.NONE, top_conf

        return top_spell, top_conf
