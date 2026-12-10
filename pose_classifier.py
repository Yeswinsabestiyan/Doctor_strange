"""Dedicated 21-keypoint Mystic Hand Pose Classifier for Doctor Strange seals."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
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


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _ramp(val: float, low: float, high: float) -> float:
    """Smoothly map val from [low, high] -> [0.0, 1.0]."""
    if high <= low:
        return 1.0 if val >= high else 0.0
    return _clamp01((val - low) / (high - low))


def _inv_ramp(val: float, low: float, high: float) -> float:
    """Smoothly map val from [low, high] -> [1.0, 0.0]."""
    return 1.0 - _ramp(val, low, high)


def _norm_dist(pts: np.ndarray, idx_a: int, idx_b: int, palm_size: float) -> float:
    return float(np.linalg.norm(pts[idx_a] - pts[idx_b])) / max(palm_size, 1e-6)


@dataclass
class HandPoseFeatures:
    """Extracted palm-normalized geometric descriptors from 21 keypoints."""

    palm_size: float
    ext_scores: dict[str, float]
    curl_scores: dict[str, float]
    tip_wrist: dict[str, float]
    thumb_ext: float
    thumb_tuck: float
    thumb_index_tip: float
    thumb_middle_tip: float
    thumb_index_mcp: float
    thumb_pinky_mcp: float
    index_middle_tip_dist: float
    middle_ring_tip_dist: float
    tilt_from_vertical_deg: float
    index_pinky_angle_deg: float


def extract_hand_features(
    keypoints: np.ndarray,
    palm_size: Optional[float] = None,
) -> Optional[HandPoseFeatures]:
    """Compute palm-normalized extension, curl, contact, and orientation features."""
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
        tw_low, tw_high = (1.16, 1.58) if name == "pinky" else (1.25, 1.75)
        tm_low, tm_high = (0.38, 0.72) if name == "pinky" else (0.45, 0.85)
        ext = min(_ramp(tw, tw_low, tw_high), _ramp(ratio, 1.03, 1.22), _ramp(tm, tm_low, tm_high))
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

    thumb_ext = min(_ramp(t_idx_mcp, 0.48, 0.76), _ramp(t_pnk_mcp, 0.85, 1.25))
    thumb_tuck = min(_inv_ramp(t_idx_mcp, 0.46, 0.74), _inv_ramp(t_pnk_mcp, 0.75, 1.12))

    # Hand tilt angle relative to upright vertical (0 deg = upright palm)
    axis = pts[MIDDLE_MCP_IDX] - pts[WRIST_IDX]
    tilt_deg = math.degrees(math.atan2(abs(float(axis[0])), max(1e-6, -float(axis[1]))))

    # Splay angle between index and pinky directions
    v_idx = pts[INDEX_TIP_IDX] - pts[INDEX_MCP_IDX]
    v_pnk = pts[PINKY_TIP_IDX] - pts[PINKY_MCP_IDX]
    norm_prod = float(np.linalg.norm(v_idx) * np.linalg.norm(v_pnk))
    if norm_prod > 1e-6:
        cos_a = max(-1.0, min(1.0, float(np.dot(v_idx, v_pnk)) / norm_prod))
        splay_deg = math.degrees(math.acos(cos_a))
    else:
        splay_deg = 0.0

    return HandPoseFeatures(
        palm_size=ps,
        ext_scores=ext_scores,
        curl_scores=curl_scores,
        tip_wrist=tip_wrist_map,
        thumb_ext=thumb_ext,
        thumb_tuck=thumb_tuck,
        thumb_index_tip=t_idx_tip,
        thumb_middle_tip=t_mid_tip,
        thumb_index_mcp=t_idx_mcp,
        thumb_pinky_mcp=t_pnk_mcp,
        index_middle_tip_dist=_norm_dist(pts, INDEX_TIP_IDX, MIDDLE_TIP_IDX, ps),
        middle_ring_tip_dist=_norm_dist(pts, MIDDLE_TIP_IDX, RING_TIP_IDX, ps),
        tilt_from_vertical_deg=tilt_deg,
        index_pinky_angle_deg=splay_deg,
    )


@dataclass
class PoseClassificationResult:
    """Per-frame classification output with confidence scores for all 6 mystic spells."""

    spell: MysticSpell
    confidence: float
    scores: dict[MysticSpell, float] = field(default_factory=dict)
    fist_confidence: float = 0.0


class MysticPoseClassifier:
    """Multi-feature 21-keypoint pose classifier for the 6 Mystic Hand Gestures & Seals."""

    def __init__(
        self,
        min_confidence: float = 0.55,
        min_margin: float = 0.08,
        mirror_max_wrist_dist_norm: float = 3.8,
        enable_stage2_only: bool = False,
    ) -> None:
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self.mirror_max_wrist_dist_norm = mirror_max_wrist_dist_norm
        # Staged verification flag; False enables all 6 spells
        self.enable_stage2_only = enable_stage2_only

    def score_single_hand(self, feat: HandPoseFeatures) -> tuple[dict[MysticSpell, float], float, float]:
        """Compute confidence scores in [0, 1] for single-hand spells, mirror-pinch hand, and fist."""
        e = feat.ext_scores
        c = feat.curl_scores

        # 1. WARD SEAL: upright index + pinky up, middle + ring curled tightly, thumb tucked
        upright_score = _inv_ramp(feat.tilt_from_vertical_deg, 28.0, 58.0)
        ward_core = min(e["index"], e["pinky"], c["middle"], c["ring"])
        ward_tight_curl = _inv_ramp(feat.tip_wrist["middle"], 0.95, 1.26)
        ward_narrow = _inv_ramp(feat.index_pinky_angle_deg, 32.0, 62.0)
        ward_conf = _clamp01(
            ward_core * (0.45 + 0.25 * upright_score + 0.15 * ward_tight_curl + 0.15 * ward_narrow)
            * (0.65 + 0.35 * feat.thumb_tuck)
        )

        # 2. MIRROR DIMENSION single-hand OK-pinch component:
        # Thumb tip + Index tip pinched, while Middle + Ring + Pinky extended
        ok_pinch = _inv_ramp(feat.thumb_index_tip, 0.28, 0.54)
        ok_three = (e["middle"] + e["ring"] + e["pinky"]) / 3.0
        ok_min_two = min(sorted((e["middle"], e["ring"], e["pinky"]), reverse=True)[:2])
        mirror_hand_conf = _clamp01(min(ok_pinch, ok_min_two) * (0.4 + 0.6 * ok_three))

        # 3. SLING RING GESTURE: index + middle extended together, ring + pinky curled, thumb tucked
        two_ext = min(e["index"], e["middle"])
        two_curl = min(c["ring"], c["pinky"])
        fingers_together = _inv_ramp(feat.index_middle_tip_dist, 0.45, 0.95)
        sling_conf = _clamp01(
            min(two_ext, two_curl) * (0.30 + 0.70 * feat.thumb_tuck) * (0.65 + 0.35 * fingers_together)
        )

        # 4. ASTRAL PROJECTION SEAL: index + middle extended, ring + pinky curled, thumb extended out
        astral_conf = _clamp01(
            min(two_ext, two_curl) * (0.20 + 0.80 * feat.thumb_ext)
        )

        # Stage 3 spells (disabled until Stage 3 enabled)
        shield_conf = 0.0
        channel_conf = 0.0
        if not self.enable_stage2_only:
            # 5. ELDRITCH SHIELD GESTURE (all 5 digits extended & spread)
            all_four = min(e["index"], e["middle"], e["ring"], e["pinky"])
            spread = _ramp(feat.index_middle_tip_dist + feat.middle_ring_tip_dist, 0.35, 0.80)
            shield_conf = _clamp01(min(all_four, 0.35 + 0.65 * feat.thumb_ext) * (0.7 + 0.3 * spread))

            # 6. MYSTICAL CHANNELING SEAL (index + pinky extended, ring curled,
            # tilted diagonal/horizontal orientation + wide splay + thumb-middle mudra)
            tilt_diag = _ramp(feat.tilt_from_vertical_deg, 25.0, 52.0)
            splay = _ramp(feat.index_pinky_angle_deg, 26.0, 52.0)
            thumb_mid_loop = _inv_ramp(feat.thumb_middle_tip, 0.24, 0.55)
            mid_forward = _ramp(feat.tip_wrist["middle"], 0.80, 1.12)
            mudra_cue = 0.50 * (0.5 + 0.5 * thumb_mid_loop) + 0.50 * mid_forward
            orient_cue = 0.55 * tilt_diag + 0.45 * splay
            channel_core = min(
                e["index"],
                e["pinky"],
                c["ring"],
                _inv_ramp(feat.tip_wrist["middle"], 1.22, 1.60),
            )
            channel_conf = _clamp01(channel_core * orient_cue * (0.4 + 0.6 * mudra_cue))

        # Dispel Fist: all 4 main fingers curled
        fist_conf = _clamp01(min(c["index"], c["middle"], c["ring"], c["pinky"]))

        scores = {
            MysticSpell.WARD_SEAL: ward_conf,
            MysticSpell.MIRROR_DIMENSION: 0.0,
            MysticSpell.SLING_RING: sling_conf,
            MysticSpell.ASTRAL_PROJECTION: astral_conf,
            MysticSpell.ELDRITCH_SHIELD: shield_conf,
            MysticSpell.MYSTICAL_CHANNELING: channel_conf,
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

            # While actively drawing a Sling Ring circle, stabilize SLING_RING against
            # mild thumb/middle foreshortening wobble.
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

        # Two-hand MIRROR DIMENSION SEAL check
        mirror_pair_conf = 0.0
        if len(mirror_candidates) >= 2:
            for i in range(len(mirror_candidates)):
                for j in range(i + 1, len(mirror_candidates)):
                    d0, c0 = mirror_candidates[i]
                    d1, c1 = mirror_candidates[j]
                    pair_min = min(c0, c1)
                    avg_ps = max(1.0, 0.5 * (d0.palm_size + d1.palm_size))
                    wrist_dist = float(np.linalg.norm(d0.keypoints[WRIST_IDX] - d1.keypoints[WRIST_IDX])) / avg_ps
                    prox = _inv_ramp(wrist_dist, 1.8, self.mirror_max_wrist_dist_norm + 1.0)
                    cand_conf = _clamp01(pair_min * (0.35 + 0.65 * prox))
                    mirror_pair_conf = max(mirror_pair_conf, cand_conf)

        # Update combined frame-level score table
        agg_scores = {sp: 0.0 for sp in SIX_SPELLS}
        max_fist = 0.0
        for res in per_hand_results.values():
            max_fist = max(max_fist, res.fist_confidence)
            for sp in SIX_SPELLS:
                agg_scores[sp] = max(agg_scores[sp], res.scores.get(sp, 0.0))
        agg_scores[MysticSpell.MIRROR_DIMENSION] = mirror_pair_conf

        if mirror_pair_conf >= self.min_confidence:
            for hid in per_hand_results:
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

        # Pick strongest single-hand spell (or FIST)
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
