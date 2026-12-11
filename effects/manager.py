"""Coordinator for all Doctor Strange mystic effects and glow compositing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from effects.base import apply_additive_glow
from effects.energy_string import (
    STRING_CIRCLE_FADE_DURATION,
    STRING_CIRCLE_SUPPRESS_DEG,
    STRING_DROPOUT_GRACE,
    STRING_HIDE_STRAIGHTNESS,
    STRING_MIN_DISPLACEMENT_FACTOR,
    STRING_SHOW_STRAIGHTNESS,
    STRING_STOP_FADE_DURATION,
    EnergyString,
)
from effects.particles import ParticleManager
from effects.portal import MysticPortal
from effects.shield import MandalaShield
from effects.spells import (
    AstralProjectionEffect,
    MirrorDimensionEffect,
    MysticalChannelingEffect,
    WardBarrier,
)
from gestures import GestureEvent, GestureEventType, GestureType, HandGestureState
from pose_classifier import MysticSpell


# Smoothstep easing function for natural fade transitions
def smoothstep(x: float) -> float:
    """Smoothstep easing: 3x² - 2x³ for 0 ≤ x ≤ 1."""
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


# Grace period constants (seconds) - prevents flicker on gesture transitions
GRACE_PERIOD_SPELL = 0.35    # Grace after spell deactivation
GRACE_PERIOD_PORTAL = 0.45   # Longer grace for portal completion
GRACE_PERIOD_SHIELD = 0.25   # Shield/ward grace
GRACE_PERIOD_STRING = 0.20   # Energy string grace


@dataclass
class _HandEffects:
    shield: MandalaShield = field(default_factory=MandalaShield)
    ward: WardBarrier = field(default_factory=WardBarrier)
    astral: AstralProjectionEffect = field(default_factory=AstralProjectionEffect)
    channel: MysticalChannelingEffect = field(default_factory=MysticalChannelingEffect)
    portal: MysticPortal = field(default_factory=MysticPortal)
    energy_string: EnergyString = field(default_factory=EnergyString)
    pinch_anchor: tuple[float, float] | None = None
    point_anchor: tuple[float, float] | None = None
    point_last_tip: tuple[float, float] | None = None
    point_path_len: float = 0.0
    point_suppressed_by_circle: bool = False
    missing_time: float = 0.0
    # Per-effect grace timers (seconds remaining)
    shield_grace: float = 0.0
    ward_grace: float = 0.0
    astral_grace: float = 0.0
    channel_grace: float = 0.0
    portal_grace: float = 0.0
    string_grace: float = 0.0


class EffectsManager:
    """Manages per-hand and two-hand Doctor Strange effects with conflict resolution."""

    def __init__(
        self,
        blur_ksize: tuple[int, int] = (15, 15),
        dropout_grace_sec: float = 0.20,
    ) -> None:
        self.blur_ksize = blur_ksize
        self.dropout_grace_sec = max(0.0, float(dropout_grace_sec))
        self.particles = ParticleManager()
        self._hand_effects: dict[int, _HandEffects] = {}
        self.mirror_dimension = MirrorDimensionEffect()
        self._mirror_missing_time: float = 0.0

    def _get_effects(self, hand_id: int) -> _HandEffects:
        return self._hand_effects.setdefault(hand_id, _HandEffects())

    def has_active_portal(self) -> bool:
        """Return True if any hand currently has an active portal."""
        return any(fx.portal.fade.active for fx in self._hand_effects.values())

    def _start_grace(self, fx: _HandEffects, effect_type: str) -> None:
        """Start grace period for an effect to prevent flicker."""
        if effect_type == "shield":
            fx.shield_grace = GRACE_PERIOD_SHIELD
        elif effect_type == "ward":
            fx.ward_grace = GRACE_PERIOD_SPELL
        elif effect_type == "astral":
            fx.astral_grace = GRACE_PERIOD_SPELL
        elif effect_type == "channel":
            fx.channel_grace = GRACE_PERIOD_SPELL
        elif effect_type == "portal":
            fx.portal_grace = GRACE_PERIOD_PORTAL
        elif effect_type == "string":
            fx.string_grace = GRACE_PERIOD_STRING

    def _tick_grace(self, fx: _HandEffects, dt: float) -> None:
        """Decrement all grace timers."""
        fx.shield_grace = max(0.0, fx.shield_grace - dt)
        fx.ward_grace = max(0.0, fx.ward_grace - dt)
        fx.astral_grace = max(0.0, fx.astral_grace - dt)
        fx.channel_grace = max(0.0, fx.channel_grace - dt)
        fx.portal_grace = max(0.0, fx.portal_grace - dt)
        fx.string_grace = max(0.0, fx.string_grace - dt)

    def _is_in_grace(self, fx: _HandEffects, effect_type: str) -> bool:
        """Check if effect is in grace period."""
        if effect_type == "shield":
            return fx.shield_grace > 0.0
        elif effect_type == "ward":
            return fx.ward_grace > 0.0
        elif effect_type == "astral":
            return fx.astral_grace > 0.0
        elif effect_type == "channel":
            return fx.channel_grace > 0.0
        elif effect_type == "portal":
            return fx.portal_grace > 0.0
        elif effect_type == "string":
            return fx.string_grace > 0.0
        return False

    def _deactivate_all_hand_spells(self, fx: _HandEffects, include_portal: bool = False) -> None:
        fx.shield.deactivate()
        fx.ward.deactivate()
        fx.astral.deactivate()
        fx.channel.deactivate()
        fx.energy_string.deactivate()
        if include_portal:
            fx.portal.deactivate()
            fx.pinch_anchor = None

    def update(
        self,
        dt: float,
        hand_states: Iterable[HandGestureState],
        events: Iterable[GestureEvent],
    ) -> None:
        """Apply gesture events, sync active spell effects, prevent conflicts, and step particles."""
        state_list = list(hand_states)
        state_by_id = {st.hand_id: st for st in state_list}
        for st in state_list:
            self._get_effects(st.hand_id)

        for ev in events:
            fx = self._get_effects(ev.hand_id)
            if ev.event_type == GestureEventType.PALM_OPEN:
                self._deactivate_all_hand_spells(fx)
                fx.shield.activate(ev.palm_center, ev.palm_size)
            elif ev.event_type == GestureEventType.FIST:
                self._deactivate_all_hand_spells(fx, include_portal=True)
                self.mirror_dimension.deactivate()
                self.particles.spawn_burst(ev.palm_center, count=18)
            elif ev.event_type == GestureEventType.CIRCLE_COMPLETE:
                portal_center = ev.circle_center if ev.circle_center is not None else ev.index_tip
                fx.portal.activate(portal_center, ev.palm_size, radius=ev.circle_radius)
                fx.point_suppressed_by_circle = True
                fx.energy_string.fade_out(duration=STRING_CIRCLE_FADE_DURATION)
                self.particles.spawn_ring_sparks(
                    portal_center,
                    fx.portal.radius,
                    count=14,
                    tangential_speed=220.0,
                )
            elif ev.event_type == GestureEventType.POINT_START:
                fx.point_anchor = ev.index_tip
                fx.point_last_tip = ev.index_tip
                fx.point_path_len = 0.0
                fx.point_suppressed_by_circle = False
            elif ev.event_type == GestureEventType.POINT_END:
                if fx.energy_string.fade.active:
                    fx.energy_string.fade_out(
                        duration=STRING_STOP_FADE_DURATION,
                        particles=self.particles,
                        end_sparks=5,
                    )
                fx.point_anchor = None
                fx.point_last_tip = None
                fx.point_path_len = 0.0
                fx.point_suppressed_by_circle = False
            elif ev.event_type == GestureEventType.SPELL_START:
                if ev.spell == MysticSpell.WARD_SEAL:
                    self._deactivate_all_hand_spells(fx)
                    self.mirror_dimension.deactivate()
                    fx.ward.activate(ev.palm_center, ev.palm_size)
                elif ev.spell == MysticSpell.ELDRITCH_SHIELD:
                    self._deactivate_all_hand_spells(fx)
                    self.mirror_dimension.deactivate()
                    fx.shield.activate(ev.palm_center, ev.palm_size)
                elif ev.spell == MysticSpell.ASTRAL_PROJECTION:
                    self._deactivate_all_hand_spells(fx)
                    self.mirror_dimension.deactivate()
                    fx.astral.activate(ev.palm_center, ev.palm_size)
                elif ev.spell == MysticSpell.MYSTICAL_CHANNELING:
                    self._deactivate_all_hand_spells(fx)
                    self.mirror_dimension.deactivate()
                    fx.channel.activate(ev.palm_center, ev.index_tip, ev.palm_size)
                elif ev.spell == MysticSpell.MIRROR_DIMENSION and len(state_list) >= 2:
                    for hfx in self._hand_effects.values():
                        self._deactivate_all_hand_spells(hfx)
                    s0, s1 = state_list[0], state_list[1]
                    self.mirror_dimension.activate(
                        s0.palm_center,
                        s1.palm_center,
                        0.5 * (s0.palm_size + s1.palm_size),
                    )
            elif ev.event_type == GestureEventType.SPELL_END:
                if ev.spell == MysticSpell.MIRROR_DIMENSION:
                    self.mirror_dimension.deactivate()
                elif ev.spell == MysticSpell.WARD_SEAL:
                    fx.ward.deactivate()
                    self._start_grace(fx, "ward")
                elif ev.spell == MysticSpell.ELDRITCH_SHIELD:
                    fx.shield.deactivate()
                    self._start_grace(fx, "shield")
                elif ev.spell == MysticSpell.ASTRAL_PROJECTION:
                    fx.astral.deactivate()
                    self._start_grace(fx, "astral")
                elif ev.spell == MysticSpell.MYSTICAL_CHANNELING:
                    fx.channel.deactivate()
                    self._start_grace(fx, "channel")

        # Check frame-level two-hand Mirror Dimension active state
        mirror_active = any(st.spell == MysticSpell.MIRROR_DIMENSION for st in state_list) and len(state_list) >= 2
        if mirror_active:
            self._mirror_missing_time = 0.0
            s0, s1 = state_list[0], state_list[1]
            self.mirror_dimension.activate(
                s0.palm_center,
                s1.palm_center,
                0.5 * (s0.palm_size + s1.palm_size),
            )
            self.mirror_dimension.update(
                dt,
                center_a=s0.palm_center,
                center_b=s1.palm_center,
                palm_size=0.5 * (s0.palm_size + s1.palm_size),
                particles=self.particles,
            )
        else:
            if self.mirror_dimension.fade.active:
                self._mirror_missing_time += dt
                if self._mirror_missing_time >= self.dropout_grace_sec:
                    self.mirror_dimension.deactivate()
            else:
                self._mirror_missing_time = 0.0
            self.mirror_dimension.update(dt, particles=self.particles)

        # Time-based particle spawning for POINT/SLING_RING (spawn every N seconds)
        POINT_SPAWN_INTERVAL = 0.05  # 20 Hz particle spawn rate
        self._point_spawn_accumulator = getattr(self, '_point_spawn_accumulator', 0.0)

        to_remove: list[int] = []
        for hand_id, fx in self._hand_effects.items():
            st = state_by_id.get(hand_id)
            if st is None:
                # Hand missing: retain last valid effect state during dropout grace period, then deactivate
                fx.missing_time += dt
                if fx.missing_time >= self.dropout_grace_sec:
                    fx.shield.deactivate()
                    fx.ward.deactivate()
                    fx.astral.deactivate()
                    fx.channel.deactivate()
                    fx.portal.deactivate()
                if fx.missing_time >= STRING_DROPOUT_GRACE and fx.energy_string.fade.active:
                    fx.energy_string.fade_out(duration=STRING_STOP_FADE_DURATION)

                fx.shield.update(dt, particles=self.particles)
                fx.ward.update(dt, particles=self.particles)
                fx.astral.update(dt, particles=self.particles)
                fx.channel.update(dt, particles=self.particles)
                fx.portal.update(dt, particles=self.particles)
                fx.energy_string.update(dt, particles=self.particles)
            else:
                fx.missing_time = 0.0
                spell = st.spell
                if mirror_active:
                    self._deactivate_all_hand_spells(fx)
                else:
                    # Shield/Ward with grace period - don't deactivate immediately
                    should_shield = spell == MysticSpell.ELDRITCH_SHIELD or st.confirmed_gesture == GestureType.OPEN_PALM
                    if should_shield:
                        fx.shield.activate(st.palm_center, st.palm_size)
                        fx.shield_grace = 0.0
                    elif fx.shield.fade.active:
                        if not self._is_in_grace(fx, "shield"):
                            self._start_grace(fx, "shield")
                        elif fx.shield_grace <= dt:
                            fx.shield.deactivate()

                    should_ward = spell == MysticSpell.WARD_SEAL
                    if should_ward:
                        fx.ward.activate(st.palm_center, st.palm_size)
                        fx.ward_grace = 0.0
                    elif fx.ward.fade.active:
                        if not self._is_in_grace(fx, "ward"):
                            self._start_grace(fx, "ward")
                        elif fx.ward_grace <= dt:
                            fx.ward.deactivate()

                    should_astral = spell == MysticSpell.ASTRAL_PROJECTION
                    if should_astral:
                        fx.astral.activate(st.palm_center, st.palm_size)
                        fx.astral_grace = 0.0
                    elif fx.astral.fade.active:
                        if not self._is_in_grace(fx, "astral"):
                            self._start_grace(fx, "astral")
                        elif fx.astral_grace <= dt:
                            fx.astral.deactivate()

                    should_channel = spell == MysticSpell.MYSTICAL_CHANNELING
                    if should_channel:
                        fx.channel.activate(st.palm_center, st.index_tip, st.palm_size)
                        fx.channel_grace = 0.0
                    elif fx.channel.fade.active:
                        if not self._is_in_grace(fx, "channel"):
                            self._start_grace(fx, "channel")
                        elif fx.channel_grace <= dt:
                            fx.channel.deactivate()

                    # POINT-drag energy string with circle disambiguation
                    if st.confirmed_gesture == GestureType.POINT:
                        if fx.point_anchor is None:
                            fx.point_anchor = st.index_tip
                            fx.point_last_tip = st.index_tip
                            fx.point_path_len = 0.0
                            fx.point_suppressed_by_circle = False
                        elif fx.point_last_tip is not None:
                            fx.point_path_len += math.hypot(
                                st.index_tip[0] - fx.point_last_tip[0],
                                st.index_tip[1] - fx.point_last_tip[1],
                            )
                            fx.point_last_tip = st.index_tip

                        disp = math.hypot(
                            st.index_tip[0] - fx.point_anchor[0],
                            st.index_tip[1] - fx.point_anchor[1],
                        )
                        straightness = disp / max(fx.point_path_len, disp, 1e-6)

                        if st.circle_swept_deg >= STRING_CIRCLE_SUPPRESS_DEG:
                            fx.point_suppressed_by_circle = True
                            if fx.energy_string.fade.active:
                                fx.energy_string.fade_out(duration=STRING_CIRCLE_FADE_DURATION)
                        elif not fx.point_suppressed_by_circle:
                            if not fx.energy_string.fade.active:
                                if (
                                    disp > STRING_MIN_DISPLACEMENT_FACTOR * st.palm_size
                                    and straightness > STRING_SHOW_STRAIGHTNESS
                                ):
                                    fx.energy_string.activate(fx.point_anchor, st.index_tip, st.palm_size)
                            else:
                                if straightness < STRING_HIDE_STRAIGHTNESS:
                                    fx.energy_string.fade_out(
                                        duration=STRING_STOP_FADE_DURATION,
                                        particles=self.particles,
                                        end_sparks=4,
                                    )
                                else:
                                    fx.energy_string.activate(fx.point_anchor, st.index_tip, st.palm_size)
                    else:
                        if fx.energy_string.fade.active:
                            fx.energy_string.fade_out(
                                duration=STRING_STOP_FADE_DURATION,
                                particles=self.particles,
                                end_sparks=5,
                            )
                        fx.point_anchor = None
                        fx.point_last_tip = None
                        fx.point_path_len = 0.0
                        fx.point_suppressed_by_circle = False

                # Time-based particle spawning for POINT/SLING_RING
                if st.confirmed_gesture == GestureType.POINT or spell == MysticSpell.SLING_RING:
                    self._point_spawn_accumulator += dt
                    while self._point_spawn_accumulator >= POINT_SPAWN_INTERVAL:
                        self._point_spawn_accumulator -= POINT_SPAWN_INTERVAL
                        self.particles.spawn(
                            x=st.index_tip[0],
                            y=st.index_tip[1],
                            vx=0.0,
                            vy=15.0,
                            life=0.28,
                            size=2.2,
                            color=(35, 160, 255),
                        )

                fx.shield.update(dt, center=st.palm_center, palm_size=st.palm_size, particles=self.particles)
                fx.ward.update(dt, center=st.palm_center, palm_size=st.palm_size, particles=self.particles)
                fx.astral.update(dt, center=st.palm_center, palm_size=st.palm_size, particles=self.particles)
                fx.channel.update(dt, center=st.palm_center, tip=st.index_tip, palm_size=st.palm_size, particles=self.particles)
                fx.portal.update(dt, particles=self.particles)

                fx.energy_string.update(
                    dt,
                    start=fx.point_anchor,
                    end=st.index_tip,
                    palm_size=st.palm_size,
                    particles=self.particles,
                )

            # Tick grace timers
            self._tick_grace(fx, dt)

            # Clean up hands with no active effects after dropout grace expires
            if (
                st is None
                and fx.missing_time >= self.dropout_grace_sec
                and not fx.shield.is_visible
                and not fx.ward.is_visible
                and not fx.astral.is_visible
                and not fx.channel.is_visible
                and not fx.portal.is_visible
                and not fx.energy_string.is_visible
            ):
                to_remove.append(hand_id)

        for hand_id in to_remove:
            del self._hand_effects[hand_id]

        self.particles.update(dt)

    def render(self, frame: np.ndarray) -> np.ndarray:
        """Render all active effects + particles with Gaussian blur additive glow."""
        has_particles = len(self.particles.particles) > 0
        has_fx = self.mirror_dimension.is_visible or any(
            fx.shield.is_visible
            or fx.ward.is_visible
            or fx.astral.is_visible
            or fx.channel.is_visible
            or fx.portal.is_visible
            or fx.energy_string.is_visible
            for fx in self._hand_effects.values()
        )
        if not has_particles and not has_fx:
            return frame

        layer = np.zeros_like(frame)
        self.mirror_dimension.render(layer)
        for fx in self._hand_effects.values():
            fx.shield.render(layer)
            fx.ward.render(layer)
            fx.astral.render(layer)
            fx.channel.render(layer)
            fx.portal.render(layer)
            fx.energy_string.render(layer)
        self.particles.render(layer)

        return apply_additive_glow(frame, layer, blur_ksize=self.blur_ksize)
