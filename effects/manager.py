"""Coordinator for all Doctor Strange mystic effects and glow compositing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from effects.base import apply_additive_glow
from effects.energy_string import EnergyString
from effects.particles import ParticleManager
from effects.portal import MysticPortal
from effects.shield import MandalaShield
from gestures import GestureEvent, GestureEventType, GestureType, HandGestureState


@dataclass
class _HandEffects:
    shield: MandalaShield = field(default_factory=MandalaShield)
    portal: MysticPortal = field(default_factory=MysticPortal)
    energy_string: EnergyString = field(default_factory=EnergyString)
    pinch_anchor: tuple[float, float] | None = None


class EffectsManager:
    """Manages per-hand Doctor Strange effects, particles, and glow blending."""

    def __init__(self, blur_ksize: tuple[int, int] = (15, 15)) -> None:
        self.blur_ksize = blur_ksize
        self.particles = ParticleManager()
        self._hand_effects: dict[int, _HandEffects] = {}

    def _get_effects(self, hand_id: int) -> _HandEffects:
        return self._hand_effects.setdefault(hand_id, _HandEffects())

    def update(
        self,
        dt: float,
        hand_states: Iterable[HandGestureState],
        events: Iterable[GestureEvent],
    ) -> None:
        """Apply gesture events, update active/fading effects, and step particles."""
        state_by_id = {st.hand_id: st for st in hand_states}

        for ev in events:
            fx = self._get_effects(ev.hand_id)
            if ev.event_type == GestureEventType.PALM_OPEN:
                fx.shield.activate(ev.palm_center, ev.palm_size)
            elif ev.event_type == GestureEventType.FIST:
                fx.shield.deactivate()
                fx.portal.deactivate()
                fx.energy_string.deactivate()
                fx.pinch_anchor = None
                self.particles.spawn_burst(ev.palm_center, count=18)
            elif ev.event_type == GestureEventType.CIRCLE_COMPLETE:
                portal_center = ev.circle_center if ev.circle_center is not None else ev.index_tip
                fx.portal.activate(portal_center, ev.palm_size, radius=ev.circle_radius)
                self.particles.spawn_ring_sparks(
                    portal_center,
                    fx.portal.radius,
                    count=14,
                    tangential_speed=220.0,
                )
            elif ev.event_type == GestureEventType.PINCH_START:
                fx.pinch_anchor = ev.palm_center
                fx.energy_string.activate(fx.pinch_anchor, ev.pinch_point, ev.palm_size)
            elif ev.event_type == GestureEventType.PINCH_HOLD:
                anchor = fx.pinch_anchor if fx.pinch_anchor is not None else ev.palm_center
                fx.energy_string.activate(anchor, ev.pinch_point, ev.palm_size)
            elif ev.event_type == GestureEventType.PINCH_END:
                fx.energy_string.deactivate()
                fx.pinch_anchor = None

        # Keep continuous effect positions synced with tracked hands; fade out if gesture left
        pinched_hands = [
            st for st in state_by_id.values() if st.confirmed_gesture == GestureType.PINCH
        ]

        to_remove: list[int] = []
        for hand_id, fx in self._hand_effects.items():
            st = state_by_id.get(hand_id)
            if st is None:
                fx.shield.deactivate()
                fx.portal.deactivate()
                fx.energy_string.deactivate()
                fx.shield.update(dt, particles=self.particles)
                fx.portal.update(dt, particles=self.particles)
                fx.energy_string.update(dt, particles=self.particles)
            else:
                if st.confirmed_gesture != GestureType.OPEN_PALM:
                    fx.shield.deactivate()
                if st.confirmed_gesture != GestureType.PINCH:
                    fx.energy_string.deactivate()

                if st.confirmed_gesture == GestureType.POINT:
                    self.particles.spawn(
                        x=st.index_tip[0],
                        y=st.index_tip[1],
                        vx=0.0,
                        vy=15.0,
                        life=0.28,
                        size=2.2,
                        color=(35, 160, 255),
                    )

                fx.shield.update(
                    dt,
                    center=st.palm_center,
                    palm_size=st.palm_size,
                    particles=self.particles,
                )
                fx.portal.update(
                    dt,
                    particles=self.particles,
                )

                # If two hands are pinching simultaneously, connect them; otherwise anchor-to-pinch
                if len(pinched_hands) >= 2 and st.confirmed_gesture == GestureType.PINCH:
                    other = next((h for h in pinched_hands if h.hand_id != hand_id), None)
                    start_pt = st.pinch_point
                    end_pt = other.pinch_point if other is not None else st.palm_center
                else:
                    start_pt = fx.pinch_anchor if fx.pinch_anchor is not None else st.palm_center
                    end_pt = st.pinch_point

                fx.energy_string.update(
                    dt,
                    start=start_pt,
                    end=end_pt,
                    palm_size=st.palm_size,
                    particles=self.particles,
                )

            if (
                st is None
                and not fx.shield.is_visible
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
        has_fx = any(
            fx.shield.is_visible or fx.portal.is_visible or fx.energy_string.is_visible
            for fx in self._hand_effects.values()
        )
        if not has_particles and not has_fx:
            return frame

        layer = np.zeros_like(frame)
        for fx in self._hand_effects.values():
            fx.shield.render(layer)
            fx.portal.render(layer)
            fx.energy_string.render(layer)
        self.particles.render(layer)

        return apply_additive_glow(frame, layer, blur_ksize=self.blur_ksize)
