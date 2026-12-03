"""Alert hysteresis state machine to prevent flickering from single-window spikes (PRD Section 20)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class _TrackHysteresisState:
    active: bool = False
    high_streak: int = 0
    low_streak: int = 0


class HysteresisController:
    """Per-track N-high / M-low hysteresis controller.

    Requires `consecutive_high` (N) consecutive windows >= `alert_threshold` to trigger,
    and `consecutive_low` (M) consecutive windows <= `clear_threshold` to clear.
    """

    def __init__(
        self,
        alert_threshold: float = 60.0,
        clear_threshold: float = 40.0,
        consecutive_high: int = 3,
        consecutive_low: int = 5,
    ) -> None:
        if clear_threshold > alert_threshold:
            raise ValueError("clear_threshold must be <= alert_threshold.")
        if consecutive_high < 1 or consecutive_low < 1:
            raise ValueError("consecutive_high and consecutive_low must be >= 1.")

        self.alert_threshold = float(alert_threshold)
        self.clear_threshold = float(clear_threshold)
        self.consecutive_high = int(consecutive_high)
        self.consecutive_low = int(consecutive_low)
        self._states: dict[int, _TrackHysteresisState] = {}

    def reset(self) -> None:
        self._states.clear()

    def update(self, track_id: int, risk_score: float) -> str:
        """Update track state with a window risk_score.

        Returns transition event: 'triggered', 'ongoing', 'cleared', or 'idle'.
        """
        st = self._states.setdefault(int(track_id), _TrackHysteresisState())
        score = float(risk_score)

        if not st.active:
            if score >= self.alert_threshold:
                st.high_streak += 1
            else:
                st.high_streak = 0
            st.low_streak = 0

            if st.high_streak >= self.consecutive_high:
                st.active = True
                st.high_streak = 0
                return "triggered"
            return "idle"

        # Currently active alert
        if score <= self.clear_threshold:
            st.low_streak += 1
        else:
            st.low_streak = 0

        if st.low_streak >= self.consecutive_low:
            st.active = False
            st.low_streak = 0
            return "cleared"
        return "ongoing"

    def is_active(self, track_id: int) -> bool:
        st = self._states.get(int(track_id))
        return bool(st.active) if st else False
