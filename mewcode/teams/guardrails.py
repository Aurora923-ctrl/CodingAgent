"""Team runtime guardrails: global token budget tracking and worker turn timeout."""
from __future__ import annotations

import threading


class TeamBudgetExceededError(RuntimeError):
    """Raised when a team exceeds its configured global token budget."""

    def __init__(self, team_name: str, used_tokens: int, max_tokens: int) -> None:
        self.team_name = team_name
        self.used_tokens = used_tokens
        self.max_tokens = max_tokens
        super().__init__(
            f"Team '{team_name or 'default'}' exceeded token budget "
            f"({used_tokens:,}/{max_tokens:,} tokens)."
        )


class WorkerTimeoutError(TimeoutError):
    """Raised when a worker exceeds its configured per-turn wall-clock timeout."""

    def __init__(self, worker_name: str, timeout_seconds: float) -> None:
        self.worker_name = worker_name
        self.timeout_seconds = timeout_seconds
        super().__init__(
            f"Worker '{worker_name}' timed out after {timeout_seconds:.1f}s."
        )


class TeamBudgetTracker:
    """Thread-safe cumulative token budget tracker shared across team workers.

    Each worker reports its cumulative (input + output) token count via usage
    events, so storing max(previous, reported) per worker prevents double-counting
    while accurately aggregating total spend across concurrent teammates.
    """

    def __init__(
        self,
        max_total_tokens: int = 0,
        worker_turn_timeout_seconds: float = 0.0,
        team_name: str = "",
    ) -> None:
        self.max_total_tokens = max(0, int(max_total_tokens))
        self.worker_turn_timeout_seconds = max(0.0, float(worker_turn_timeout_seconds))
        self.team_name = team_name
        self._lock = threading.Lock()
        self._per_agent_tokens: dict[str, int] = {}

    def record_agent_tokens(self, agent_id: str, cumulative_tokens: int) -> bool:
        """Record an agent's cumulative token count and return True if budget is exceeded."""
        tokens = max(0, int(cumulative_tokens))
        with self._lock:
            prev = self._per_agent_tokens.get(agent_id, 0)
            if tokens > prev:
                self._per_agent_tokens[agent_id] = tokens
            total = sum(self._per_agent_tokens.values())
            return self.max_total_tokens > 0 and total >= self.max_total_tokens

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return sum(self._per_agent_tokens.values())

    def is_exceeded(self) -> bool:
        with self._lock:
            if self.max_total_tokens <= 0:
                return False
            return sum(self._per_agent_tokens.values()) >= self.max_total_tokens

    def remaining_tokens(self) -> int | None:
        with self._lock:
            if self.max_total_tokens <= 0:
                return None
            return max(0, self.max_total_tokens - sum(self._per_agent_tokens.values()))

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._per_agent_tokens)
