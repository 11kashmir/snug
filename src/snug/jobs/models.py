"""Job states and the rules for moving between them."""

from enum import StrEnum

from pydantic import BaseModel

from snug.domain.llm import LLMRequest, LLMResult


class JobState(StrEnum):
    QUEUED = "queued"
    SUBMITTED = "submitted"
    COMPLETED = "completed"  # the result is stored
    FAILED = "failed"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


# Each state maps to the states it may move to. Final states move nowhere.
TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    JobState.QUEUED: frozenset({JobState.SUBMITTED, JobState.CANCELLED, JobState.FAILED}),
    JobState.SUBMITTED: frozenset(
        {JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED, JobState.EXPIRED}
    ),
    JobState.COMPLETED: frozenset(),
    JobState.FAILED: frozenset(),
    JobState.CANCELLED: frozenset(),
    JobState.EXPIRED: frozenset(),
}

FINAL_STATES = frozenset(state for state, targets in TRANSITIONS.items() if not targets)


def sources_for(target: JobState) -> list[JobState]:
    """The states a job may be in for a move to ``target`` to be legal."""
    return [state for state, targets in TRANSITIONS.items() if target in targets]


class Job(BaseModel):
    id: str
    created_at: str
    updated_at: str
    endpoint: str
    model: str
    request: LLMRequest
    state: JobState
    batch_id: str | None = None
    custom_id: str | None = None
    result: LLMResult | None = None
    error: str | None = None
    attempts: int = 0
    purpose: str
    external_ref: str | None = None
