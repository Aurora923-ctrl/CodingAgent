import pytest

from mewcode.agent import ToolResultEvent
from mewcode.tools.base import ToolErrorCode, ToolOutcome, ToolResult


def test_tool_result_is_error_is_derived_from_outcome():
    success = ToolResult(output="done")
    rejected = ToolResult.not_started("blocked", ToolErrorCode.PERMISSION_DENIED)
    unknown = ToolResult.unknown("check state")

    assert success.is_error is False
    assert rejected.is_error is True
    assert rejected.outcome is ToolOutcome.NOT_STARTED
    assert unknown.is_error is True
    assert unknown.outcome is ToolOutcome.UNKNOWN


@pytest.mark.parametrize(
    "kwargs",
    [
        {"outcome": ToolOutcome.SUCCEEDED, "error_code": ToolErrorCode.TIMEOUT},
        {"outcome": ToolOutcome.FAILED},
        {"outcome": "in_progress", "error_code": ToolErrorCode.INTERNAL_ERROR},
        {"outcome": ToolOutcome.UNKNOWN, "error_code": "guessed_code"},
    ],
)
def test_tool_result_rejects_invalid_state_combinations(kwargs):
    with pytest.raises((TypeError, ValueError)):
        ToolResult(output="result", **kwargs)


def test_tool_result_event_rejects_mismatched_error_metadata():
    with pytest.raises(ValueError):
        ToolResultEvent(
            tool_id="call-1",
            tool_name="Bash",
            output="done",
            outcome=ToolOutcome.SUCCEEDED,
            error_code=ToolErrorCode.TIMEOUT,
            elapsed=0.1,
        )
