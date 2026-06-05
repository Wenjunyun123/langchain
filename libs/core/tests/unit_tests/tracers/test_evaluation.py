import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock

from langsmith.evaluation.evaluator import EvaluationResult
from langsmith.schemas import Run

from langchain_core.tracers.evaluation import EvaluatorCallbackHandler


def test_log_evaluation_feedback_forwards_feedback_config() -> None:
    """Feedback config is preserved when evaluator results become feedback."""
    client = MagicMock()
    tracer = EvaluatorCallbackHandler(evaluators=[], client=client)
    run = Run(
        id=uuid.uuid4(),
        name="test",
        inputs={},
        run_type="chain",
        start_time=datetime.now(timezone.utc),
    )
    feedback_config = {"type": "continuous", "min": 0, "max": 1}
    evaluation_result = EvaluationResult(
        key="correctness",
        score=1,
        feedback_config=feedback_config,
    )

    tracer._log_evaluation_feedback(evaluation_result, run)

    client.create_feedback.assert_called_once()
    assert client.create_feedback.call_args.kwargs["feedback_config"] == feedback_config
