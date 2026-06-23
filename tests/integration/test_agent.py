# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json

from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.agent import root_agent


def test_auto_approve() -> None:
    """Tests that expenses under $100 are auto-approved instantly without LLM."""
    session_service = InMemorySessionService()
    session = session_service.create_session_sync(user_id="test_user", app_name="test")
    runner = Runner(agent=root_agent, session_service=session_service, app_name="test")

    expense_data = {
        "amount": 45.50,
        "submitter": "Alice",
        "category": "Meals",
        "description": "Lunch with client",
        "date": "2026-06-23",
    }
    payload = {"data": expense_data}
    message = types.Content(
        role="user", parts=[types.Part.from_text(text=json.dumps(payload))]
    )

    events = list(
        runner.run(
            new_message=message,
            user_id="test_user",
            session_id=session.id,
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        )
    )

    assert len(events) > 0, "Expected at least one event"

    # Verify that the expense was approved (finding the event with 'status' in output)
    output_event = next(
        (
            e
            for e in events
            if e.output is not None
            and isinstance(e.output, dict)
            and "status" in e.output
        ),
        None,
    )
    assert output_event is not None, (
        "Expected an event containing workflow approval status"
    )
    assert output_event.output["status"] == "APPROVED"
    assert output_event.output["decision_by"] == "system"
    assert output_event.output["amount"] == 45.50
    assert output_event.output["submitter"] == "Alice"


def test_hitl_approval() -> None:
    """Tests that expenses of $100 or more trigger risk analysis, pause for human approval, and then complete."""
    session_service = InMemorySessionService()
    session = session_service.create_session_sync(user_id="test_user", app_name="test")
    runner = Runner(agent=root_agent, session_service=session_service, app_name="test")

    expense_data = {
        "amount": 250.00,
        "submitter": "Bob",
        "category": "Travel",
        "description": "Conference flight ticket",
        "date": "2026-06-23",
    }
    payload = {"data": expense_data}
    message = types.Content(
        role="user", parts=[types.Part.from_text(text=json.dumps(payload))]
    )

    # 1. Run the first turn - should pause for Human-in-the-Loop approval
    events = list(
        runner.run(
            new_message=message,
            user_id="test_user",
            session_id=session.id,
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        )
    )

    assert len(events) > 0, "Expected at least one event"

    # Find the interrupt event by checking for adk_request_input function call
    interrupt_event = next(
        (
            e
            for e in events
            if any(fc.name == "adk_request_input" for fc in e.get_function_calls())
        ),
        None,
    )
    assert interrupt_event is not None, (
        "Expected workflow to be interrupted for HITL review"
    )

    # 2. Resume session by sending the human approval decision
    resume_message = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    name="approval_decision",
                    id="approval_decision",
                    response={"result": "approve"},
                )
            )
        ],
    )

    resume_events = list(
        runner.run(
            new_message=resume_message,
            user_id="test_user",
            session_id=session.id,
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        )
    )

    # Verify that the expense is approved and decision is marked as human
    output_event = next(
        (
            e
            for e in resume_events
            if e.output is not None
            and isinstance(e.output, dict)
            and "status" in e.output
        ),
        None,
    )
    assert output_event is not None, (
        "Expected an event containing workflow output after resume"
    )
    assert output_event.output["status"] == "APPROVED"
    assert output_event.output["decision_by"] == "human"
    assert output_event.output["amount"] == 250.00
    assert output_event.output["submitter"] == "Bob"
