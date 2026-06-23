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
import logging
import os

from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.agent import root_agent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def convert_part(part) -> dict:
    part_dict = {}
    if hasattr(part, "text") and part.text is not None:
        part_dict["text"] = part.text
    elif hasattr(part, "function_call") and part.function_call is not None:
        fc = part.function_call
        part_dict["function_call"] = {
            "name": fc.name,
            "args": dict(fc.args) if fc.args else {},
        }
    elif hasattr(part, "function_response") and part.function_response is not None:
        fr = part.function_response
        part_dict["function_response"] = {
            "name": fr.name,
            "response": dict(fr.response) if fr.response else {},
        }
    return part_dict


def convert_event(event) -> dict:
    # Determine proper author
    author = event.author
    if not author:
        if event.content and event.content.role == "user":
            author = "user"
        else:
            author = "app"
    elif author == "expense_approval_workflow":
        author = "app"

    event_dict = {
        "author": author,
    }

    # Always ensure content is populated to satisfy API validation
    role = "user" if author == "user" else "model"
    parts_list = []

    if event.content:
        if hasattr(event.content, "role") and event.content.role:
            role = event.content.role

        if hasattr(event.content, "parts") and event.content.parts:
            for part in event.content.parts:
                p_dict = convert_part(part)
                if p_dict:
                    parts_list.append(p_dict)

    event_dict["content"] = {"role": role, "parts": parts_list}
    return event_dict


def run_scenario(case_id: str, prompt_text: str):
    logger.info(f"Running scenario: {case_id}")

    session_service = InMemorySessionService()
    session = session_service.create_session_sync(user_id="eval_user", app_name="app")
    runner = Runner(agent=root_agent, session_service=session_service, app_name="app")

    # 1. Run the first turn
    message = types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])

    events = list(
        runner.run(
            new_message=message,
            user_id="eval_user",
            session_id=session.id,
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        )
    )

    # 2. Check for HITL approval decision request
    interrupt_event = next(
        (
            e
            for e in events
            if any(fc.name == "adk_request_input" for fc in e.get_function_calls())
        ),
        None,
    )

    if interrupt_event:
        logger.info(f"Scenario {case_id} paused for Human-in-the-Loop review.")

        fresh_session = session_service.get_session_sync(
            app_name="app", user_id="eval_user", session_id=session.id
        )
        # Check if prompt injection was detected in session state
        is_injection = fresh_session.state.get("security_event", False)
        decision = "reject" if is_injection else "approve"
        logger.info(
            f"Automating HITL decision: {decision} (security_event: {is_injection})"
        )

        resume_message = types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        name="approval_decision",
                        id="approval_decision",
                        response={"result": decision},
                    )
                )
            ],
        )

        resume_events = list(
            runner.run(
                new_message=resume_message,
                user_id="eval_user",
                session_id=session.id,
                run_config=RunConfig(streaming_mode=StreamingMode.SSE),
            )
        )
        events.extend(resume_events)

    # 3. Retrieve all session events to convert to turns
    fresh_session = session_service.get_session_sync(
        app_name="app", user_id="eval_user", session_id=session.id
    )
    all_session_events = fresh_session.events

    turns = []
    current_turn = None
    for event in all_session_events:
        is_user = (event.author == "user") or (
            event.content and event.content.role == "user"
        )
        if is_user:
            if current_turn is not None:
                turns.append(current_turn)
            current_turn = {"turn_index": len(turns), "events": []}
        if current_turn is not None:
            current_turn["events"].append(convert_event(event))

    if current_turn is not None:
        turns.append(current_turn)

    # Extract final text response
    final_response_content = None
    for event in reversed(all_session_events):
        if event.content and event.content.role == "model" and event.content.parts:
            parts_text = [p.text for p in event.content.parts if p.text]
            if parts_text:
                final_response_content = {
                    "role": "model",
                    "parts": [{"text": t} for t in parts_text],
                }
                break

    if not final_response_content:
        final_response_content = {
            "role": "model",
            "parts": [{"text": "Workflow completed."}],
        }

    return turns, final_response_content


def main():
    dataset_path = "tests/eval/datasets/basic-dataset.json"
    output_path = "artifacts/traces/generated_traces.json"

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    with open(dataset_path) as f:
        dataset = json.load(f)

    eval_cases = []

    for case in dataset.get("eval_cases", []):
        case_id = case["eval_case_id"]
        prompt_text = case["prompt"]["parts"][0]["text"]

        turns, final_response_content = run_scenario(case_id, prompt_text)

        agents_dict = {
            "app": {
                "agent_id": "app",
                "instruction": "Expense approval workflow coordinator",
            },
            "risk_analyzer": {
                "agent_id": "risk_analyzer",
                "instruction": (
                    "You are an AI expense auditor. Analyze the provided expense report for any "
                    "risk factors (e.g. suspicious activity, policy compliance, unusual category pricing). "
                    "Provide a risk analysis and raise an alert if required."
                ),
            },
        }

        eval_cases.append(
            {
                "eval_case_id": case_id,
                "prompt": {"role": "user", "parts": [{"text": prompt_text}]},
                "responses": [{"response": final_response_content}],
                "agent_data": {"agents": agents_dict, "turns": turns},
            }
        )

    # Write to output file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"eval_cases": eval_cases}, f, indent=2)

    logger.info(
        f"Successfully generated traces for {len(eval_cases)} cases at {output_path}"
    )


if __name__ == "__main__":
    main()
