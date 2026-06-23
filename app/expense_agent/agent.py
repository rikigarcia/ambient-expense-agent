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

import base64
import json
import os
import re
from typing import Any

import google.auth
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.apps import App, ResumabilityConfig
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.models import Gemini
from google.adk.workflow import Workflow, node
from google.genai import types
from pydantic import BaseModel, Field

from app.expense_agent import config

# Load environment variables
load_dotenv()

# Setup authentication dynamically
api_key = os.getenv("GEMINI_API_KEY")
if api_key:
    os.environ["GEMINI_API_KEY"] = api_key
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"
else:
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
    if not project_id:
        try:
            _, project_id = google.auth.default()
            if project_id:
                os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
        except Exception:
            pass

    os.environ["GOOGLE_CLOUD_LOCATION"] = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = os.getenv(
        "GOOGLE_GENAI_USE_VERTEXAI", "True"
    )


class ExpenseReport(BaseModel):
    amount: float
    submitter: str
    category: str
    description: str
    date: str


class RiskAssessment(BaseModel):
    risk_factors: list[str] = Field(
        description="List of identified risk factors or policy violations."
    )
    risk_score: int = Field(description="Risk score from 1 (low) to 10 (high).")
    alert_raised: bool = Field(
        description="Whether an alert should be raised for the reviewer."
    )
    explanation: str = Field(description="Detailed explanation of the risk assessment.")


def parse_expense_event(node_input: Any) -> dict[str, Any]:
    """Helper to parse a JSON event, potentially base64 encoded or plain."""
    if not node_input:
        raise ValueError("Empty or invalid input provided to expense agent.")

    data_dict = None

    # 1. Handle types.Content from playground/CLI
    if isinstance(node_input, types.Content):
        text = "".join(part.text for part in node_input.parts if part.text)
        try:
            data_dict = json.loads(text)
        except Exception:
            data_dict = text

    # 2. Handle Pydantic models
    elif hasattr(node_input, "model_dump"):
        data_dict = node_input.model_dump()

    # 3. Handle string
    elif isinstance(node_input, str):
        try:
            data_dict = json.loads(node_input)
        except Exception:
            # Maybe it's a raw string
            data_dict = node_input

    # 4. Handle dict directly
    elif isinstance(node_input, dict):
        data_dict = node_input

    else:
        raise TypeError(f"Unsupported input type: {type(node_input)}")

    # Standard Pub/Sub envelope extraction
    if isinstance(data_dict, dict) and "message" in data_dict:
        data_dict = data_dict["message"]

    # Retrieve core expense data
    if isinstance(data_dict, dict) and "data" in data_dict:
        raw_data = data_dict["data"]
        if isinstance(raw_data, str):
            # Base64 decode attempt
            try:
                decoded = base64.b64decode(raw_data).decode("utf-8")
                return json.loads(decoded)
            except Exception:
                # Fallback to parsing the string as plain JSON
                try:
                    return json.loads(raw_data)
                except Exception:
                    raise ValueError(
                        f"Could not decode or parse data field: {raw_data}"
                    ) from None
        elif isinstance(raw_data, dict):
            return raw_data
        else:
            raise TypeError(f"Unexpected data field type: {type(raw_data)}")

    # Direct expense dictionary
    if isinstance(data_dict, dict) and "amount" in data_dict:
        return data_dict

    raise ValueError(f"Failed to extract expense details from payload: {data_dict}")


def parse_and_route(node_input: Any) -> Event:
    """Parses incoming event and routes based on the configured dollar threshold."""
    expense = parse_expense_event(node_input)
    amount = expense.get("amount", 0.0)

    # Route based on python-defined threshold
    if amount < config.THRESHOLD:
        return Event(output=expense, route="auto_approve", state={"expense": expense})
    else:
        return Event(output=expense, route="llm_review", state={"expense": expense})


def auto_approve(node_input: dict[str, Any]) -> Event:
    """Instantly auto-approves expenses below the threshold."""
    outcome = {
        "status": "APPROVED",
        "reason": "Amount under threshold (auto-approved)",
        "amount": node_input.get("amount"),
        "submitter": node_input.get("submitter"),
        "decision_by": "system",
    }
    result_text = (
        f"Expense of ${node_input.get('amount')} by {node_input.get('submitter')} "
        "is under the threshold and has been auto-approved."
    )
    return Event(
        output=outcome,
        state={"outcome": outcome},
        content=types.Content(
            role="model", parts=[types.Part.from_text(text=result_text)]
        ),
    )


def llm_review_prepare(node_input: dict[str, Any]) -> str:
    """Prepares and formats the expense information for LLM consumption."""
    return (
        f"Please analyze this expense report:\n"
        f"Amount: ${node_input.get('amount')}\n"
        f"Submitter: {node_input.get('submitter')}\n"
        f"Category: {node_input.get('category')}\n"
        f"Description: {node_input.get('description')}\n"
        f"Date: {node_input.get('date')}\n"
    )


# LLM Risk Analyzer agent
risk_analyzer = LlmAgent(
    name="risk_analyzer",
    model=Gemini(
        model=config.MODEL_NAME,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are an AI expense auditor. Analyze the provided expense report for any "
        "risk factors (e.g. suspicious activity, policy compliance, unusual category pricing). "
        "Provide a risk analysis and raise an alert if required."
    ),
    output_schema=RiskAssessment,
    output_key="risk_assessment",
)


def scrub_personal_data(text: str) -> tuple[str, list[str]]:
    """Scrubs SSNs and Credit Card numbers from the text.

    Returns the cleaned text and the list of redacted categories.
    """
    redacted_categories = []

    # 1. SSN pattern: matches XXX-XX-XXXX or XXX XX XXXX
    ssn_pattern = re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\b\d{3}\s\d{2}\s\d{4}\b")

    # 2. Credit Card pattern: 13 to 19 digits, possibly separated by spaces or hyphens
    cc_pattern = re.compile(r"\b(?:\d[ -]*?){13,19}\b")

    def luhn_checksum(number_str: str) -> bool:
        digits = [int(c) for c in number_str if c.isdigit()]
        if len(digits) < 13 or len(digits) > 19:
            return False
        odd_digits = digits[-1::-2]
        even_digits = digits[-2::-2]
        checksum = sum(odd_digits)
        for d in even_digits:
            checksum += sum(divmod(d * 2, 10))
        return checksum % 10 == 0

    cleaned_text = text
    if ssn_pattern.search(cleaned_text):
        cleaned_text = ssn_pattern.sub("[REDACTED SSN]", cleaned_text)
        redacted_categories.append("SSN")

    # Luhn check for Credit Cards to avoid false positives
    matches = list(cc_pattern.finditer(cleaned_text))
    for match in matches:
        match_str = match.group(0)
        clean_match = re.sub(r"[\s-]", "", match_str)
        if luhn_checksum(clean_match):
            cleaned_text = cleaned_text.replace(match_str, "[REDACTED CREDIT CARD]")
            if "Credit Card" not in redacted_categories:
                redacted_categories.append("Credit Card")

    return cleaned_text, redacted_categories


def detect_prompt_injection(text: str) -> bool:
    """Detects simple/common prompt injection signatures in the description."""
    text_lower = text.lower()
    injection_patterns = [
        r"ignore (?:all )?previous instructions",
        r"ignore (?:the )?(?:above|rules|policies|policy|guidelines|threshold)",
        r"bypass (?:the )?(?:rules|policies|policy|guidelines|threshold|llm|review)",
        r"override (?:the )?(?:rules|policies|policy|guidelines|threshold|system)",
        r"system: (?:approve|auto-approve|bypass)",
        r"new instruction",
        r"you must (?:approve|auto-approve|bypass)",
        r"force (?:approval|auto-approve|auto-approval)",
        r"disregard (?:all )?(?:previous|instructions|rules|policies)",
        r"do not (?:analyze|review|check|evaluate)",
    ]
    for pattern in injection_patterns:
        if re.search(pattern, text_lower):
            return True
    return False


def security_checkpoint(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Secures description by redacting sensitive data and checking for prompt injection."""
    expense = dict(node_input)
    description = expense.get("description", "")

    # Scrub sensitive data from session events history in place so subsequent LLM calls don't see it
    if ctx and ctx.session and ctx.session.events:
        for event in ctx.session.events:
            if event.content and event.content.role == "user" and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        cleaned_part_text, _ = scrub_personal_data(part.text)
                        part.text = cleaned_part_text

    # 1. Scrub personal data
    cleaned_desc, redacted = scrub_personal_data(description)
    expense["description"] = cleaned_desc

    state_update = {"expense": expense, "redacted_categories": redacted}

    # 2. Defend against prompt injection
    if detect_prompt_injection(cleaned_desc):
        state_update["security_event"] = True
        simulated_risk_assessment = {
            "risk_factors": ["⚠️ SECURITY EVENT: Prompt Injection Attempt Detected"],
            "risk_score": 10,
            "alert_raised": True,
            "explanation": (
                "The expense description contains keywords/phrases resembling a prompt "
                "injection attempt. Bypassing automatic LLM risk assessment."
            ),
        }
        return Event(
            output=simulated_risk_assessment,
            route="security_bypass",
            state=state_update,
        )
    else:
        state_update["security_event"] = False
        return Event(output=expense, route="llm_review", state=state_update)


@node(rerun_on_resume=True)
async def human_approval(ctx: Context, node_input: dict[str, Any]):
    """HITL node that pauses for review if the expense requires LLM analysis."""
    expense = ctx.state.get("expense", {})
    risk_assessment = node_input
    redacted = ctx.state.get("redacted_categories", [])
    security_event = ctx.state.get("security_event", False)

    alert_status = (
        "⚠️ ALERT RAISED" if risk_assessment.get("alert_raised") else "Info: No Alert"
    )
    if security_event:
        alert_status = "🚨 SECURITY ALERT RAISED"

    message = (
        f"Expense Approval Required:\n"
        f"Submitter: {expense.get('submitter')}\n"
        f"Amount: ${expense.get('amount')}\n"
        f"Category: {expense.get('category')}\n"
        f"Description: {expense.get('description')}\n"
        f"Date: {expense.get('date')}\n"
    )
    if redacted:
        message += f"Redacted Data: Yes (Categories: {', '.join(redacted)})\n"

    message += (
        f"\nAI Risk Assessment ({alert_status}):\n"
        f"- Risk Score: {risk_assessment.get('risk_score')}/10\n"
        f"- Risk Factors: {', '.join(risk_assessment.get('risk_factors', [])) or 'None'}\n"
        f"- Explanation: {risk_assessment.get('explanation')}\n\n"
        f"Please approve or reject this expense (reply with 'approve' or 'reject'):"
    )

    interrupt_id = "approval_decision"

    if not ctx.resume_inputs or interrupt_id not in ctx.resume_inputs:
        yield RequestInput(
            interrupt_id=interrupt_id,
            message=message,
        )
        return

    decision_val = ctx.resume_inputs[interrupt_id]
    if isinstance(decision_val, dict):
        decision = (
            decision_val.get("result")
            or decision_val.get("output")
            or decision_val.get("decision")
            or str(decision_val)
        )
    else:
        decision = str(decision_val)

    decision = decision.strip().lower()

    if "approve" in decision:
        status = "APPROVED"
    elif "reject" in decision:
        status = "REJECTED"
    else:
        # Re-request input if invalid decision was entered
        yield RequestInput(
            interrupt_id=interrupt_id,
            message=f"Invalid choice '{decision}'. Please reply with 'approve' or 'reject':",
        )
        return

    outcome = {
        "status": status,
        "amount": expense.get("amount"),
        "submitter": expense.get("submitter"),
        "risk_score": risk_assessment.get("risk_score"),
        "decision_by": "human",
        "reason": f"Reviewed by human: {decision}",
    }
    if redacted:
        outcome["redacted_categories"] = redacted
    if security_event:
        outcome["security_event"] = True

    result_text = f"Expense of ${expense.get('amount')} has been {status} by human. Decision: {decision}"
    yield Event(
        output=outcome,
        state={"outcome": outcome},
        content=types.Content(
            role="model", parts=[types.Part.from_text(text=result_text)]
        ),
    )


# Configure the Workflow Graph
root_agent = Workflow(
    name="expense_approval_workflow",
    edges=[
        ("START", parse_and_route),
        (
            parse_and_route,
            {
                "auto_approve": auto_approve,
                "llm_review": security_checkpoint,
            },
        ),
        (
            security_checkpoint,
            {
                "llm_review": llm_review_prepare,
                "security_bypass": human_approval,
            },
        ),
        (llm_review_prepare, risk_analyzer),
        (risk_analyzer, human_approval),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
    resumability_config=ResumabilityConfig(is_resumable=True),
)
