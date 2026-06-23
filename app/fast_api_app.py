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

import google.auth
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from google.adk.cli.fast_api import (
    create_session_service_from_options,
    get_fast_api_app,
)

from app.app_utils.telemetry import setup_telemetry
from app.app_utils.typing import Feedback

setup_telemetry()
_, project_id = google.auth.default()

# Configure standard Python logging for console logs
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)

# Artifact bucket for ADK (created by Terraform, passed via env var)
logs_bucket_name = os.environ.get("LOGS_BUCKET_NAME")

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# In-memory session configuration - no persistent storage
session_service_uri = None

artifact_service_uri = f"gs://{logs_bucket_name}" if logs_bucket_name else None

app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=False,
    artifact_service_uri=artifact_service_uri,
    allow_origins=allow_origins,
    session_service_uri=session_service_uri,
    otel_to_cloud=False,
    trigger_sources=["pubsub"],
)
app.title = "ambient-expense-agent"
app.description = "API for interacting with the Agent ambient-expense-agent"


@app.middleware("http")
async def normalize_pubsub_subscription(request: Request, call_next):
    """Normalize fully-qualified subscription paths down to short names."""
    if request.method == "POST" and "trigger/pubsub" in request.url.path:
        body = await request.body()
        try:
            data = json.loads(body)
            if "subscription" in data and isinstance(data["subscription"], str):
                full_sub = data["subscription"]
                short_sub = full_sub.split("/")[-1] if "/" in full_sub else full_sub
                data["subscription"] = short_sub
                new_body = json.dumps(data).encode("utf-8")

                # Override both the receive channel and the cached body attribute
                # because Starlette caches the body on the first read.
                request._body = new_body

                async def receive():
                    return {
                        "type": "http.request",
                        "body": new_body,
                        "more_body": False,
                    }

                request._receive = receive
        except Exception as e:
            logger.error("Failed to normalize subscription: %s", e)
    response = await call_next(request)
    return response


@app.post("/feedback")
def collect_feedback(feedback: Feedback) -> dict[str, str]:
    """Collect and log feedback.

    Args:
        feedback: The feedback data to log

    Returns:
        Success message
    """
    logger.info("Feedback received: %s", feedback.model_dump())
    return {"status": "success"}


# Create a local session service reference for custom query endpoints
session_service = create_session_service_from_options(
    base_dir=AGENT_DIR,
    session_service_uri=session_service_uri,
)


@app.get("/api/pending")
async def get_pending_approvals_api() -> list[dict]:
    """List all sessions that are currently pending human approval."""
    try:
        list_resp = await session_service.list_sessions(app_name="app")
        sessions = list_resp.sessions
    except Exception as e:
        logger.error("Failed to list sessions: %s", e)
        return []

    pending = []
    for s in sessions:
        try:
            full_session = await session_service.get_session(
                app_name="app", user_id=s.user_id, session_id=s.id
            )
            if not full_session:
                continue

            pending_interrupts = {}
            events = list(full_session.events)
            events.sort(key=lambda e: e.timestamp)

            for event in events:
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        fc = part.function_call
                        if fc and fc.name == "adk_request_input":
                            pending_interrupts[fc.id] = (fc, event)

                if event.content and event.content.parts:
                    for part in event.content.parts:
                        fr = part.function_response
                        if fr and fr.name == "adk_request_input":
                            if fr.id in pending_interrupts:
                                del pending_interrupts[fr.id]

            if pending_interrupts:
                for int_id, (fc, _) in pending_interrupts.items():
                    state = full_session.state
                    pending.append(
                        {
                            "session_id": full_session.id,
                            "user_id": full_session.user_id,
                            "interrupt_id": int_id,
                            "message": fc.args.get("message", "") if fc.args else "",
                            "expense": state.get("expense", {}),
                            "risk_assessment": state.get("risk_assessment", {}),
                            "redacted_categories": state.get("redacted_categories", []),
                            "security_event": state.get("security_event", False),
                        }
                    )
        except Exception as e:
            logger.error("Failed to process session %s: %s", s.id, e)
            continue
    return pending


@app.get("/dashboard", response_class=HTMLResponse)
def get_dashboard_html():
    """Serves a beautiful Zinc-themed HTML dashboard for expense approvals."""
    html_content = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Ambient Expense Agent - Approval Dashboard</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg-color: #09090b;
      --card-bg: #18181b;
      --card-border: #27272a;
      --card-border-hover: #3f3f46;
      --text-primary: #f4f4f5;
      --text-secondary: #a1a1aa;
      --accent-green: #10b981;
      --accent-green-bg: rgba(16, 185, 129, 0.1);
      --accent-red: #f43f5e;
      --accent-red-bg: rgba(244, 63, 94, 0.1);
      --accent-amber: #f59e0b;
      --accent-amber-bg: rgba(245, 158, 11, 0.1);
      --font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      background-color: var(--bg-color);
      color: var(--text-primary);
      font-family: var(--font-family);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      line-height: 1.5;
    }

    header {
      position: sticky;
      top: 0;
      z-index: 100;
      background-color: rgba(9, 9, 11, 0.8);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--card-border);
      padding: 1.25rem 2rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 0.75rem;
    }

    .logo-glow {
      width: 1.5rem;
      height: 1.5rem;
      background: linear-gradient(135deg, #a855f7 0%, #3b82f6 100%);
      border-radius: 50%;
      box-shadow: 0 0 12px rgba(59, 130, 246, 0.6);
    }

    h1 {
      font-size: 1.25rem;
      font-weight: 600;
      letter-spacing: -0.025em;
    }

    .actions-bar {
      display: flex;
      align-items: center;
      gap: 1rem;
    }

    .btn-refresh {
      background: transparent;
      border: 1px solid var(--card-border);
      color: var(--text-primary);
      padding: 0.5rem 1rem;
      border-radius: 6px;
      font-size: 0.875rem;
      font-weight: 500;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 0.5rem;
      transition: all 0.2s ease;
    }

    .btn-refresh:hover {
      border-color: var(--card-border-hover);
      background-color: rgba(255, 255, 255, 0.03);
    }

    .btn-refresh svg {
      width: 1rem;
      height: 1rem;
      transition: transform 0.3s ease;
    }

    .btn-refresh.spinning svg {
      transform: rotate(360deg);
    }

    main {
      flex: 1;
      padding: 2.5rem 2rem;
      max-width: 1200px;
      width: 100%;
      margin: 0 auto;
    }

    .dashboard-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
      gap: 1.5rem;
      margin-top: 1.5rem;
    }

    .card {
      background-color: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 1.5rem;
      display: flex;
      flex-direction: column;
      gap: 1.25rem;
      transition: transform 0.3s cubic-bezier(0.4, 0, 0.2, 1), border-color 0.3s ease, box-shadow 0.3s ease;
    }

    .card:hover {
      border-color: var(--card-border-hover);
      transform: translateY(-2px);
      box-shadow: 0 8px 30px rgba(0, 0, 0, 0.4);
    }

    .card-dismiss {
      transform: scale(0.9) translateY(20px);
      opacity: 0;
      transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
    }

    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      border-bottom: 1px solid rgba(255, 255, 255, 0.05);
      padding-bottom: 0.75rem;
    }

    .submitter-info {
      display: flex;
      flex-direction: column;
      gap: 0.25rem;
    }

    .submitter-name {
      font-weight: 600;
      font-size: 1rem;
    }

    .date-label {
      font-size: 0.75rem;
      color: var(--text-secondary);
    }

    .amount-badge {
      font-size: 1.25rem;
      font-weight: 700;
      color: var(--text-primary);
    }

    .expense-details {
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
    }

    .detail-row {
      display: flex;
      justify-content: space-between;
      font-size: 0.875rem;
    }

    .detail-label {
      color: var(--text-secondary);
    }

    .detail-val {
      font-weight: 500;
    }

    .expense-desc {
      font-size: 0.875rem;
      color: var(--text-secondary);
      background-color: rgba(255, 255, 255, 0.02);
      padding: 0.75rem;
      border-radius: 6px;
      border: 1px solid rgba(255, 255, 255, 0.03);
      margin-top: 0.25rem;
    }

    .badge-container {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
    }

    .badge {
      font-size: 0.75rem;
      font-weight: 500;
      padding: 0.25rem 0.6rem;
      border-radius: 4px;
      display: inline-flex;
      align-items: center;
      gap: 0.25rem;
    }

    .badge-redacted {
      background-color: var(--accent-amber-bg);
      color: var(--accent-amber);
      border: 1px solid rgba(245, 158, 11, 0.2);
    }

    .badge-security {
      background-color: var(--accent-red-bg);
      color: var(--accent-red);
      border: 1px solid rgba(244, 63, 94, 0.2);
      font-weight: 600;
    }

    /* Risk analysis styling */
    .risk-section {
      background-color: rgba(255, 255, 255, 0.02);
      border: 1px solid rgba(255, 255, 255, 0.05);
      border-radius: 8px;
      padding: 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
    }

    .risk-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.875rem;
      font-weight: 600;
    }

    .risk-score-pill {
      padding: 0.15rem 0.5rem;
      border-radius: 20px;
      font-size: 0.75rem;
      font-weight: 700;
    }

    .risk-low { background-color: rgba(16, 185, 129, 0.15); color: #34d399; }
    .risk-med { background-color: rgba(245, 158, 11, 0.15); color: #fbbf24; }
    .risk-high { background-color: rgba(244, 63, 94, 0.15); color: #f87171; }

    .risk-bar-container {
      height: 6px;
      background-color: rgba(255, 255, 255, 0.05);
      border-radius: 3px;
      overflow: hidden;
    }

    .risk-bar {
      height: 100%;
      border-radius: 3px;
      transition: width 0.5s ease;
    }

    .risk-bar-low { background-color: var(--accent-green); }
    .risk-bar-med { background-color: var(--accent-amber); }
    .risk-bar-high { background-color: var(--accent-red); }

    .risk-explanation {
      font-size: 0.8rem;
      color: var(--text-secondary);
      line-height: 1.4;
    }

    .risk-factors-list {
      display: flex;
      flex-direction: column;
      gap: 0.25rem;
      font-size: 0.8rem;
      color: var(--text-secondary);
      list-style-type: none;
    }

    .risk-factor-item {
      display: flex;
      align-items: flex-start;
      gap: 0.35rem;
    }

    .risk-factor-item::before {
      content: "•";
      color: var(--accent-red);
      font-weight: bold;
    }

    .card-actions {
      display: flex;
      gap: 0.75rem;
      margin-top: auto;
    }

    .btn {
      flex: 1;
      padding: 0.75rem;
      border-radius: 6px;
      font-size: 0.875rem;
      font-weight: 600;
      cursor: pointer;
      display: flex;
      justify-content: center;
      align-items: center;
      gap: 0.5rem;
      transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    }

    .btn:disabled {
      opacity: 0.5;
      cursor: not-allowed;
    }

    .btn-approve {
      background-color: var(--accent-green);
      color: #052e16;
      border: none;
    }

    .btn-approve:hover:not(:disabled) {
      background-color: #34d399;
      transform: scale(1.02);
    }

    .btn-reject {
      background-color: transparent;
      border: 1px solid var(--accent-red);
      color: var(--accent-red);
    }

    .btn-reject:hover:not(:disabled) {
      background-color: var(--accent-red-bg);
      transform: scale(1.02);
    }

    .security-glow-card {
      animation: hazard-border-pulse 2s infinite ease-in-out;
      background: linear-gradient(135deg, #1f1214 0%, #18181b 100%);
    }

    @keyframes hazard-border-pulse {
      0% { box-shadow: 0 0 8px rgba(244, 63, 94, 0.15); border-color: rgba(244, 63, 94, 0.3); }
      50% { box-shadow: 0 0 20px rgba(244, 63, 94, 0.35); border-color: rgba(244, 63, 94, 0.7); }
      100% { box-shadow: 0 0 8px rgba(244, 63, 94, 0.15); border-color: rgba(244, 63, 94, 0.3); }
    }

    /* Toast system */
    .toast-container {
      position: fixed;
      top: 1.5rem;
      right: 1.5rem;
      z-index: 1000;
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
    }

    .toast {
      background-color: #18181b;
      border: 1px solid var(--card-border);
      border-left: 4px solid var(--text-secondary);
      border-radius: 6px;
      padding: 1rem;
      min-width: 300px;
      box-shadow: 0 10px 25px rgba(0,0,0,0.5);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
      animation: toast-slide-in 0.3s cubic-bezier(0.16, 1, 0.3, 1);
      transition: all 0.3s ease;
    }

    .toast-success { border-left-color: var(--accent-green); }
    .toast-error { border-left-color: var(--accent-red); }

    .toast-message {
      font-size: 0.875rem;
      font-weight: 500;
    }

    .toast-close {
      cursor: pointer;
      color: var(--text-secondary);
      background: none;
      border: none;
      font-size: 1.1rem;
    }

    @keyframes toast-slide-in {
      from { transform: translateX(100%); opacity: 0; }
      to { transform: translateX(0); opacity: 1; }
    }

    .toast-fade-out {
      transform: translateX(100%);
      opacity: 0;
    }

    /* Empty state */
    .empty-state {
      text-align: center;
      padding: 5rem 2rem;
      background-color: var(--card-bg);
      border: 1px dashed var(--card-border);
      border-radius: 12px;
      max-width: 500px;
      margin: 4rem auto;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 1.5rem;
    }

    .empty-icon {
      width: 4rem;
      height: 4rem;
      border-radius: 50%;
      background-color: rgba(16, 185, 129, 0.1);
      color: var(--accent-green);
      display: flex;
      justify-content: center;
      align-items: center;
    }

    .empty-icon svg {
      width: 2rem;
      height: 2rem;
    }

    .empty-title {
      font-size: 1.25rem;
      font-weight: 600;
    }

    .empty-desc {
      color: var(--text-secondary);
      font-size: 0.875rem;
    }

    /* Spinner */
    .spinner {
      width: 1.2rem;
      height: 1.2rem;
      border: 2px solid rgba(255, 255, 255, 0.3);
      border-radius: 50%;
      border-top-color: currentColor;
      animation: spin 0.8s linear infinite;
      display: inline-block;
    }

    @keyframes spin {
      to { transform: rotate(360deg); }
    }
  </style>
</head>
<body>

  <header>
    <div class="brand">
      <div class="logo-glow"></div>
      <h1>Expense Approvals Dashboard</h1>
    </div>
    <div class="actions-bar">
      <button class="btn-refresh" id="btn-refresh" onclick="refreshList()">
        <svg fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2.5" d="M4 4v5h.582m15.356 2A8.001 8.001 0 1121.21 8H18.5"></path>
        </svg>
        <span>Refresh</span>
      </button>
    </div>
  </header>

  <main>
    <div id="content-container">
      <!-- Loading state -->
      <div style="display: flex; justify-content: center; padding: 5rem 0;">
        <div class="spinner" style="width: 2.5rem; height: 2.5rem;"></div>
      </div>
    </div>
  </main>

  <div class="toast-container" id="toast-container"></div>

  <script>
    const container = document.getElementById('content-container');
    const refreshBtn = document.getElementById('btn-refresh');

    function showToast(message, type = 'success') {
      const toastContainer = document.getElementById('toast-container');
      const toast = document.createElement('div');
      toast.className = `toast toast-\${type}`;

      toast.innerHTML = `
        <span class="toast-message">\${message}</span>
        <button class="toast-close" onclick="this.parentElement.remove()">&times;</button>
      `;

      toastContainer.appendChild(toast);

      setTimeout(() => {
        toast.classList.add('toast-fade-out');
        setTimeout(() => toast.remove(), 300);
      }, 4000);
    }

    async function refreshList() {
      refreshBtn.classList.add('spinning');
      await loadPendingApprovals();
      setTimeout(() => refreshBtn.classList.remove('spinning'), 300);
    }

    async function loadPendingApprovals() {
      try {
        const response = await fetch('/api/pending');
        if (!response.ok) throw new Error('Failed to fetch approvals');
        const items = await response.json();
        renderApprovals(items);
      } catch (err) {
        console.error(err);
        showToast('Error loading approvals list', 'error');
        renderErrorState();
      }
    }

    function renderErrorState() {
      container.innerHTML = `
        <div class="empty-state" style="border-color: var(--accent-red);">
          <div class="empty-icon" style="background-color: var(--accent-red-bg); color: var(--accent-red);">
            <svg fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"></path>
            </svg>
          </div>
          <div class="empty-title">Failed to load approvals</div>
          <div class="empty-desc">Check that the local FastAPI server is running.</div>
          <button class="btn btn-approve" style="background-color: var(--card-border-hover); color: var(--text-primary);" onclick="refreshList()">Try Again</button>
        </div>
      `;
    }

    function renderApprovals(items) {
      if (!items || items.length === 0) {
        container.innerHTML = `
          <div class="empty-state">
            <div class="empty-icon">
              <svg fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2.5" d="M5 13l4 4L19 7"></path>
              </svg>
            </div>
            <div class="empty-title">All Clear</div>
            <div class="empty-desc">There are no expense approvals pending your review.</div>
          </div>
        `;
        return;
      }

      let html = '<div class="dashboard-grid">';

      items.forEach(item => {
        const expense = item.expense || {};
        const amount = typeof expense.amount === 'number' ? \`$\${expense.amount.toFixed(2)}\` : 'N/A';
        const dateStr = expense.date || 'Unknown Date';
        const risk = item.risk_assessment || {};
        const riskScore = risk.risk_score || 0;

        let riskClass = 'risk-low';
        let barClass = 'risk-bar-low';
        if (riskScore >= 8) {
          riskClass = 'risk-high';
          barClass = 'risk-bar-high';
        } else if (riskScore >= 4) {
          riskClass = 'risk-med';
          barClass = 'risk-bar-med';
        }

        const redactedBadges = (item.redacted_categories || []).map(cat =>
          \`<span class="badge badge-redacted">
             <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="display:inline-block; vertical-align:middle; margin-right:2px;"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
             Redacted: \${cat}
           </span>\`
        ).join(' ');

        const cardClass = item.security_event ? 'card security-glow-card' : 'card';
        const securityBadge = item.security_event ?
          \`<span class="badge badge-security">
             <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" style="display:inline-block; vertical-align:middle; margin-right:2px;"><path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0zM12 9v4M12 17h.01"/></svg>
             PII / Injection Warning
           </span>\` : '';

        const riskFactorsHtml = (risk.risk_factors || []).map(fact =>
          \`<li class="risk-factor-item">\${fact}</li>\`
        ).join('');

        html += \`
          <div class="\${cardClass}" id="card-\${item.session_id}">
            <div class="card-header">
              <div class="submitter-info">
                <span class="submitter-name">\${expense.submitter || 'Unknown Submitter'}</span>
                <span class="date-label">\${dateStr}</span>
              </div>
              <span class="amount-badge">\${amount}</span>
            </div>

            <div class="badge-container">
              \${securityBadge}
              \${redactedBadges}
            </div>

            <div class="expense-details">
              <div class="detail-row">
                <span class="detail-label">Category</span>
                <span class="detail-val">\${expense.category || 'N/A'}</span>
              </div>
              <div class="expense-desc">\${expense.description || 'No description provided.'}</div>
            </div>

            <div class="risk-section">
              <div class="risk-header">
                <span>AI Audit Risk</span>
                <span class="risk-score-pill \${riskClass}">Score: \${riskScore}/10</span>
              </div>
              <div class="risk-bar-container">
                <div class="risk-bar \${barClass}" style="width: \${riskScore * 10}%"></div>
              </div>
              \${riskFactorsHtml ? \`<ul class="risk-factors-list">\${riskFactorsHtml}</ul>\` : ''}
              <div class="risk-explanation">\${risk.explanation || 'No details provided by auditor.'}</div>
            </div>

            <div class="card-actions">
              <button class="btn btn-reject" id="btn-reject-\${item.session_id}" onclick="handleDecision('\${item.session_id}', '\${item.user_id}', '\${item.interrupt_id}', 'reject')">
                <span>Reject</span>
              </button>
              <button class="btn btn-approve" id="btn-approve-\${item.session_id}" onclick="handleDecision('\${item.session_id}', '\${item.user_id}', '\${item.interrupt_id}', 'approve')">
                <span>Approve</span>
              </button>
            </div>
          </div>
        \`;
      });

      html += '</div>';
      container.innerHTML = html;
    }

    async function handleDecision(sessionId, userId, interruptId, decision) {
      const approveBtn = document.getElementById(\`btn-approve-\${sessionId}\`);
      const rejectBtn = document.getElementById(\`btn-reject-\${sessionId}\`);
      const card = document.getElementById(\`card-\${sessionId}\`);

      // Set loading state
      approveBtn.disabled = true;
      rejectBtn.disabled = true;

      const targetBtn = decision === 'approve' ? approveBtn : rejectBtn;
      const originalHtml = targetBtn.innerHTML;
      targetBtn.innerHTML = '<span class="spinner"></span>';

      try {
        const payload = {
          app_name: 'app',
          user_id: userId,
          session_id: sessionId,
          new_message: {
            role: 'user',
            parts: [
              {
                function_response: {
                  id: interruptId,
                  name: 'adk_request_input',
                  response: {
                    result: decision
                  }
                }
              }
            ]
          }
        };

        const response = await fetch('/run', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json'
          },
          body: JSON.stringify(payload)
        });

        if (!response.ok) throw new Error('Decision submission failed');

        showToast(\`Expense successfully \${decision}d!\`, 'success');

        // Animated removal
        card.classList.add('card-dismiss');
        setTimeout(() => {
          card.remove();
          // Check if grid has items left, if not refresh list to show empty state
          const grid = document.querySelector('.dashboard-grid');
          if (grid && grid.children.length === 0) {
            refreshList();
          }
        }, 400);

      } catch (err) {
        console.error(err);
        showToast(\`Failed to submit decision: \${err.message}\`, 'error');
        approveBtn.disabled = false;
        rejectBtn.disabled = false;
        targetBtn.innerHTML = originalHtml;
      }
    }

    // Initial load
    loadPendingApprovals();
  </script>
</body>
</html>
"""
    return HTMLResponse(content=html_content)


# Main execution
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
