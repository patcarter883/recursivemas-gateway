from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# ── Request (OpenAI-compatible) ────────────────────────────────────────

class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: Optional[str] = None
    tool_calls: Optional[List[Any]] = None
    tool_call_id: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = "recursivemas"
    messages: List[ChatMessage]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    n: Optional[int] = 1  # accepted for compat; only n=1 supported
    stream: Optional[bool] = False  # accepted for compat, not yet implemented


# ── Response (OpenAI-compatible) ────────────────────────────────────────

class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: Optional[str] = None


class Choice(BaseModel):
    index: int = 0
    message: ChoiceMessage
    finish_reason: Literal["stop", "length"] = "stop"


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = "recursivemas"
    choices: List[Choice]
    usage: UsageInfo = Field(default_factory=UsageInfo)


class ModelObject(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "recursivemas"


class ModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: List[ModelObject]


# ── Utility ────────────────────────────────────────────────────────────

def extract_prompt(messages: List[ChatMessage]) -> str:
    """Extract the question string for RecursiveMAS from OpenAI-style messages.

    RecursiveMAS expects a single `question: str` -- the problem to solve.
    It builds its own agent-role prompts internally (planner, critic, solver).

    Strategy:
      - Use the LAST user message as the question (what RecursiveMAS expects).
      - Prepend any system message as context only if present, since some
        clients put task instructions in the system role.
      - Ignore prior assistant/tool messages: RecursiveMAS is single-turn
        and cannot use multi-turn history in its latent chain.
    """
    system_content: Optional[str] = None
    last_user_content: Optional[str] = None

    for msg in messages:
        if msg.role == "system" and msg.content:
            system_content = msg.content
        elif msg.role == "user" and msg.content:
            last_user_content = msg.content

    if last_user_content is None:
        # Fallback: concatenate all non-empty content
        return "\n\n".join(m.content for m in messages if m.content)

    if system_content:
        return f"{system_content}\n\n{last_user_content}"

    return last_user_content
