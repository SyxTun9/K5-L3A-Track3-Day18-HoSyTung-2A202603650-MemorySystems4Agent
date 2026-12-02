from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`, no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        del user_id  # Baseline intentionally does not share memory across threads by user_id.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        del thread_id
        return 0

    def memory_file_size(self, user_id: str) -> int:
        del user_id
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += turn_prompt_tokens

        reply_text = self._generate_within_thread_reply(session, message)
        session.messages.append({"role": "assistant", "content": reply_text})

        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)
        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _generate_within_thread_reply(self, session: SessionState, message: str) -> str:
        low = normalize_text(message).casefold()
        is_query = "?" in low or any(
            kw in low
            for kw in (
                "tên gì",
                "tên mình",
                "ở đâu",
                "nghề gì",
                "đồ uống",
                "món ăn",
                "nuôi con gì",
                "style",
                "nhắc lại",
                "tóm tắt",
            )
        )
        if not is_query:
            return "Mình đã ghi nhận trong phiên hiện tại."

        # Gather facts only from earlier user messages in this same thread.
        thread_facts: dict[str, str] = {}
        for msg in session.messages[:-1]:
            if msg["role"] == "user":
                thread_facts.update(extract_profile_updates(msg["content"]))

        if not thread_facts:
            return "Mình chưa có thông tin đó trong cuộc hội thoại hiện tại."

        parts: list[str] = []
        if ("tên" in low or "là ai" in low or "tóm tắt" in low) and "name" in thread_facts:
            parts.append(f"Tên của bạn là {thread_facts['name']}")
        if ("ở đâu" in low or "nơi ở" in low) and "location" in thread_facts:
            parts.append(f"Nơi ở hiện tại là {thread_facts['location']}")
        if ("nghề" in low or "tóm tắt" in low) and "profession" in thread_facts:
            parts.append(f"Nghề nghiệp hiện tại là {thread_facts['profession']}")
        if ("style" in low or "kiểu trả lời" in low) and "response_style" in thread_facts:
            parts.append(f"Style trả lời mong muốn là {thread_facts['response_style']}")
        if ("mối quan tâm" in low or "tóm tắt" in low) and "interests" in thread_facts:
            parts.append(f"Mối quan tâm kỹ thuật là {thread_facts['interests']}")
        if "đồ uống" in low and "favorite_drink" in thread_facts:
            parts.append(f"Đồ uống yêu thích là {thread_facts['favorite_drink']}")
        if "món ăn" in low and "favorite_food" in thread_facts:
            parts.append(f"Món ăn yêu thích là {thread_facts['favorite_food']}")
        if ("nuôi" in low or "thú cưng" in low) and "pet" in thread_facts:
            parts.append(f"Thú cưng của bạn là {thread_facts['pet']}")

        if parts:
            return ". ".join(parts) + "."
        return "Mình chưa có thông tin đó trong cuộc hội thoại hiện tại."

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
