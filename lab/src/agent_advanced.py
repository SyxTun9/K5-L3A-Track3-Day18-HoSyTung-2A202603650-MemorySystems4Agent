from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session memory + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        self.compact_memory.append(thread_id, "user", message)

        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens

        reply_text = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", reply_text)

        turn_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens

        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        total = estimate_tokens(profile_text) + estimate_tokens(str(ctx["summary"]))
        for msg in ctx["messages"]:  # type: ignore[union-attr]
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        del thread_id
        low = normalize_text(message).casefold()
        is_query = "?" in low or any(
            kw in low
            for kw in (
                "nhắc lại",
                "tóm tắt",
                "tên gì",
                "ở đâu",
                "nơi ở",
                "nghề gì",
                "nghề nghiệp",
                "style",
                "kiểu trả lời",
                "mối quan tâm",
                "đồ uống",
                "món ăn",
                "nuôi con gì",
                "là ai",
            )
        )
        if not is_query:
            return "Mình đã ghi nhận thông tin vào hồ sơ của bạn."

        facts = self.profile_store.facts(user_id)
        if not facts:
            return "Mình chưa có thông tin đó trong hồ sơ."

        parts: list[str] = []
        if any(k in low for k in ("tên", "là ai", "tóm tắt")) and "name" in facts:
            parts.append(f"Tên của bạn là {facts['name']}")
        if any(k in low for k in ("ở đâu", "nơi ở", "còn ở", "sống ở", "đang sống", "nơi mình")) and "location" in facts:
            parts.append(f"Nơi ở hiện tại là {facts['location']}")
        if any(k in low for k in ("nghề", "tóm tắt")) and "profession" in facts:
            parts.append(f"Nghề nghiệp hiện tại là {facts['profession']}")
        if any(k in low for k in ("style", "kiểu trả lời")) and "response_style" in facts:
            parts.append(f"Style trả lời mong muốn là {facts['response_style']}")
        if any(k in low for k in ("mối quan tâm", "tóm tắt", "là ai")) and "interests" in facts:
            parts.append(f"Mối quan tâm kỹ thuật chính là {facts['interests']}")
        if "đồ uống" in low and "favorite_drink" in facts:
            parts.append(f"Đồ uống yêu thích là {facts['favorite_drink']}")
        if "món ăn" in low and "favorite_food" in facts:
            parts.append(f"Món ăn yêu thích là {facts['favorite_food']}")
        if any(k in low for k in ("nuôi", "thú cưng", "con gì")) and "pet" in facts:
            parts.append(f"Thú cưng của bạn là {facts['pet']}")

        if parts:
            return ". ".join(parts) + "."
        return "Mình chưa có thông tin phù hợp với câu hỏi này trong hồ sơ."

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
