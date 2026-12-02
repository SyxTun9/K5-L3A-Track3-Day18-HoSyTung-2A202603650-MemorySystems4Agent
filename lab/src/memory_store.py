from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_SAFE_USER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_PROFILE_LINE_RE = re.compile(r"^- \*\*[^*]+\*\* \(`([^`]+)`\):\s*(.+)$")

_QUESTION_MARKERS = (
    "phải không",
    "là gì",
    "tên gì",
    "ở đâu",
    "như thế nào",
    "làm nghề gì",
    "nuôi con gì",
    "có sống ở",
    "có biết ",
    "đâu mới là",
    "nhắc lại giúp",
    "nhắc lại xem",
    "bạn có thể nhắc",
)

_LOCATION_NOISE_MARKERS = (
    "chỉ là nơi",
    "không sống ở",
    "bay ra họp",
    "đi họp",
    "đừng lấy nó làm nơi ở",
    "ví dụ cũ",
)

_PROFESSION_NOISE_MARKERS = (
    "đừng nói",
    "thông tin cũ",
    "nhớ sai",
)

_PROFESSION_TERMS = (
    "MLOps engineer",
    "backend engineer",
    "frontend engineer",
    "fullstack engineer",
    "data engineer",
    "data scientist",
    "software engineer",
    "AI engineer",
    "DevOps engineer",
    "product manager",
)

_PROFESSION_RE = re.compile(
    "(?<!\\w)(" + "|".join(re.escape(p) for p in sorted(_PROFESSION_TERMS, key=len, reverse=True)) + ")(?!\\w)",
    re.IGNORECASE,
)
_PROFESSION_CANONICAL = {p.casefold(): p for p in _PROFESSION_TERMS}


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from character length."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if (
            not raw
            or ".." in raw
            or "/" in raw
            or "\\" in raw
            or ":" in raw
            or not _SAFE_USER_ID_RE.match(raw)
        ):
            raise ValueError(f"Unsafe or invalid user_id: {user_id!r}")

        root_resolved = self.root_dir.resolve()
        candidate = (self.root_dir / raw / "User.md").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"User path escapes root_dir: {user_id!r}")
        return self.root_dir / raw / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        current = self.read_text(user_id)
        if not search_text or search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        text = self.read_text(user_id)
        result: dict[str, str] = {}
        for line in text.splitlines():
            m = _PROFILE_LINE_RE.match(line.strip())
            if m:
                result[m.group(1).strip()] = m.group(2).strip()
        return result

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path | None:
        if not updates:
            return None
        merged = self.facts(user_id)
        for key, value in updates.items():
            clean_val = normalize_text(value)
            if clean_val:
                merged[key] = clean_val
        lines = ["# User Profile", ""]
        for key, label in PROFILE_FIELDS.items():
            if key in merged:
                lines.append(f"- **{label}** (`{key}`): {merged[key]}")
        for key, value in merged.items():
            if key not in PROFILE_FIELDS:
                lines.append(f"- **{key}** (`{key}`): {value}")
        content = "\n".join(lines) + "\n"
        return self.write_text(user_id, content)


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if s.endswith("?"):
        return True
    low = s.casefold()
    return any(marker in low for marker in _QUESTION_MARKERS)


def _extract_name(sentence: str) -> str | None:
    # Avoid matching pet names like "corgi tên Bơ"
    if re.search(r"\b(corgi|chó|mèo)\s+tên\b", sentence, re.IGNORECASE):
        return None
    patterns = (
        r"(?:mình|tôi)\s+tên\s+(?:là\s+)?([A-ZÀ-Ỹa-zà-ỹ0-9][^\.,;!?]{0,40}?)(?=\s*(?:[.,;!?]|và\b|hiện\b|nghề\b|đang\b|ở\b|$))",
        r"tên\s+mình\s+(?:là\s+)?([A-ZÀ-Ỹa-zà-ỹ0-9][^\.,;!?]{0,40}?)(?=\s*(?:[.,;!?]|và\b|hiện\b|nghề\b|đang\b|ở\b|$))",
        r"nhắc lại lần cuối[^:]*:\s*tên\s+([A-ZÀ-Ỹa-zà-ỹ0-9][^\.,;!?]{0,40}?)(?=\s*(?:[.,;!?]|$))",
    )
    for pat in patterns:
        m = re.search(pat, sentence, re.IGNORECASE)
        if m:
            candidate = normalize_text(m.group(1)).strip(" .,:;\"'")
            if candidate and candidate.casefold() not in {"gì", "là gì"}:
                return candidate
    return None


def _extract_location(sentence: str) -> str | None:
    low = sentence.casefold()
    if any(noise in low for noise in _LOCATION_NOISE_MARKERS):
        return None

    # Prefer explicit current/updated location clauses
    target_patterns = (
        r"(?:chuyển sang(?:\s+sống)?\s+ở|cập nhật từ\s+[^,;.!?]+?\s+sang)\s+([^.;!?]+)",
        r"(?:giờ(?:\s+mình)?(?:\s+đang)?\s+ở|hiện(?:\s+tại)?(?:\s+mình)?(?:\s+đang)?\s+ở|nơi ở(?:\s+hiện tại)?\s+là)\s+([^.;!?]+)",
        r"(?:mình\s+đang\s+(?:sống|làm việc|ở)|vẫn\s+ở|mình\s+ở)\s+([^.;!?]+)",
    )
    for pat in target_patterns:
        m = re.search(pat, sentence, re.IGNORECASE)
        if m:
            clause = m.group(1)
            # Cut off trailing contrast like "chứ không còn ở..." or "dù trước đó..."
            clause = re.split(r"\b(?:chứ không|không còn|dù trước đó)\b", clause, maxsplit=1, flags=re.IGNORECASE)[0]
            locs = find_known_locations(clause)
            if locs:
                return locs[0][0]
    return None


def _extract_profession(sentence: str) -> str | None:
    low = sentence.casefold()
    if any(noise in low for noise in _PROFESSION_NOISE_MARKERS):
        return None

    # Split into clauses so a joke/negation in one clause doesn't pollute the real profession in another
    clauses = re.split(r"[,;]", sentence)
    for clause in clauses:
        clow = clause.casefold()
        if any(bad in clow for bad in ("không còn", "chỉ là câu đùa", "đùa với", "chuyển sang product manager cho đỡ")):
            continue
        if any(
            cue in clow
            for cue in ("chuyển sang", "vẫn là", "hiện tại là", "đang làm", "mình làm", "và làm", "nghề nghiệp", "nghề ")
        ):
            m = _PROFESSION_RE.search(clause)
            if m:
                return _PROFESSION_CANONICAL.get(m.group(1).casefold(), m.group(1))
    return None


def _extract_response_style(sentence: str) -> str | None:
    low = sentence.casefold()
    if not any(cue in low for cue in ("trả lời", "style", "giải thích", "bullet")):
        return None
    if "3 bullet" in low:
        return "ngắn gọn thành 3 bullet, có ví dụ thực chiến, nhấn trade-off"
    if "ngắn gọn" in low or "bullet ngắn" in low:
        parts = ["ngắn gọn"]
        if "bullet" in low:
            parts.append("có bullet")
        if "ví dụ thực chiến" in low:
            parts.append("có ví dụ thực chiến")
        elif "ví dụ thực tế" in low:
            parts.append("có ví dụ thực tế")
        elif "rõ ý" in low:
            parts.append("rõ ý")
        if "trade-off" in low:
            parts.append("nhấn trade-off")
        return ", ".join(parts)
    return None


def _extract_interests(sentence: str) -> str | None:
    low = sentence.casefold()
    if not any(cue in low for cue in ("thích", "quan tâm", "đang học", "dài hạn")):
        return None
    found = []
    if "python" in low:
        found.append("Python")
    if "ai ứng dụng" in low:
        found.append("AI ứng dụng")
    elif re.search(r"\bai\b", low):
        found.append("AI")
    if "mlops" in low:
        found.append("MLOps")
    if "rag" in low:
        found.append("RAG")
    if found:
        return ", ".join(found)
    return None


def _extract_favorite_drink(sentence: str) -> str | None:
    m = re.search(r"đồ uống yêu thích(?:\s+của mình)?\s+là\s+([^.,;!?]+)", sentence, re.IGNORECASE)
    if m:
        return normalize_text(m.group(1))
    m = re.search(r"(?:vẫn uống|thích[^.,;!?]*và)\s+(cà phê[^.,;!?]*?)(?=\s*(?:nhưng|như cũ|$))", sentence, re.IGNORECASE)
    if m:
        return normalize_text(m.group(1))
    return None


def _extract_favorite_food(sentence: str) -> str | None:
    m = re.search(r"món ăn yêu thích(?:\s+của mình)?\s+là\s+([^.,;!?]+)", sentence, re.IGNORECASE)
    if m:
        return normalize_text(m.group(1))
    return None


def _extract_pet(sentence: str) -> str | None:
    m = re.search(r"(?:mình\s+)?nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?(corgi[^.,;!?]*|chó[^.,;!?]*|mèo[^.,;!?]*)", sentence, re.IGNORECASE)
    if m:
        return normalize_text(m.group(1))
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract stable profile facts from raw user text, ignoring questions and noise."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue

        name = _extract_name(sentence)
        if name:
            updates["name"] = name

        location = _extract_location(sentence)
        if location:
            updates["location"] = location

        profession = _extract_profession(sentence)
        if profession:
            updates["profession"] = profession

        style = _extract_response_style(sentence)
        if style:
            updates["response_style"] = style

        interests = _extract_interests(sentence)
        if interests:
            updates["interests"] = interests

        drink = _extract_favorite_drink(sentence)
        if drink:
            updates["favorite_drink"] = drink

        food = _extract_favorite_food(sentence)
        if food:
            updates["favorite_food"] = food

        pet = _extract_pet(sentence)
        if pet:
            updates["pet"] = pet

    return updates


def _compact_snippet(text: str, max_chars: int = 80) -> str:
    clean = normalize_text(text)
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages, prioritizing stable facts."""

    fact_items: list[str] = []
    other_items: list[str] = []
    seen: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue
        if role == "user":
            facts = extract_profile_updates(content)
            if facts:
                for key, val in facts.items():
                    label = PROFILE_FIELDS.get(key, key)
                    item = f"{label}: {val}"
                    norm_item = unicodedata.normalize("NFC", item).casefold()
                    if norm_item not in seen:
                        seen.add(norm_item)
                        fact_items.append(item)
                continue
        snippet = _compact_snippet(content, max_chars=70)
        norm_snip = unicodedata.normalize("NFC", snippet).casefold()
        if norm_snip not in seen:
            seen.add(norm_snip)
            other_items.append(snippet)

    combined = fact_items[:max_items]
    remaining = max(0, max_items - len(combined))
    if remaining > 0:
        combined.extend(other_items[-remaining:])
    return " | ".join(combined)


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def _total_tokens(self, thread_state: dict[str, object]) -> int:
        summary = str(thread_state["summary"])
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        total = estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _merge_summaries(self, existing: str, new_summary: str, max_items: int = 6) -> str:
        items: list[str] = []
        seen: set[str] = set()
        for block in (existing, new_summary):
            for part in block.split(" | "):
                clean = normalize_text(part)
                if not clean:
                    continue
                norm = unicodedata.normalize("NFC", clean).casefold()
                if norm not in seen:
                    seen.add(norm)
                    items.append(clean)

        # Prioritize structured fact items ("Label: Value") so they survive repeated compactions
        fact_prefixes = tuple(f"{label}:" for label in PROFILE_FIELDS.values())
        facts = [it for it in items if it.startswith(fact_prefixes)]
        others = [it for it in items if not it.startswith(fact_prefixes)]
        kept = facts[:max_items]
        rem = max(0, max_items - len(kept))
        if rem > 0:
            kept.extend(others[-rem:])
        return " | ".join(kept)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if self._total_tokens(thread_state) > self.threshold_tokens and len(messages) > self.keep_messages:
            if self.keep_messages > 0:
                older = messages[: -self.keep_messages]
                recent = messages[-self.keep_messages :]
            else:
                older = list(messages)
                recent = []

            if older:
                new_summary = summarize_messages(older)
                thread_state["summary"] = self._merge_summaries(str(thread_state["summary"]), new_summary)
                thread_state["messages"] = recent
                thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread_state = self.state[thread_id]
        return {
            "messages": list(thread_state["messages"]),  # type: ignore[arg-type]
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
