from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 1.0 if all expected substrings appear, 0.5 if some appear, else 0.0."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight offline quality heuristic in [0, 5].

    Formula:
    - Recall component: recall_points(answer, expected) * 4.0 (0.0, 2.0, or 4.0)
    - Conciseness/clarity bonus: +1.0 if 10 <= len(answer.strip()) <= 350, +0.5 if non-empty, else 0.0
    """

    stripped = (answer or "").strip()
    recall_component = recall_points(stripped, expected) * 4.0
    if 10 <= len(stripped) <= 350:
        clarity_bonus = 1.0
    elif stripped:
        clarity_bonus = 0.5
    else:
        clarity_bonus = 0.0
    return round(min(5.0, max(0.0, recall_component + clarity_bonus)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations using the unified protocol."""

    del config
    users = {conv["user_id"] for conv in conversations}
    before_bytes = sum(agent.memory_file_size(u) for u in users)

    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = conv.get("id", f"conv-{conv_idx}")
        train_thread = f"{conv_id}-train"
        threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{q_idx}"
            threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    after_bytes = sum(agent.memory_file_size(u) for u in users)
    memory_growth = after_bytes - before_bytes

    total_agent_tokens = sum(agent.token_usage(t) for t in threads)
    total_prompt_tokens = sum(agent.prompt_token_usage(t) for t in threads)
    total_compactions = sum(agent.compaction_count(t) for t in threads)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth,
        compactions=total_compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.4f}",
            f"{r.response_quality:.2f}/5",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(table, headers=headers, tablefmt="github")


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        base_cfg = replace(base_config, state_dir=tmp_path / "baseline_state")
        adv_cfg = replace(base_config, state_dir=tmp_path / "advanced_state")

        baseline = BaselineAgent(base_cfg, force_offline=True)
        advanced = AdvancedAgent(adv_cfg, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, base_cfg),
            run_agent_benchmark("Advanced", advanced, conversations, adv_cfg),
        ]
        print(f"=== {title} ===")
        print(format_rows(rows))
        print()


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites offline."""

    config = load_config(Path(__file__).resolve().parents[2])
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    _run_suite("Standard Benchmark (10 conversations, 101 turns, 14 recall questions)", standard, config)
    _run_suite("Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)", stress, config)


if __name__ == "__main__":
    main()
