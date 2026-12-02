from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore


def make_config(tmp_path: Path):
    """Build an isolated config for student tests with a low compact threshold."""

    base = load_config(Path(__file__).resolve().parents[3])
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=120,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, and edited safely."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("student_a") == ""
    assert store.file_size("student_a") == 0

    path = store.write_text("student_a", "# User Profile\n- Location: Đà Nẵng\n- Note: Đà Nẵng\n")
    assert path.exists()
    assert store.file_size("student_a") > 0

    changed = store.edit_text("student_a", "Đà Nẵng", "Huế")
    assert changed is True
    content = store.read_text("student_a")
    assert "- Location: Huế" in content
    assert "- Note: Đà Nẵng" in content  # only first occurrence replaced

    assert store.edit_text("student_a", "không tồn tại", "Hà Nội") is False


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction and preserve recent messages + summary."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    for idx in range(10):
        agent.reply(
            "u_compact",
            "long_thread",
            f"Lượt {idx}: " + ("Ghi chú kỹ thuật dài để kích hoạt cơ chế compact memory. " * 6),
        )

    assert agent.compaction_count("long_thread") > 0
    ctx = agent.compact_memory.context("long_thread")
    assert isinstance(ctx["summary"], str) and len(ctx["summary"]) > 0
    assert len(ctx["messages"]) <= cfg.compact_keep_messages + 1


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions/restarts and baseline does not."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Minh Tuấn. Mình đang sống ở Quy Nhơn và làm data engineer."
    baseline.reply("u_recall", "session_1", intro)
    advanced.reply("u_recall", "session_1", intro)

    # Fresh thread + new AdvancedAgent instance to prove disk persistence
    restarted_advanced = AdvancedAgent(cfg, force_offline=True)
    question = "Mình tên gì, đang sống ở đâu và làm nghề gì?"
    base_ans = baseline.reply("u_recall", "session_2", question)["response"].casefold()
    adv_ans = restarted_advanced.reply("u_recall", "session_2", question)["response"].casefold()

    assert "minh tuấn" not in base_ans
    assert "quy nhơn" not in base_ans
    assert "minh tuấn" in adv_ans
    assert "quy nhơn" in adv_ans
    assert "data engineer" in adv_ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(20):
        msg = f"Turn {idx}: " + ("Phân tích trade-off giữa recall và chi phí prompt token trong hệ thống agent. " * 6)
        baseline.reply("u_load", "stress_thread", msg)
        advanced.reply("u_load", "stress_thread", msg)

    assert advanced.compaction_count("stress_thread") >= 2
    assert baseline.compaction_count("stress_thread") == 0
    assert 0 < advanced.prompt_token_usage("stress_thread") < baseline.prompt_token_usage("stress_thread")


def test_correction_and_noise_outside_dataset(tmp_path: Path) -> None:
    """Extra case outside dataset: correction overwrites old fact while jokes/trips are ignored."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.reply("u_noise", "t1", "Mình đang sống ở Hải Phòng và làm backend engineer.")
    agent.reply("u_noise", "t1", "Mình không còn ở Hải Phòng, giờ mình chuyển sang sống ở Cần Thơ.")
    agent.reply("u_noise", "t1", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("u_noise", "t1", "Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer.")

    ans = agent.reply("u_noise", "t2", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"].casefold()
    assert "cần thơ" in ans
    assert "backend engineer" in ans
    assert "hải phòng" not in ans
    assert "tokyo" not in ans
    assert "product manager" not in ans
