"""Tests for ace_next enriched Skillbook.stats() and SkillManager token_budget."""

import json

import pytest

from ace_next.core.skillbook import Skillbook
from ace_next.core.outputs import (
    ExtractedLearning,
    ReflectorOutput,
    SkillManagerOutput,
    UpdateBatch,
)
from ace_next.implementations.skill_manager import SkillManager


# ---------------------------------------------------------------------------
# Mock LLM that captures the prompt it receives
# ---------------------------------------------------------------------------


class _CaptureLLM:
    """Minimal LLM mock that records the last prompt and returns canned output."""

    def __init__(self) -> None:
        self.last_prompt: str = ""

    def complete(self, prompt: str, **kwargs):
        self.last_prompt = prompt
        return ""

    def complete_structured(self, prompt: str, response_model, **kwargs):
        self.last_prompt = prompt
        return SkillManagerOutput(
            update=UpdateBatch(reasoning="noop", operations=[]),
            raw={},
        )


# ---------------------------------------------------------------------------
# Helper: build a minimal ReflectorOutput
# ---------------------------------------------------------------------------

def _make_reflection() -> ReflectorOutput:
    return ReflectorOutput(
        reasoning="test",
        correct_approach="test",
        key_insight="test",
        extracted_learnings=[
            ExtractedLearning(learning="test learning", atomicity_score=0.9)
        ],
    )


# ---------------------------------------------------------------------------
# TestEnrichedStats
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestEnrichedStats:
    """Verify enriched fields produced by Skillbook.stats()."""

    def test_high_performing_count(self):
        sb = Skillbook()
        sb.add_skill("sec", "hp skill", metadata={"helpful": 6, "harmful": 1})
        sb.add_skill("sec", "normal skill", metadata={"helpful": 3, "harmful": 0})
        stats = sb.stats()
        assert stats["high_performing"] == 1

    def test_problematic_count(self):
        sb = Skillbook()
        sb.add_skill("sec", "bad skill", metadata={"helpful": 2, "harmful": 3})
        sb.add_skill("sec", "equal skill", metadata={"helpful": 1, "harmful": 1})
        sb.add_skill("sec", "good skill", metadata={"helpful": 5, "harmful": 0})
        stats = sb.stats()
        # bad (3>=2, 3>0) and equal (1>=1, 1>0) are problematic
        assert stats["problematic"] == 2

    def test_unused_count(self):
        sb = Skillbook()
        sb.add_skill("sec", "unused skill")  # all counters default to 0
        sb.add_skill("sec", "used skill", metadata={"helpful": 1})
        stats = sb.stats()
        assert stats["unused"] == 1

    def test_neutral_not_unused(self):
        sb = Skillbook()
        sb.add_skill("sec", "neutral skill", metadata={"neutral": 3})
        stats = sb.stats()
        assert stats["unused"] == 0

    def test_by_section_breakdown(self):
        sb = Skillbook()
        sb.add_skill("alpha", "a1", metadata={"helpful": 2, "harmful": 1})
        sb.add_skill("alpha", "a2", metadata={"helpful": 3, "harmful": 0})
        sb.add_skill("beta", "b1", metadata={"helpful": 1, "harmful": 1})
        stats = sb.stats()
        by_sec = stats["by_section"]
        assert by_sec["alpha"] == {"count": 2, "helpful": 5, "harmful": 1}
        assert by_sec["beta"] == {"count": 1, "helpful": 1, "harmful": 1}

    def test_stats_active_skills_only(self):
        sb = Skillbook()
        s = sb.add_skill("sec", "active", metadata={"helpful": 1})
        sb.add_skill("sec", "deleted", metadata={"harmful": 1})
        # Soft-delete the second skill
        sb.remove_skill(sb.skills()[-1].id, soft=True)
        stats = sb.stats()
        assert stats["skills"] == 1
        assert stats["problematic"] == 0
        assert stats["by_section"]["sec"]["count"] == 1

    def test_stats_backward_compatible(self):
        sb = Skillbook()
        sb.add_skill("sec", "s1", metadata={"helpful": 2, "harmful": 1, "neutral": 3})
        stats = sb.stats()
        # Original keys still present with correct values
        assert stats["sections"] == 1
        assert stats["skills"] == 1
        assert stats["tags"] == {"helpful": 2, "harmful": 1, "neutral": 3}


# ---------------------------------------------------------------------------
# TestSkillManagerTokenBudget
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSkillManagerTokenBudget:
    """Verify SkillManager prompt enrichment with enriched stats and token_budget."""

    def test_enriched_stats_in_prompt(self):
        llm = _CaptureLLM()
        sm = SkillManager(llm)
        sb = Skillbook()
        sb.add_skill("sec", "hp skill", metadata={"helpful": 6, "harmful": 0})
        sb.add_skill("sec", "unused skill")

        sm.update_skills(
            reflection=_make_reflection(),
            skillbook=sb,
            question_context="test",
            progress="1/1",
        )

        prompt = llm.last_prompt
        # The prompt should contain the enriched stats JSON
        assert "high_performing" in prompt
        assert "problematic" in prompt
        assert "unused" in prompt
        assert "by_section" in prompt

    def test_token_budget_in_prompt(self):
        llm = _CaptureLLM()
        sm = SkillManager(llm, token_budget=80000)
        sb = Skillbook()
        sb.add_skill("sec", "some skill", metadata={"helpful": 1})

        sm.update_skills(
            reflection=_make_reflection(),
            skillbook=sb,
            question_context="test",
            progress="1/1",
        )

        prompt = llm.last_prompt
        # Parse the stats JSON from the prompt to verify token fields
        assert "token_budget" in prompt
        assert "token_estimate" in prompt
        assert "over_budget" in prompt
        assert "80000" in prompt

    def test_no_token_budget_in_prompt(self):
        llm = _CaptureLLM()
        sm = SkillManager(llm)  # no token_budget
        sb = Skillbook()
        sb.add_skill("sec", "some skill", metadata={"helpful": 1})

        sm.update_skills(
            reflection=_make_reflection(),
            skillbook=sb,
            question_context="test",
            progress="1/1",
        )

        # Extract the stats JSON from the prompt and verify it has no token fields.
        # The prompt template itself mentions "token_budget" in instructions,
        # so we check the actual stats dict, not the full prompt text.
        prompt = llm.last_prompt
        stats_str = prompt.split("### Skillbook Statistics\n")[1].split("\n\n")[0]
        stats = json.loads(stats_str)
        assert "token_budget" not in stats
        assert "token_estimate" not in stats
        assert "over_budget" not in stats
