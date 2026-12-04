import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from feedback import build_prompt, generate_feedback, write_feedback
from interview_config import (
    InterviewConfig,
    build_first_message,
    build_system_prompt,
    load_config,
    pick_questions,
)
from transcript import Transcript

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_config(ROOT / "interview.json")


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


# --- interview_config ---------------------------------------------------------

def test_picks_the_configured_number_of_distinct_questions(config):
    qs = pick_questions(config, seed=1)
    assert len(qs) == config.num_questions
    assert len(set(qs)) == len(qs)
    bank = {q for topic in config.question_bank.values() for q in topic}
    assert set(qs) <= bank


def test_questions_spread_across_topics(config):
    qs = pick_questions(config, seed=3)
    topic_of = {q: t for t, topic in config.question_bank.items() for q in topic}
    # 5 questions from 5 topics: one per topic.
    assert len({topic_of[q] for q in qs}) == min(config.num_questions, len(config.question_bank))


def test_same_seed_same_questions(config):
    assert pick_questions(config, seed=42) == pick_questions(config, seed=42)


def test_more_questions_than_topics_still_works():
    cfg = InterviewConfig("r", "c", "tr", 4, "D", {"a": ["a1", "a2", "a3"], "b": ["b1"]})
    assert sorted(pick_questions(cfg, seed=0)) == ["a1", "a2", "a3", "b1"]


def test_rejects_impossible_question_count(tmp_path):
    bad = {"role": "r", "company": "c", "language": "tr", "num_questions": 9,
           "interviewer_name": "D", "question_bank": {"a": ["q1", "q2"]}}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_prompt_contains_questions_in_order(config):
    qs = pick_questions(config, seed=5)
    prompt = build_system_prompt(config, qs)
    positions = [prompt.index(q) for q in qs]
    assert positions == sorted(positions)
    assert config.role in prompt
    assert str(config.num_questions) in build_first_message(config)


# --- transcript -----------------------------------------------------------------

def test_records_turns_and_measures_response_latency():
    clock = FakeClock()
    t = Transcript(["q1"], clock=clock)
    t.add("agent", "Merhaba")
    clock.now = 5.0
    t.add("user", "Merhaba, hazırım")
    clock.now = 6.2
    t.add("agent", "İlk soru")
    clock.now = 20.0
    t.add("user", "Cevabım")
    clock.now = 22.0
    t.add("agent", "Teşekkürler")
    assert t.response_latencies() == [1.2, 2.0]
    summary = t.latency_summary()
    assert summary["responses"] == 2 and summary["median_s"] == 1.6 and summary["max_s"] == 2.0


def test_interruption_correction_replaces_agent_text():
    t = Transcript([])
    t.add("agent", "Uzun bir cümle ve devamı")
    t.add("agent", "Başka")
    t.correct_last_agent_turn("Uzun bir cümle ve devamı", "Uzun bir cümle")
    assert t.turns[0]["text"] == "Uzun bir cümle" and t.turns[0]["interrupted"]


def test_save_writes_utf8_json(tmp_path):
    t = Transcript(["Overfitting nedir?"])
    t.add("user", "Ezberleme, genelleyememe")
    t.add_ping(80)
    path = t.save(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["turns"][0]["text"] == "Ezberleme, genelleyememe"
    assert data["latency"]["median_ping_ms"] == 80
    assert "Ezberleme" in path.read_text(encoding="utf-8")  # not \u-escaped


# --- feedback -------------------------------------------------------------------

RECORD = {
    "questions": ["Overfitting nedir?", "RAG nedir?"],
    "turns": [
        {"role": "agent", "text": "Overfitting nedir?", "t": 0},
        {"role": "user", "text": "Modelin eğitim verisini ezberlemesi.", "t": 4},
        {"role": "agent", "text": "Güzel. RAG nedir?", "t": 5},
        {"role": "user", "text": "Dokümanlardan bağlam çekip LLM'e vermek.", "t": 9},
    ],
    "latency": {"responses": 1, "median_s": 1.0, "max_s": 1.0},
}


class FakeGenAI:
    def __init__(self):
        self.calls = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append(SimpleNamespace(model=model, contents=contents, config=config))
        return SimpleNamespace(text="## Özet\nİyi bir başlangıç.")


def test_feedback_prompt_includes_questions_and_dialogue():
    prompt = build_prompt(RECORD)
    assert "1. Overfitting nedir?" in prompt and "2. RAG nedir?" in prompt
    assert "Aday: Modelin eğitim verisini ezberlemesi." in prompt
    assert "Gelişim alanları" in prompt


def test_generate_feedback_calls_llm_with_system_instruction():
    fake = FakeGenAI()
    text = generate_feedback(RECORD, client=fake, model="test-model")
    assert text.startswith("## Özet")
    call = fake.calls[0]
    assert call.model == "test-model"
    assert "hiring manager" in call.config.system_instruction


def test_no_llm_call_when_candidate_never_spoke():
    fake = FakeGenAI()
    record = {"questions": ["q"], "turns": [{"role": "agent", "text": "Merhaba", "t": 0}]}
    assert "kaydedilmedi" in generate_feedback(record, client=fake)
    assert fake.calls == []


def test_write_feedback_appends_latency(tmp_path):
    path = tmp_path / "interview_x.json"
    path.write_text(json.dumps(RECORD, ensure_ascii=False), encoding="utf-8")
    out = write_feedback(path, client=FakeGenAI())
    assert out.name == "interview_x_feedback.md"
    assert "medyan 1.0 sn" in out.read_text(encoding="utf-8")
