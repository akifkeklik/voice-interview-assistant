"""Turn a saved interview transcript into written feedback with an LLM (Gemini).

Runs automatically at the end of assistant.py, or on any saved transcript:
    python feedback.py transcripts/interview_20261204_193000.json
"""

import json
import os
import sys
from pathlib import Path

from transcript import as_dialogue

DEFAULT_MODEL = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = """You are an experienced AI engineering hiring manager reviewing the \
transcript of a spoken mock interview. Write the review in Turkish, in Markdown.

Be specific and fair: quote or paraphrase what the candidate actually said. Speech-to-text \
can garble words, so judge the ideas, not the wording. If the candidate did not answer a \
question, say so instead of inventing an answer."""

TEMPLATE = """Mülakat sırasında sorulması planlanan sorular:
{questions}

Konuşma dökümü:
{dialogue}

Şu başlıklarla bir değerlendirme yaz:

## Özet
2-3 cümlelik genel değerlendirme.

## Soru soru
Her soru için: 1-5 arası puan, iyi olan kısım, eksik kalan kısım ve daha güçlü bir cevabın \
içermesi gereken 1-2 nokta.

## Güçlü yönler
En fazla 3 madde.

## Gelişim alanları
En önemli 3 gelişim alanı; her biri için somut bir çalışma önerisi.
"""


def build_prompt(record):
    questions = "\n".join(f"{i}. {q}" for i, q in enumerate(record["questions"], 1))
    return TEMPLATE.format(questions=questions, dialogue=as_dialogue(record["turns"]))


def generate_feedback(record, client=None, model=None):
    """Return feedback as Markdown. `client` can be any object with the google-genai interface."""
    if not any(t["role"] == "user" for t in record["turns"]):
        return "## Özet\nAdayın cevabı kaydedilmedi; değerlendirilecek bir konuşma yok.\n"

    from google.genai import types

    if client is None:
        from google import genai

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    response = client.models.generate_content(
        model=model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        contents=build_prompt(record),
        config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION, temperature=0.3),
    )
    return response.text


def write_feedback(transcript_path, client=None):
    transcript_path = Path(transcript_path)
    record = json.loads(transcript_path.read_text(encoding="utf-8"))
    text = generate_feedback(record, client=client)

    lat = record.get("latency", {})
    if lat.get("responses"):
        text += (
            f"\n\n---\nYanıt gecikmesi: medyan {lat['median_s']} sn, en uzun {lat['max_s']} sn "
            f"({lat['responses']} cevap)."
        )
    out = transcript_path.with_name(transcript_path.stem + "_feedback.md")
    out.write_text(text, encoding="utf-8")
    return out


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent / ".env")
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2:
        sys.exit("usage: python feedback.py <transcript.json>")
    print(f"Feedback written to {write_feedback(sys.argv[1])}")
