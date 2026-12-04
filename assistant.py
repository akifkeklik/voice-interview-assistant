"""Voice mock-interview assistant: speak with an ElevenLabs agent, get written feedback.

    python assistant.py              # voice: microphone + speakers
    python assistant.py --text       # type instead of speaking (no microphone needed)
    python assistant.py --dry-run    # show the questions and prompt, call no API
    python assistant.py --seed 7     # repeat a specific set of questions

Flow: interview.json -> questions + system prompt -> ElevenLabs agent session
(speech-to-text, LLM, text-to-speech happen on ElevenLabs' side) -> callbacks
record every turn -> transcript saved -> Gemini writes feedback.
"""

import argparse
import os
import sys
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

from interview_config import build_first_message, build_system_prompt, load_config, pick_questions
from transcript import Transcript

HERE = Path(__file__).parent
TRANSCRIPTS = HERE / "transcripts"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=HERE / "interview.json", help="interview settings JSON")
    p.add_argument("--text", action="store_true", help="type answers instead of using the microphone")
    p.add_argument("--dry-run", action="store_true", help="print the prompt and exit without calling any API")
    p.add_argument("--seed", type=int, help="seed for question selection (same seed, same questions)")
    p.add_argument("--no-feedback", action="store_true", help="skip the Gemini feedback step")
    p.add_argument(
        "--override-first-message",
        action="store_true",
        help="also send the first message and language (paid plans; enable both overrides first)",
    )
    return p.parse_args()


def require_env(name):
    value = os.getenv(name)
    if not value:
        sys.exit(f"Missing {name}. Copy .env.example to .env and fill it in.")
    return value


def build_conversation(agent_id, api_key, overrides, transcript, text_mode, on_end):
    # Imported here so --dry-run works without the SDK's audio dependencies.
    from elevenlabs.client import ElevenLabs
    from elevenlabs.conversational_ai.conversation import Conversation, ConversationInitiationData

    audio = None
    if not text_mode:
        from elevenlabs.conversational_ai.default_audio_interface import DefaultAudioInterface

        audio = DefaultAudioInterface()

    def on_agent(text):
        transcript.add("agent", text)
        print(f"\nDeniz: {text}")

    def on_user(text):
        # In text mode we record what was typed ourselves; ignore any server echo.
        if not text_mode:
            transcript.add("user", text)
            print(f"\nSen:   {text}")

    return Conversation(
        ElevenLabs(api_key=api_key),
        agent_id,
        requires_auth=bool(api_key),
        audio_interface=audio,  # None makes the SDK run the agent in text-only mode
        config=ConversationInitiationData(conversation_config_override=overrides),
        callback_agent_response=on_agent,
        callback_agent_response_correction=lambda orig, fixed: transcript.correct_last_agent_turn(orig, fixed),
        callback_user_transcript=on_user,
        callback_latency_measurement=transcript.add_ping,
        callback_disconnect=lambda details: on_end(),
    )


def flush_pending_input():
    """Drop keypresses typed before the session started (e.g. an extra Enter from a paste)."""
    try:
        import msvcrt

        while msvcrt.kbhit():
            msvcrt.getwch()
    except ImportError:
        try:
            import termios
        except ImportError:
            return
        try:
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        except (termios.error, ValueError):
            pass  # stdin is not a terminal


def run_voice(conversation, ended, grace_s=3.0):
    flush_pending_input()
    print("\nKonuşma başladı. Mikrofona konuş; bitirmek için Enter'a bas.\n")
    started = time.monotonic()

    def wait_for_enter():
        while True:
            input()
            # An Enter in the first seconds is almost always left over from launching.
            if time.monotonic() - started >= grace_s:
                break
        ended.set()

    threading.Thread(target=wait_for_enter, daemon=True).start()
    ended.wait()


def run_text(conversation, transcript, ended):
    print("\nMetin modu. Cevabını yaz ve Enter'a bas; çıkmak için /q yaz.\n")
    while not ended.is_set():
        try:
            line = input().strip()
        except EOFError:
            break
        if line == "/q":
            break
        if line:
            transcript.add("user", line)
            conversation.send_user_message(line)


def main():
    # Windows consoles may default to a legacy code page that mangles Turkish letters.
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    load_dotenv(HERE / ".env")

    config = load_config(args.config)
    questions = pick_questions(config, seed=args.seed)
    system_prompt = build_system_prompt(config, questions)
    first_message = build_first_message(config)

    if args.dry_run:
        print("QUESTIONS\n" + "\n".join(f"  {i}. {q}" for i, q in enumerate(questions, 1)))
        print(f"\nFIRST MESSAGE\n  {first_message}\n\nSYSTEM PROMPT\n{system_prompt}")
        return

    agent_id = require_env("ELEVENLABS_AGENT_ID")
    api_key = os.getenv("ELEVENLABS_API_KEY")  # optional for public agents

    # Override the agent's system prompt for this session (Agent settings > Security >
    # Overrides > System prompt must be enabled). The opening line and language come
    # from the dashboard: first-message overrides are not available on the free plan,
    # and the server rejects any override the agent has not enabled.
    overrides = {"agent": {"prompt": {"prompt": system_prompt}}}
    if args.override_first_message:
        overrides["agent"]["first_message"] = first_message
        overrides["agent"]["language"] = config.language

    transcript = Transcript(questions)
    ended = threading.Event()
    conversation = build_conversation(agent_id, api_key, overrides, transcript, args.text, ended.set)

    conversation.start_session()
    try:
        if args.text:
            run_text(conversation, transcript, ended)
        else:
            run_voice(conversation, ended)
    except KeyboardInterrupt:
        pass
    finally:
        conversation.end_session()
        transcript.conversation_id = conversation.wait_for_session_end()

    path = transcript.save(TRANSCRIPTS)
    lat = transcript.latency_summary()
    print(f"\nTranscript saved: {path}")
    if lat.get("responses"):
        print(f"Response latency: median {lat['median_s']} s, max {lat['max_s']} s over {lat['responses']} replies")

    if args.no_feedback:
        return
    if not os.getenv("GEMINI_API_KEY"):
        print("GEMINI_API_KEY not set; skipping feedback. Run `python feedback.py <transcript>` later.")
        return

    from feedback import write_feedback

    print("Writing feedback with Gemini...")
    out = write_feedback(path)
    print(f"Feedback saved: {out}\n")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
