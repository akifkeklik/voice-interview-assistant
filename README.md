# Voice Interview-Practice Assistant

A real-time voice assistant that runs a mock **AI-engineering interview in Turkish**. You speak and it answers out loud: it asks questions, follows up on vague answers and gives short feedback after each one. When the interview ends, it saves the transcript and an LLM writes a scored review with improvement areas.

<!-- Demo: add a 30-second GIF or video of a real session here -->

## How it works

```
interview.json ──► pick 5 questions ──► system prompt + first message
                                              │  (session overrides)
                                              ▼
 microphone ──► ElevenLabs Agent: speech-to-text → LLM → text-to-speech ──► speakers
                                              │  callbacks
                                              ▼
                          Transcript (turns + timings) ──► transcripts/*.json
                                              │
                                              ▼
                              Gemini ──► transcripts/*_feedback.md
```

- **`interview.json`:** the role, the number of questions and a question bank grouped by topic (ML basics, LLMs, Python, system design, behavioural). Questions are not hard-coded, so editing this file turns it into a backend or data-science interview.
- **`interview_config.py`:** picks questions spread across topics (seedable, so a session can be repeated) and builds the interviewer's system prompt and opening line.
- **`assistant.py`:** connects to an ElevenLabs agent and overrides its prompt, first message and language for this session. It records every turn through the SDK callbacks, including interruptions: when you cut the agent off, its text is corrected to what was actually spoken.
- **`transcript.py`:** a thread-safe transcript (the SDK calls back from its own thread) with response-latency measurement.
- **`feedback.py`:** sends the transcript to Gemini and writes a review: a 1–5 score per question, strengths, and three improvement areas with concrete study suggestions.

## Measuring latency

The SDK's built-in latency callback reports network ping, not how long the assistant takes to answer. The transcript therefore also records the time from **your finished transcript to the agent's reply**, and prints the median and maximum at the end of each session. This is a lower bound on perceived latency: it excludes speech-to-text before the transcript arrives and the start of audio playback.

## Setup

1. **Create an agent** at [elevenlabs.io/app/agents](https://elevenlabs.io/app/agents) (a blank agent is fine). Then:
   - Set its language to **Turkish**.
   - Set its **First message** to the opening line shown by `python assistant.py --dry-run`.
   - Under **Agent settings → Security**, turn on **Enable authentication** and, under Overrides, **System prompt**. The questions and interviewer behaviour are sent from Python as a system-prompt override; the server rejects overrides the agent has not enabled.
   - For `--text` mode, also enable the **Text only** override. Without it the agent stays in voice mode, waits for audio to detect the end of your turn, and never replies to typed messages.
   - On a paid plan you can also enable the First message and Agent language overrides and run with `--override-first-message`, so that both come from `interview.json` as well.
2. **Install** (Python 3.10+; PyAudio provides microphone access):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Configure secrets:** copy `.env.example` to `.env` and add the agent ID, your ElevenLabs API key and a Gemini API key. `.env` is git-ignored and keys are never written in code.

## Run

```bash
python assistant.py --dry-run     # preview questions and prompt, no API calls
python assistant.py               # voice interview; press Enter to finish
python assistant.py --text        # type answers instead (no microphone)
python assistant.py --seed 7      # repeat the same question set
python feedback.py transcripts/interview_<timestamp>.json   # re-run feedback
python -m pytest                  # 13 tests, no API keys needed
```

The ElevenLabs free plan includes a limited amount of conversation time per month. Use `--text` while developing to save credits.

## Tests

The tests cover question selection (count, spread across topics, reproducibility), prompt construction, transcript timing and interruption handling, UTF-8 saving, and the feedback step. The feedback tests use a fake LLM client, so no keys or network are needed.

Started from Codédex's [Create a Voice Virtual Assistant with ElevenLabs](https://www.codedex.io/projects/create-a-voice-virtual-assistant-with-elevenlabs) tutorial (a calendar assistant). The interview logic, JSON-driven question bank, transcript recording, latency measurement, LLM feedback, text mode and tests are my additions.
