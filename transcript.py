"""Record a conversation as it happens, with timings, and save it to disk.

The ElevenLabs SDK calls our callbacks from its own background thread, so every
write goes through a lock.
"""

import json
import statistics
import threading
import time
from datetime import datetime
from pathlib import Path


class Transcript:
    def __init__(self, questions, clock=time.monotonic):
        self.questions = questions
        self.started_at = datetime.now()
        self.turns = []  # {"role": "agent"|"user", "text": str, "t": seconds since start}
        self.ping_ms = []
        self.conversation_id = None
        self._clock = clock
        self._t0 = clock()
        self._lock = threading.Lock()

    def _elapsed(self):
        return round(self._clock() - self._t0, 3)

    def add(self, role, text):
        with self._lock:
            self.turns.append({"role": role, "text": text, "t": self._elapsed()})

    def correct_last_agent_turn(self, original, corrected):
        # When the user interrupts, the agent's text is cut to what was actually spoken.
        with self._lock:
            for turn in reversed(self.turns):
                if turn["role"] == "agent" and turn["text"] == original:
                    turn["text"] = corrected
                    turn["interrupted"] = True
                    return

    def add_ping(self, ms):
        with self._lock:
            self.ping_ms.append(ms)

    def response_latencies(self):
        """Seconds from the user's finished transcript to the agent's next reply text.

        This approximates "how long did I wait after I stopped talking". It does
        not include speech-to-text time before the transcript arrives, or audio
        playback start, so real perceived latency is somewhat higher.
        """
        latencies = []
        for prev, nxt in zip(self.turns, self.turns[1:]):
            if prev["role"] == "user" and nxt["role"] == "agent":
                latencies.append(round(nxt["t"] - prev["t"], 3))
        return latencies

    def latency_summary(self):
        lat = self.response_latencies()
        summary = {"responses": len(lat)}
        if lat:
            summary["median_s"] = round(statistics.median(lat), 2)
            summary["max_s"] = round(max(lat), 2)
        if self.ping_ms:
            summary["median_ping_ms"] = round(statistics.median(self.ping_ms))
        return summary

    def to_dict(self):
        with self._lock:
            return {
                "started_at": self.started_at.isoformat(timespec="seconds"),
                "conversation_id": self.conversation_id,
                "questions": self.questions,
                "turns": list(self.turns),
                "latency": self.latency_summary(),
            }

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"interview_{self.started_at:%Y%m%d_%H%M%S}.json"
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def as_dialogue(turns, interviewer="Mülakatçı", candidate="Aday"):
    names = {"agent": interviewer, "user": candidate}
    return "\n".join(f"{names[t['role']]}: {t['text']}" for t in turns)
