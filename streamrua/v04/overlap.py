"""Overlap local streaming inference with the end of an utterance.

Only the session's owner thread calls poll and take. The workers do I/O
only. A speculative request is data, never a Python evaluation. New speech
invalidates a waiting reply even if the decoder has already finished it.
"""

from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from .audit import check
from .steering import confirmed, now


def wire(body):
    # Keep order and numeric types. Python equality would accept True for 1.
    return json.dumps(body, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class Overlap:
    """Consume Voice or DraftVoice with a dedicated Duplex and request builder.

    The builder is passed only previously confirmed speech and the current
    candidate text. It must be side-effect free. If the observation, tools or
    any other model input changed by ASR final, send a new request.
    """

    def __init__(self, client, build):
        self.client = client
        self.build = build
        self.history = []
        self.records = []
        self._pending = self._preview = self._last_onset = None
        self._jobs = []
        self._fence = None
        self._pool = ThreadPoolExecutor(4)
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self._closed = True
        if self._preview is not None or error[0]:
            self._cancel("shutdown")
        self._pool.shutdown(wait=True)
        if not error[0]:
            for task in self._jobs:
                task.result()

    def _read(self, entry, fence):
        if fence:
            fence.result()
        entry["sent_ns"] = now()
        stream = self.client.stream(entry["serial"], entry["input"])
        entry["events"].extend(stream)
        entry["ended_ns"] = now()

    def _send(self, body, preview=None):
        check(self._pending is None, "An earlier turn still owns the session")
        record = {
            "serial": len(self.records) + 1,
            "version": len(self.history) + 1,
            "draft": asdict(preview) if preview else None,
            "input": copy.deepcopy(body),
            "events": [],
            "queued_ns": now(),
        }
        self.records.append(record)
        self._pending, self._preview = record, preview
        self._reader = self._pool.submit(self._read, record, self._fence)
        self._jobs.append(self._reader)

    def _interrupt(self, item, previous):
        if previous:
            previous.result()
        item["interrupt"] = self.client.interrupt(item["serial"])

    def _cancel(self, reason):
        item = self._pending
        if not item:
            return
        self._pending = self._preview = None
        item.update(revoked_ns=now(), reason=reason)
        self._fence = self._pool.submit(self._interrupt, item, self._fence)
        self._jobs.append(self._fence)

    def _request(self, text):
        return self.build((*self.history, text))

    @property
    def waiting(self):
        """True until a final request is withdrawn, replaced or taken."""
        return bool(self._pending and "authorized_ns" in self._pending)

    def poll(self, voice):
        """Same return convention as Voice.poll. No action is returned here."""
        check(not self._closed, "Closed session")
        with voice.lock:
            onset = voice.speech_onset_ns
            result = voice.poll()
            preview = getattr(voice, "draft", None)
            match = getattr(voice, "matched", None)
        if onset and onset != self._last_onset:
            self._last_onset = onset
            self._cancel("speech")
        if not result:
            if self._preview and self._preview is not preview:
                self._cancel("withdrawn")
            if preview and not self._pending and onset:
                check(preview.version == len(self.history) + 1, "Invalid preview owner")
                self._send(self._request(preview.text), preview)
            return None
        text, final = result
        body = self._request(text)
        if self._pending:
            if not self._preview:
                self._cancel("superseded")
            elif (
                self._preview is not match
                or match.text != text
                or match.emitted_ns > final
            ):
                self._cancel("transcript")
            elif wire(body) != wire(self._pending["input"]):
                self._cancel("observation")
        if not self._pending:
            self._send(body)
        self.history.append(text)
        self._preview = None
        self._pending.update(asr_final=final, authorized_ns=now(), text=text)
        return result

    def take(self, voice, version):
        """Return one validated complete reply to its owner, at most once.

        The caller must still verify command ownership at each control step.
        A new capture suppresses delivery while listening, even before onset.
        """
        check(not self._closed, "Closed session")
        with voice.lock:
            item = self._pending
            if (
                voice.listening
                or voice.stopped.is_set()
                or not item
                or "authorized_ns" not in item
                or type(version) is not int
                or item["version"] != version
                or voice.session.version != version
                or not self._reader.done()
            ):
                return None
            self._pending = None
            self._reader.result()
            calls = confirmed(item["events"])
            item["released_ns"] = now()
            return calls
