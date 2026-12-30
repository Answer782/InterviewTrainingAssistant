"""Bounded worker-to-desktop transport; no question or recovery state lives here."""
from __future__ import annotations

import threading
from collections import deque

from ..session.speaker_transcripts import TranscriptSpeaker


class SessionOutbox:
    """One writer owns Connection.send; the event loop only admits messages.

    Admission is publication for the existing last-character boundary. Adjacent
    deltas may share a packet, but receipts/results and identity changes remain
    barriers. A failed/full transport disconnects rather than dropping a body
    and pretending it was delivered. The parent still owns the two-second Job
    deadline if native pipe cancellation cannot stop this writer.
    """

    CAPACITY = 32
    DELTA_BYTES = 64 * 1024

    def __init__(self, connection, *, stop_requested=lambda: False):
        self.connection = connection
        self._stop_requested = stop_requested
        self._condition = threading.Condition()
        self._queue = deque()
        self._progress = None
        self._preview = None
        self._previews_on_wire = {}
        self._stopping = False
        self._accept_diagnostics = True
        self._sending = False
        self._sending_ports = False
        self._sending_archive = False
        self._discarded_on_stop = False
        self._failure = None
        self._closed = False
        self._close_confirmed = False
        self.delivery_complete = False
        self._writer = threading.Thread(target=self._write, name="session-desktop-outbox", daemon=True)
        self._writer.start()

    @property
    def failure(self):
        with self._condition:
            return self._failure

    @property
    def pending_count(self):
        with self._condition:
            return len(self._queue)

    @property
    def alive(self):
        return self._writer.is_alive()

    @staticmethod
    def _delta_key(value):
        if isinstance(value, dict) and value.get("kind") == "answer_delta":
            return value.get("answer_id"), value.get("section")
        return None

    @staticmethod
    def _preview_key(event):
        return event.get("speaker"), event.get("utterance_id")

    @staticmethod
    def _revokes_preview(event, key):
        kind = event.get("kind")
        if kind in {"transcript", "transcript_empty"}:
            return SessionOutbox._preview_key(event) == key
        if kind == "audio_gap":
            return event.get("status") in {"reconnecting", "suspended"} and event.get("speaker") == key[0]
        if kind == "candidate_audio_state":
            return event.get("muted") is True and key[0] == TranscriptSpeaker.CANDIDATE
        return kind == "audio_state" and event.get("interviewer_paused") and key[0] == TranscriptSpeaker.INTERVIEWER

    def _fail(self, error):
        self._failure = self._failure or error
        self._stopping = True
        self._queue.clear()
        self._progress = None
        self._preview = None
        self._previews_on_wire.clear()
        self._condition.notify_all()

    @staticmethod
    def _optional_diagnostic(value):
        return isinstance(value, dict) and (value.get("kind") == "phone_screenshot_action"
            or (value.get("kind") == "audio_gap" and value.get("status") == "padded"))

    @staticmethod
    def _port_registration(value):
        return isinstance(value, dict) and value.get("kind") == "phone_ports"

    @staticmethod
    def _archive_record(value):
        # Only worker-numbered confirmed speech belongs to an opted-in export.
        return (isinstance(value, dict) and value.get("kind") == "transcript"
                and type(value.get("archive_sequence")) is int and value["archive_sequence"] > 0)

    def _discard_pending_diagnostic(self):
        for index, item in enumerate(self._queue):
            if self._optional_diagnostic(item):
                del self._queue[index]
                return True
        return False

    def offer_diagnostic(self, value):
        """Keep at most one optional observation in the existing queue."""
        if not self._optional_diagnostic(value):
            return
        with self._condition:
            # Preserve adjacent body coalescing. Losing the merge would make
            # optional metadata indirectly reduce mandatory admission.
            if (not self._accept_diagnostics or self._stopping or self._failure is not None
                    or len(self._queue) >= self.CAPACITY - 1
                    or (self._queue and self._delta_key(self._queue[-1]) is not None)
                    or any(map(self._optional_diagnostic, self._queue))):
                return
            self._queue.append(dict(value))
            self._condition.notify()

    def send(self, value):
        """Admit without I/O; all queued body text has a fixed byte bound."""
        with self._condition:
            if self._failure is not None:
                raise self._failure
            if self._stopping:
                raise BrokenPipeError("SESSION-IPC-CLOSED")
            if isinstance(value, tuple) and len(value) in (2, 3, 4) and value[0] == "progress":
                self._progress = value
                self._condition.notify()
                return
            if isinstance(value, dict):
                if value.get("kind") == "transcript_partial":
                    # Only the latest provisional line matters. Keep it out
                    # of the publication queue for answers and final records.
                    if value.get("speaker") in (TranscriptSpeaker.INTERVIEWER, TranscriptSpeaker.CANDIDATE):
                        self._preview = {**value, "text": value["text"][:512]}
                        self._condition.notify()
                    return
                if self._preview is not None and self._revokes_preview(value, self._preview_key(self._preview)):
                    self._preview = None
                speaker = TranscriptSpeaker.INTERVIEWER if value.get("kind") == "audio_state" else value.get("speaker")
                wire_key = self._previews_on_wire.get(speaker)
                if wire_key is not None and self._revokes_preview(value, wire_key):
                    del self._previews_on_wire[speaker]
                elif value.get("kind") == "transcript_empty":
                    # An empty terminal for a preview which never reached
                    # the desktop has no display effect and needs no packet.
                    return
            key = self._delta_key(value)
            values = [value]
            if key is not None:
                # Split large fragments on UTF-8 boundaries as well as bounding
                # coalesced packets; no accepted character is discarded.
                raw = value["text"].encode("utf-8")
                if len(raw) > self.CAPACITY * self.DELTA_BYTES:
                    error = BrokenPipeError("SESSION-IPC-OUTBOX-FULL")
                    self._fail(error)
                    raise error
                values = []
                while raw:
                    end = min(len(raw), self.DELTA_BYTES)
                    while end < len(raw) and raw[end] & 0xC0 == 0x80:
                        end -= 1
                    values.append({**value, "text": raw[:end].decode("utf-8")})
                    raw = raw[end:]
                if not values:
                    values = [dict(value)]
            for item in values:
                if key is not None and self._queue and self._delta_key(self._queue[-1]) == key:
                    tail = self._queue[-1]
                    text = tail["text"] + item["text"]
                    if len(text.encode("utf-8")) <= self.DELTA_BYTES:
                        self._queue[-1] = {**tail, "text": text}
                        continue
                # A diagnostic may occupy a spare slot, but it never
                # causes a mandatory body or receipt to be rejected.
                if len(self._queue) >= self.CAPACITY and not self._discard_pending_diagnostic():
                    error = BrokenPipeError("SESSION-IPC-OUTBOX-FULL")
                    self._fail(error)
                    raise error
                self._queue.append(dict(item) if isinstance(item, dict) else item)
            self._condition.notify()

    def _write(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._stopping or self._queue or self._progress is not None
                                         or self._preview is not None)
                if self._stopping:
                    return
                # Progress measures the worker loop, not a desktop backlog.
                # At 2Hz it cannot starve bodies, and must reach the watchdog
                # before queued body packets once a slow reader resumes.
                # Audio samples carry their actual capture ID since progress
                # may pass the ordered notice that confirms that capture.
                if self._progress is not None:
                    value, self._progress = self._progress, None
                elif self._queue:
                    value = self._queue.popleft()
                else:
                    value, self._preview = self._preview, None
                    preview_key = self._preview_key(value)
                    self._previews_on_wire[preview_key[0]] = preview_key
                self._sending = True
                self._sending_ports = self._port_registration(value)
                self._sending_archive = self._archive_record(value)
            try:
                if not self._sending_ports and self._stop_requested() and not self._archive_record(value):
                    # Draining an opt-in archive never restarts business IPC.
                    with self._condition:
                        self._discarded_on_stop = True
                    continue
                self.connection.send(value)
            except Exception:
                with self._condition:
                    if not self._stopping:
                        self._fail(BrokenPipeError("SESSION-IPC-SEND-FAILED"))
                return
            finally:
                with self._condition:
                    self._sending = False
                    self._sending_ports = False
                    self._sending_archive = False
                    self._condition.notify_all()

    def close(self, *, drain=True):
        """Revoke pending delivery, cancel native pipe I/O, then join the writer.

        CPython's Windows PipeConnection.close cancels its active overlapped
        write. A join timeout is an unconfirmed close, never normal completion;
        the parent Job deadline remains authoritative for a stuck native call.
        """
        with self._condition:
            if self._close_confirmed:
                return
            # Pending observations are expendable. An already active send
            # remains subject to the actual pipe close and writer join.
            self._accept_diagnostics = False
            self._discard_pending_diagnostic()
            self._preview = None
            ports_pending = False
            discarded = False
            if not drain and not self._closed and not self._stopping:
                retained = deque(item for item in self._queue
                                 if self._port_registration(item) or self._archive_record(item))
                discarded = len(retained) != len(self._queue) or self._progress is not None
                self._queue = retained
                self._progress = None
                ports_pending = self._sending_ports or any(map(self._port_registration, retained))
            archive_pending = self._sending_archive or any(map(self._archive_record, self._queue))
            if (drain or ports_pending or archive_pending) and not self._closed and not self._stopping:
                self._condition.wait_for(
                    lambda: self._failure is not None or not (self._queue or self._progress or self._sending),
                    timeout=0.4 if archive_pending else 0.1,
                )
            ports_unconfirmed = (self._sending_ports or any(self._port_registration(item) for item in self._queue)
                                 or (ports_pending and self._failure is not None))
            if not self._closed:
                self.delivery_complete = not (discarded or self._discarded_on_stop or self._queue or self._progress
                                              or self._sending or self._failure)
                self._closed = True
            self._stopping = True
            self._queue.clear()
            self._progress = None
            self._condition.notify_all()
        close_error = None
        try:
            self.connection.close()
        except BaseException as error:
            # Native close is the cancellation edge for an active send. Keep
            # its original failure, but still perform the writer join below.
            close_error = error
        self._writer.join(0.5)
        if self._writer.is_alive():
            error = RuntimeError("SESSION-IPC-CLOSE-UNCONFIRMED")
            raise error from close_error
        if ports_unconfirmed:
            error = RuntimeError("SESSION-IPC-PORT-REGISTRATION-UNCONFIRMED")
            raise error from close_error
        if close_error is not None:
            raise close_error
        with self._condition:
            self._close_confirmed = True
