"""Write opt-in confirmed speech to a local text file when a scene ends."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic_ns
from uuid import uuid4

from ..session.speaker_transcripts import TranscriptSpeaker


class TranscriptArchive:
    def __init__(self):
        self.started = datetime.now(timezone.utc)
        self._origin = monotonic_ns()
        self._lines = {}
        self.incomplete = False

    def __bool__(self):
        return bool(self._lines) or self.incomplete

    def add(self, event, *, generation=0):
        text, start, end = event.get("raw_text"), event.get("capture_start_ns"), event.get("capture_end_ns")
        source, revision = event.get("source_key"), event.get("revision")
        if (not isinstance(text, str) or not text.strip() or not isinstance(source, tuple)
                or type(start) is not int or type(end) is not int or not 0 <= start <= end
                or type(revision) is not int or revision < 0
                or not source or not all(isinstance(part, (str, int)) for part in source)):
            return False
        speaker = event.get("speaker")
        if speaker not in (TranscriptSpeaker.INTERVIEWER, TranscriptSpeaker.CANDIDATE):
            return False
        # A replacement worker may reuse capture and utterance identifiers.
        source = generation, source
        if source not in self._lines or revision > self._lines[source][0]:
            self._lines[source] = revision, start, end, speaker, text
        return True

    def _clock(self, nanoseconds):
        elapsed = timedelta(microseconds=(nanoseconds - self._origin) // 1000)
        return (self.started + elapsed).astimezone()

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = self.started.astimezone()
        target = directory / f"面试转写-{stamp:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}.txt"
        temp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="\n", dir=directory,
                                    prefix=".transcript-", suffix=".tmp", delete=False) as stream:
                temp = Path(stream.name)
                stream.write(f"面试转写\n本场开始时间 {stamp.isoformat(timespec='seconds')}\n\n")
                if self.incomplete:
                    stream.write("部分发言未能确认收齐。下方仅包含已收到的转写。\n\n")
                for _, start, end, speaker, text in sorted(self._lines.values(), key=lambda row: (row[1], row[2])):
                    left = self._clock(start).isoformat(sep=" ", timespec="milliseconds")
                    right = self._clock(end).strftime("%H:%M:%S.%f")[:-3]
                    name = "面试官" if speaker == TranscriptSpeaker.INTERVIEWER else "本人"
                    stream.write(f"[{left} 至 {right}] {name}\n{text}\n\n")
            temp.replace(target)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        return target
