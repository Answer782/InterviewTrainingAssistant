"""Verify received fixed-card text before allowing it onto a reading surface.

This owner is per physical request. It never generates text: only bytes already
received from the remote stream can be returned. Leading/trailing whitespace and
CR/CRLF line endings are the only permitted differences. A possible trailing
whitespace run is held until the next non-whitespace character, so a stream split
cannot hide an insertion or accidentally reject permitted outer padding.
"""

from __future__ import annotations

from hashlib import sha256

MAX_CANONICAL_CHARS = 320 * 1024
MAX_OUTER_PADDING_CHARS = 4096


def normalize_verbatim_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


class FixedCardVerbatimError(ValueError):
    """A bounded, non-secret failure code; no personal body in the exception."""


class FixedCardVerbatimGuard:
    """Check exact canonical prefixes and the complete remote terminal body."""

    def __init__(self, canonical: str) -> None:
        self.canonical = normalize_verbatim_text(canonical)
        if not self.canonical or len(self.canonical) > MAX_CANONICAL_CHARS:
            raise FixedCardVerbatimError("fixed_card_reference_invalid")
        self.canonical_sha256 = sha256(self.canonical.encode("utf-8")).hexdigest()
        self.verified_chars = 0
        self._whitespace = ""
        self._pending_cr = False
        self._leading_padding = 0
        self._closed = False

    def feed(self, fragment: str) -> str:
        if self._closed:
            raise FixedCardVerbatimError("fixed_card_delta_after_terminal")
        if not fragment:
            return ""
        # A CR at a chunk boundary must wait for the possible LF; otherwise
        # normalising independent chunks would turn CRLF into two newlines.
        if self._pending_cr:
            fragment = "\r" + fragment
            self._pending_cr = False
        if fragment.endswith("\r"):
            fragment = fragment[:-1]
            self._pending_cr = True
        return self._feed_normalized(fragment.replace("\r\n", "\n").replace("\r", "\n"))

    def _feed_normalized(self, text: str) -> str:
        if self.verified_chars == 0:
            stripped = text.lstrip()
            self._leading_padding += len(text) - len(stripped)
            if self._leading_padding > MAX_OUTER_PADDING_CHARS:
                raise FixedCardVerbatimError("fixed_card_padding_limit")
            text = stripped
        pending = self._whitespace + text
        stable = pending.rstrip()
        trailing = pending[len(stable):]
        end = self.verified_chars + len(stable)
        if end > len(self.canonical) or self.canonical[self.verified_chars:end] != stable:
            # Fail before returning this fragment. Previously emitted text
            # remains a labelled draft, never a completed local substitute.
            raise FixedCardVerbatimError("fixed_card_mismatch")
        # Before the last word, pending whitespace may still be part of the
        # remaining canonical. After its last word it is certainly outer
        # padding, so enforce the smaller bound immediately, without waiting
        # for an uncooperative stream to send its terminal.
        if len(trailing) > len(self.canonical) - end + MAX_OUTER_PADDING_CHARS:
            raise FixedCardVerbatimError("fixed_card_padding_limit")
        self._whitespace = trailing
        self.verified_chars = end
        return stable

    def finish(self, remote_body: str) -> str:
        if self._closed:
            raise FixedCardVerbatimError("fixed_card_duplicate_terminal")
        extra = ""
        if self._pending_cr:
            self._pending_cr = False
            extra = self._feed_normalized("\n")
        self._closed = True
        if len(self._whitespace) > MAX_OUTER_PADDING_CHARS:
            raise FixedCardVerbatimError("fixed_card_padding_limit")
        if (self.verified_chars != len(self.canonical)
                or normalize_verbatim_text(remote_body) != self.canonical):
            raise FixedCardVerbatimError("fixed_card_mismatch")
        self._whitespace = ""
        return extra
