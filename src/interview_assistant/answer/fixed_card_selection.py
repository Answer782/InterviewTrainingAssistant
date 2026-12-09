"""Remove one negotiated leading field before streaming answer text."""

from ..domain import AnswerBasis

_OPEN = '<FIXED_CARD_ID>'
_CLOSE = '</FIXED_CARD_ID>'
_DYNAMIC_SHORTHAND = '<NONE>'
_MAX_ID_CHARS = 128
_MAX_LEADING_WHITESPACE = 32
MISSING_INPUT_MARKER = '<ANSWER_BASIS>MISSING_INPUT</ANSWER_BASIS>'
PERSONAL_FACTS_UNCONFIRMED_MARKER = '<ANSWER_BASIS>PERSONAL_FACTS_UNCONFIRMED</ANSWER_BASIS>'
GENERAL_KNOWLEDGE_MARKER = '<ANSWER_BASIS>GENERAL_KNOWLEDGE</ANSWER_BASIS>'


def is_fixed_card_id_token(value: str) -> bool:
    """Check a trimmed token against the fixed-card protocol grammar."""
    return 0 < len(value) <= _MAX_ID_CHARS and not any(
        character.isspace() or character in '<>' for character in value
    )


class FixedCardSelectionError(ValueError):
    """The model's in-band card-selection header is malformed or repeated."""


class FixedCardSelectionParser:
    """Parse an optional leading ID without buffering the answer body.

    The model writes the short ID before ``<DETAIL>``. The parser buffers at
    most the incomplete header; after it closes, every body chunk is returned
    immediately. A missing header remains distinguishable from ``NONE`` so a
    locally suggested card cannot silently become the model's decision.
    The current single-body route consumes only one leading field. An
    enabled answer-basis marker can stand in for a NONE card selection.
    """

    def __init__(self, *, strict: bool = True, leading_only: bool = False,
                 allow_card_selection: bool = True, allow_missing_input: bool = False,
                 allow_general_knowledge: bool = False) -> None:
        self.card_id = ''
        self.declared = False
        self.observation_code = ''
        self.answer_basis = AnswerBasis.UNKNOWN
        self._strict = strict
        self._leading_only = leading_only
        self._allow_card_selection = allow_card_selection
        self._basis_markers = {}
        if allow_missing_input:
            self._basis_markers[MISSING_INPUT_MARKER] = AnswerBasis.MISSING_INPUT
            self._basis_markers[PERSONAL_FACTS_UNCONFIRMED_MARKER] = AnswerBasis.PERSONAL_FACTS_UNCONFIRMED
        if allow_general_knowledge:
            self._basis_markers[GENERAL_KNOWLEDGE_MARKER] = AnswerBasis.GENERAL_KNOWLEDGE
        self._inside_header = False
        self._pending = ''
        self._decided = False
        self._tail = ''

    def feed(self, fragment: str) -> str:
        if not fragment:
            return ''
        if not self._strict and not self._leading_only:
            return self._advisory_feed(fragment)
        if self._decided:
            return self._body(fragment)
        self._pending += fragment
        if self._leading_only:
            for marker, basis in self._basis_markers.items():
                if self._pending.startswith(marker):
                    self.answer_basis = basis
                    if self._allow_card_selection:
                        self.card_id, self.declared = 'NONE', True
                    body, self._pending = self._pending[len(marker):], ''
                    self._decided = True
                    return body
            if any(marker.startswith(self._pending) for marker in self._basis_markers):
                return ''
            if not self._allow_card_selection:
                return self._decide_plain()
        stripped = self._pending.lstrip()
        if self._leading_only and len(self._pending) - len(stripped) > _MAX_LEADING_WHITESPACE:
            return self._decide_plain()
        if not stripped:
            if len(self._pending) <= _MAX_LEADING_WHITESPACE:
                return ''
            return self._decide_plain()
        if self._leading_only:
            # Observed cloud reply: a standalone <NONE> line before prose.
            if _DYNAMIC_SHORTHAND.startswith(stripped):
                return ''
            if stripped.startswith(_DYNAMIC_SHORTHAND):
                tail = stripped[len(_DYNAMIC_SHORTHAND):]
                body = tail.lstrip(' \t')
                if len(tail) - len(body) <= _MAX_LEADING_WHITESPACE:
                    if not body:
                        return ''
                    if body.startswith(('\r', '\n')):
                        self.card_id, self.declared = 'NONE', True
                        self._pending = ''
                        self._decided = True
                        return body
        if _OPEN.startswith(stripped):
            return ''
        if not stripped.startswith(_OPEN):
            return self._decide_plain()
        end = stripped.find(_CLOSE, len(_OPEN))
        if self._leading_only and end - len(_OPEN) > _MAX_ID_CHARS:
            self._observe('fixed_card_id_header_too_long')
            return self._decide_plain()
        if end < 0:
            if len(stripped) > len(_OPEN) + _MAX_ID_CHARS + len(_CLOSE):
                if self._leading_only:
                    self._observe('fixed_card_id_header_too_long')
                    return self._decide_plain()
                raise FixedCardSelectionError('fixed_card_id_header_too_long')
            return ''
        card_id = stripped[len(_OPEN):end].strip()
        if not is_fixed_card_id_token(card_id):
            if self._leading_only:
                self._observe('fixed_card_id_invalid')
                return self._decide_plain()
            raise FixedCardSelectionError('fixed_card_id_invalid')
        self.card_id = card_id
        self.declared = True
        self._decided = True
        self._pending = ''
        return self._body(stripped[end + len(_CLOSE):])

    def finish(self) -> str:
        if self._leading_only:
            if self._decided:
                return ''
            stripped = self._pending.lstrip()
            if self._allow_card_selection and stripped.rstrip(' \t') == _DYNAMIC_SHORTHAND:
                # EOF can terminate the negotiated standalone selection just
                # like a line break. It does not contribute any answer text.
                self.card_id, self.declared = 'NONE', True
                self._pending = ''
                self._decided = True
                return ''
            if self._allow_card_selection and stripped and (_OPEN.startswith(stripped) or stripped.startswith(_OPEN)):
                self._observe('fixed_card_id_header_incomplete')
            return self._decide_plain()
        if not self._strict:
            # A short undecidable prefix may be literal code/prose. Preserve
            # it as the section parser does; a recognizable metadata prefix
            # or an unclosed ID remains hidden from the reading surface.
            literal = (
                self._pending
                if not self._inside_header and len(self._pending) <= len('<FIXED') else ''
            )
            if self._inside_header or self._pending:
                self._observe('fixed_card_id_header_incomplete')
            # Partial internal metadata is not readable answer text. Only
            # the tiny possible marker prefix can be pending outside a header.
            self._pending = ''
            return literal
        body = ''
        if not self._decided:
            stripped = self._pending.lstrip()
            if stripped and (_OPEN.startswith(stripped) or stripped.startswith(_OPEN)):
                raise FixedCardSelectionError('fixed_card_id_header_incomplete')
            body = self._decide_plain()
        # A possible tag prefix is withheld until the next fragment. At the
        # protocol terminator it is ordinary body text unless a complete
        # duplicate marker was observed above.
        tail, self._tail = self._tail, ''
        return body + tail

    def _observe(self, code: str) -> None:
        if not self.observation_code:
            self.observation_code = code

    def _advisory_feed(self, fragment: str) -> str:
        """Strip legacy selection metadata without authorizing or gating prose.

        Retain at most one bounded ID or a possible tag prefix between chunks.
        An unclosed/oversize header recovers at the next section tag, so an
        invalid ID cannot swallow an otherwise readable streamed answer.
        """

        scan = self._pending + fragment
        self._pending = ''
        body: list[str] = []
        while scan:
            if self._inside_header:
                end = scan.find('<')
                if end < 0:
                    if len(self._tail) + len(scan) <= _MAX_ID_CHARS:
                        self._tail += scan
                    else:
                        self._observe('fixed_card_id_header_too_long')
                        self._tail = ''
                    break
                value, scan = scan[:end], scan[end:]
                if len(self._tail) + len(value) <= _MAX_ID_CHARS:
                    self._tail += value
                else:
                    self._observe('fixed_card_id_header_too_long')
                    self._tail = ''
                if _CLOSE.startswith(scan) and scan != _CLOSE:
                    self._pending = scan
                    break
                if scan.startswith(_CLOSE):
                    card_id = self._tail.strip()
                    if (not card_id or any(character.isspace() or character in '<>' for character in card_id)):
                        self._observe('fixed_card_id_invalid')
                    elif not self.declared and not self.observation_code:
                        self.card_id, self.declared = card_id, True
                    scan = scan[len(_CLOSE):]
                else:
                    self._observe('fixed_card_id_header_incomplete')
                self._inside_header = False
                self._tail = ''
                continue
            start = scan.find('<')
            if start < 0:
                body.append(scan)
                break
            body.append(scan[:start])
            scan = scan[start:]
            if scan.startswith(_OPEN):
                if self.declared:
                    self._observe('fixed_card_id_duplicate')
                self._inside_header = True
                scan = scan[len(_OPEN):]
            elif scan.startswith(_CLOSE):
                self._observe('fixed_card_id_invalid')
                scan = scan[len(_CLOSE):]
            elif any(marker.startswith(scan) for marker in (_OPEN, _CLOSE)):
                self._pending = scan
                break
            else:
                body.append('<')
                scan = scan[1:]
        return ''.join(body)

    def _decide_plain(self) -> str:
        body = self._pending
        self._pending = ''
        self._decided = True
        return self._body(body)

    def _body(self, fragment: str) -> str:
        if self._leading_only:
            # After the one documented leading field, marker-looking text
            # belongs to the answer, including markup examples.
            return fragment
        scan = self._tail + fragment
        if _OPEN in scan:
            raise FixedCardSelectionError('fixed_card_id_duplicate')
        # Do not publish the first bytes of a split duplicate marker. A full
        # body fragment otherwise passes through immediately, preserving the
        # first visible DeepSeek character and keeping memory bounded.
        held = max(
            (size for size in range(1, min(len(scan), len(_OPEN) - 1) + 1)
             if scan.endswith(_OPEN[:size])),
            default=0,
        )
        self._tail = scan[-held:] if held else ''
        return scan[:-held] if held else scan
