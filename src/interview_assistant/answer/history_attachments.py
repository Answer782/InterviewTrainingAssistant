"""Ephemeral, provenance-bound projection; never parses attachments from ASR."""
from dataclasses import dataclass
from hashlib import sha256


def text_hash(text):
    return sha256(text.encode('utf-8')).hexdigest()


@dataclass(frozen=True)
class AttachmentSpan:
    project_id: str
    pack_epoch: str
    topic_id: str
    start: int
    end: int
    digest: str


def register_material(records, message, material, project_id, pack_epoch, topic_id):
    # Only a caller's explicit dossier parameter creates provenance. Ambiguous
    # occurrences (including a copy in raw ASR/hints) remain byte-for-byte.
    if not all((project_id, pack_epoch, topic_id)) or not material.strip() or message.count(material) != 1:
        return
    start = message.index(material)
    records[text_hash(message)] = AttachmentSpan(project_id, pack_epoch, topic_id,
                                                start, start + len(material), text_hash(material))
    while len(records) > 16:
        records.pop(next(iter(records)))


def project_messages(messages, records, project_id, pack_epoch):
    result = [dict(item) for item in messages]
    seen = set()
    for item in reversed(result):
        if item.get('role') != 'user':
            continue
        body = item.get('content', '')
        span = records.get(text_hash(body))
        if (span is None or (span.project_id, span.pack_epoch) != (project_id, pack_epoch)
                or not 0 <= span.start < span.end <= len(body)
                or text_hash(body[span.start:span.end]) != span.digest):
            continue
        key = (span.project_id, span.pack_epoch, span.topic_id, span.digest)
        if key in seen:
            reference = f'（本段历史资料附件已去重；同包同项目完整原文见后续消息。SHA-256：{span.digest}）'
            item['content'] = body[:span.start] + reference + body[span.end:]
        seen.add(key)
    return result
