"""Explicit same-pack complete-topic archives, never guessed from headings."""
import hashlib
import re
import stat
from pathlib import Path

from ..paths import portable_relative_path
from .material_import_cache import MATERIAL_BUCKETS, MATERIAL_LOCAL_ONLY_NAMES

MAX_TOPIC_DOSSIER_CHARACTERS = 450_000
_MAX_DOSSIER_BYTES = 1024 * 1024
_MAX_TOTAL_BYTES = 4 * _MAX_DOSSIER_BYTES


class TopicDossierCapacityError(ValueError):
    """A complete topic cannot fit the supported request material budget."""


def topic_dossier_records(manifest: dict, allowed_ids):
    """Read the exact project scope from the manifest, including legacy absence."""
    portable = int(manifest.get("schema_version", 0) or 0) >= 7
    if "topic_dossiers" not in manifest and not portable:
        return ()
    declarations = manifest.get("topic_dossiers")
    if not isinstance(declarations, dict) or set(declarations) != set(allowed_ids):
        raise ValueError('Topic dossiers must cover exactly the declared resume topics')
    project_id = manifest.get("project_id")
    archive_prefix = f"projects/{project_id}/" if isinstance(project_id, str) else ""
    records = []
    path_spellings = {}
    for topic_id, record in declarations.items():
        if not isinstance(record, dict) or not isinstance(record.get('path'), str):
            raise ValueError('Invalid topic dossier record')
        digest = record.get('sha256')
        if not isinstance(digest, str) or not re.fullmatch(r'[a-fA-F0-9]{64}', digest):
            raise ValueError('Invalid topic dossier digest')
        if portable:
            archive_path = portable_relative_path(archive_prefix + record['path'])
            relative = archive_path.relative_to(archive_prefix) if archive_prefix else archive_path
        else:
            relative = Path(record['path'])
        if relative.is_absolute() or '..' in relative.parts or relative.suffix.lower() not in {'.txt', '.md'}:
            raise ValueError('Topic dossier path must be project-relative plain text')
        if portable:
            if (len(relative.parts) < 2 or relative.parts[0] not in MATERIAL_BUCKETS
                    or relative.name.casefold() in MATERIAL_LOCAL_ONLY_NAMES
                    or any(part.startswith('.') for part in relative.parts)):
                raise ValueError('Topic dossier path is not a supported project material')
            for prefix in (relative, *relative.parents):
                name = prefix.as_posix()
                if path_spellings.setdefault(name.casefold(), name) != name:
                    raise ValueError('Topic dossier paths must have consistent casing')
        records.append((topic_id, record['path'], digest.lower()))
    return tuple(records)


def read_topic_dossiers(records, read):
    """Validate bounded dossier bytes before either admission or publication."""
    result, total = [], 0
    for topic_id, relative, digest in records:
        raw = read(relative)
        total += len(raw)
        if len(raw) > _MAX_DOSSIER_BYTES or total > _MAX_TOTAL_BYTES:
            raise ValueError('Topic dossier byte budget exceeded')
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Topic dossier source hash mismatch')
        text = raw.decode('utf-8-sig')
        if not text.strip():
            raise ValueError('Empty topic dossier')
        if len(text) > MAX_TOPIC_DOSSIER_CHARACTERS:
            raise TopicDossierCapacityError('当前项目完整档案超过安全上下文上限。')
        result.append((topic_id, text))
    return tuple(result)


def load_topic_dossiers(root: Path, records):
    if not records:
        return ()
    root_resolved = root.resolve(strict=True)

    def read(relative):
        path = root / relative
        path.resolve(strict=True).relative_to(root_resolved)
        for parent in (path, *path.parents):
            info = parent.lstat()
            if parent.is_symlink() or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400):
                raise ValueError('Topic dossier cannot use reparse paths')
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError('Topic dossier must be a single regular file')
        with path.open('rb') as stream:
            return stream.read(_MAX_DOSSIER_BYTES + 1)

    return read_topic_dossiers(records, read)
