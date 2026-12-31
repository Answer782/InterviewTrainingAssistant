"""Manifest-owned project identities; no company-specific routing branches.

The release catalog declares which missing manifests must fail closed.
Adding a company changes configuration and its pack, never this module.
Legacy manifests are readable during isolated migration, but cannot pass
the v1.4 publication completeness check without explicit topic declarations.
"""
from __future__ import annotations

import json
import os
import re
import stat
import sys
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from ..paths import RuntimePaths
    from .fact_review import FactReview

from ..domain import ResumeProjectTopic
from ..paths import MAX_REGISTERED_PROJECTS, is_portable_project_id
from .material_import_cache import MAX_COPY_BYTES, MAX_COPY_ENTRIES


class PackRegistryError(ValueError):
    pass


# Only an explicit job target is evidence of another employer. Bare industry
# descriptions and references to earlier work must remain ordinary questions.
_EMPLOYER_TARGET = re.compile(
    r"(?:选择|应聘|加入|投递|面试)了?(?:来|去|在)?[“「]?"
    r"([\w()（）·&.-]{1,64}公司)[”」]?"
    r"(?=[\w()（）·&.-]{0,32}(?:岗位|职位|工程师|职务))"
)
_GENERIC_EMPLOYER = re.compile(
    r"(?:(?:(?:我|你|咱|他|她)们?|贵|本|该|这|那|哪|前|原|上|之前|以前|现在|当前|曾经|当时)"
    r"(?:的|一|个|家|任|所在|就职|实习|工作|面试|那|这)*"
    r"|(?:一家|这家|那家|这种|这类|某家)\w*"
    r"|大|小|中小|大型|上市|创业|初创|外资|民营|互联网|软件|硬件|芯片|半导体|金融|制造|咨询|医药)公司"
)
_EMPLOYER_SUFFIX = re.compile(r"(?:(?:股份)?有限(?:责任)?)?公司$")


def manifest_employer_names(manifest: dict[str, object]) -> frozenset[str]:
    """Use only the employer and reviewed abbreviations of this strict pack."""
    routing = manifest.get("routing")
    company = manifest.get("company")
    if (not isinstance(company, str) or not company.strip() or not isinstance(routing, dict)
            or str(routing.get("runtime_isolation", "")).strip().lower() != "strict"):
        return frozenset()
    name = "".join(company.casefold().split()).replace("（", "(").replace("）", ")")
    stem = _EMPLOYER_SUFFIX.sub("", name)
    names = {name, stem}
    retrieval = manifest.get("retrieval")
    anchors = retrieval.get("topic_anchors") if isinstance(retrieval, dict) else None
    if isinstance(anchors, list):
        names.update(term for anchor in anchors if isinstance(anchor, str)
                     and len(term := anchor.strip().casefold()) >= 2 and term in stem)
    return frozenset(names)


def targets_other_employer(question: str, names: frozenset[str]) -> bool:
    if not names or "公" not in question:
        return False
    text = "".join(question.casefold().split()).replace("（", "(").replace("）", ")")
    for match in _EMPLOYER_TARGET.finditer(text):
        target = match[1]
        if _GENERIC_EMPLOYER.fullmatch(target):
            continue
        if target not in names and _EMPLOYER_SUFFIX.sub("", target) not in names:
            return True
    return False


class ForeignSemanticIndex(PackRegistryError, RuntimeError):
    """One actual foreign metadata result, with no question or source text."""

    def __init__(self, project_id, name):
        super().__init__('资料包隔离校验失败：语义索引所属项目不一致。')
        self.project_id = project_id if isinstance(project_id, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,128}', project_id) else ''
        self.index_name = name if name == 'semantic_index.npz' else ''


def manifest_long_candidate_ids(manifest, *, known_ids=None):
    """Parse one pack's declarations without coercion or compatibility conflicts.

    Missing declarations remain readable during the staged legacy migration.
    The answer-library activation boundary additionally verifies ID ownership.
    """
    routing = manifest.get('routing', {})
    if not isinstance(routing, dict):
        raise PackRegistryError('Long-card routing must be an object')
    declarations = [owner['fixed_long_candidate_ids'] for owner in (routing, manifest)
                    if 'fixed_long_candidate_ids' in owner]
    for values in declarations:
        if (not isinstance(values, list) or len(values) > 4096
                or any(not isinstance(v, str) or not v or v != v.strip() for v in values)):
            raise PackRegistryError('Invalid long-card declaration')
        if known_ids is not None and any(v not in known_ids for v in values):
            raise PackRegistryError('Long-card ID does not belong to current answer library')
    if len(declarations) == 2 and set(declarations[0]) != set(declarations[1]):
        raise PackRegistryError('Conflicting long-card declarations')
    return tuple(dict.fromkeys(declarations[0])) if declarations else ()


def _read_json(path: Path, limit=1024 * 1024):
    for part in (path, *path.parents):
        info = part.lstat()
        if part.is_symlink() or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400):
            raise PackRegistryError('Registry/manifest reparse path is not allowed')
    with path.open('rb') as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise PackRegistryError('Registry/manifest exceeds bounded size')
    value = json.loads(raw.decode('utf-8-sig'))
    if not isinstance(value, dict):
        raise PackRegistryError('Registry/manifest must be an object')
    return value, sha256(raw).hexdigest()


def bundled_catalog_path():
    frozen = getattr(sys, '_MEIPASS', None)
    if frozen:
        root = Path(frozen)
        catalog = root / 'config' / 'project_registry.json'
        return catalog if catalog.is_file() else root / '_internal' / 'config' / 'project_registry.json'
    package = Path(__file__).resolve().parents[1]
    catalog = package / '_bundled' / 'project_registry.json'
    # Hatch packages the original catalog bytes. A checkout has only the
    # repository copy, while a normal installation must have its own resource.
    if catalog.exists() or catalog.is_symlink() or package.parent.name != 'src':
        return catalog
    return package.parents[1] / 'config' / 'project_registry.json'


def catalog_project_ids(value):
    ids = value.get('formal_projects')
    if (value.get('schema_version') != 1 or not isinstance(ids, list) or len(ids) > MAX_REGISTERED_PROJECTS
            or any(not is_portable_project_id(v) for v in ids)
            or len(ids) != len({v.casefold() for v in ids})):
        raise PackRegistryError('Invalid release project registry')
    return frozenset(ids)


def formal_project_ids(catalog_path=None, *, expected_sha256: str | None = None):
    """Validate the optional identity against the same bytes used for admission."""
    try:
        value, digest = _read_json(Path(catalog_path) if catalog_path is not None else bundled_catalog_path(), 128 * 1024)
        project_ids = catalog_project_ids(value)
    except (OSError, ValueError, UnicodeError) as exc:
        raise PackRegistryError('正式资料包注册表缺失或无效，不能降级为共享资料。') from exc
    if expected_sha256 is not None and digest != expected_sha256:
        raise PackRegistryError('正式资料包注册表摘要不匹配，拒绝使用变更后的目录。')
    return project_ids


def manifest_topics(manifest, *, require_complete=False):
    scope = manifest.get('project_scope', {})
    if not isinstance(scope, dict):
        raise PackRegistryError('Invalid project scope')
    ids = scope.get('allowed_resume_projects', [])
    labels = manifest.get('resume_project_labels', scope.get('resume_project_labels', {}))
    if not isinstance(ids, list) or not isinstance(labels, dict) or len(ids) > 32:
        raise PackRegistryError('Invalid project topic declarations')
    if any(not isinstance(v, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', v) for v in ids) or len(ids) != len(set(ids)):
        raise PackRegistryError('Duplicate/invalid resume topic identity')
    if require_complete and (not ids or any(not isinstance(labels.get(v), str) or not labels[v].strip() for v in ids)):
        raise PackRegistryError('正式候选资料包缺少完整主题和中文标签声明。')
    return tuple(
        ResumeProjectTopic(topic_id, (str(labels.get(topic_id, "")).strip() or topic_id)[:128])
        for topic_id in ids
    )


def require_strict_pack_routing(manifest: dict) -> None:
    """Enforce the same routing boundary for runtime and portable archives."""
    routing = manifest.get('routing')
    if (not isinstance(routing, dict) or routing.get('runtime_isolation') != 'strict'
            or routing.get('include_shared_evidence') is not False):
        raise PackRegistryError('正式项目必须严格隔离并禁止 shared 证据。')


def requires_top_level_index_digest(manifest: dict) -> bool:
    """Schema-7 strong identity uses the same digest at both declaration sites."""
    return (int(manifest.get("schema_version", 0) or 0) >= 7
            and manifest.get("semantic_identity_required") is True)


def scoped_pack_epoch(epoch: str, *, has_declared_asr_aliases: bool) -> str:
    # Older runtimes sent aliases in manifest insertion order. Their sessions
    # cannot claim the current deterministic provider input identity.
    if has_declared_asr_aliases:
        return sha256(f'pack-asr-alias-order-v1:{epoch}'.encode('ascii')).hexdigest()
    return epoch


def calculate_pack_epoch(
    project_id: str,
    manifest: dict[str, object],
    *,
    context_sha256: str,
    answer_library_sha256: str,
    semantic_index_sha256: str,
) -> str:
    """Calculate the stable identity of one fully verified project pack.

    ``pack_epoch`` is stored in the manifest, so the field itself must not be
    included in the input or the identity would be self-referential.  All
    other manifest declarations remain covered, including topic labels,
    routing gates, provenance hashes and dossier declarations.  The three
    effective runtime hashes are included separately so a changed file cannot
    be hidden by merely rewriting the manifest.
    """

    if not isinstance(manifest, dict):
        raise PackRegistryError("Pack manifest must be an object")
    manifest_without_epoch = {
        key: value for key, value in manifest.items() if key != "pack_epoch"
    }
    payload = {
        "project_id": str(project_id),
        "manifest": manifest_without_epoch,
        "context": str(context_sha256).strip().lower(),
        "answer": str(answer_library_sha256).strip().lower(),
        "index": str(semantic_index_sha256).strip().lower(),
    }
    return sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class PackDescriptor:
    project_id: str
    company: str
    role: str
    manifest_sha256: str
    resume_projects: tuple[ResumeProjectTopic, ...]
    schema_version: int


@dataclass(frozen=True, slots=True)
class PreparedProjectPack:
    descriptor: PackDescriptor | None
    context: object
    answer_library: object
    pack_epoch: str
    material_fingerprint: str = ''
    material_stat_fingerprint: str = ''
    manifest_epoch: str = ''
    fact_review: FactReview | None = None


class ProjectPackRegistry:
    """Prepare and validate a project pack before atomic activation.

    Strict packs never fall back to legacy or shared data. ``prepare`` returns
    a detached candidate so the controller can retain its active pack if any
    manifest, hash, library, dossier, or semantic-index check fails.
    """

    def __init__(
        self, paths: RuntimePaths, *, catalog_path: Path | None = None,
        expected_catalog_sha256: str | None = None, new_material_import: bool = False,
    ) -> None:
        self.paths = paths
        self._new_material_import = new_material_import
        self._local_versions = {}
        if expected_catalog_sha256 is not None and catalog_path is None:
            raise PackRegistryError('绑定注册表摘要时必须提供明确的目录文件。')
        self._local_catalog = catalog_path is None and getattr(paths, 'portable', False)
        if self._local_catalog:
            from .material_versions import read_local_catalog

            catalog = read_local_catalog(paths)
            self._local_versions = catalog.get('material_versions', {})
            # A first import becomes eligible only after explicit activation.
            self.formal_ids = catalog_project_ids(catalog) - {
                project for project, row in self._local_versions.items() if row['active'] is None
            }
            return
        self.formal_ids = formal_project_ids(catalog_path, expected_sha256=expected_catalog_sha256)

    def require_current(self, project_id: str) -> str:
        """Admit an exact declared current ID before reading any pack material.

        Database history and generic authoring remain readable through prepare;
        they cannot lend their identity to a current product activation.
        """
        if (not isinstance(project_id, str) or project_id in {"default", "shared"}
                or project_id not in self.formal_ids):
            raise PackRegistryError(
                '目标面试项目不在当前正式版本的项目目录中；已拒绝回退到其他项目。'
            )
        return project_id

    def prepare_current(self, project_id: str, *, check_cancelled: Callable[[], None] | None = None):
        """Keep the original strict prepare owner behind current admission.

        Preparation is normally synchronous, but the index worker may be
        cancelled while a large pack is being fingerprinted.  Carry the
        worker's callback through both sides of the generation fence so a
        cancelled scene does not wait for the entire pack hash to finish.
        """
        if check_cancelled is not None:
            check_cancelled()
        prepared = self.prepare(self.require_current(project_id), check_cancelled=check_cancelled)
        # A valid immutable directory can cease to be the selected one while
        # the library or native encoder loads. Recheck the portable pointer.
        if check_cancelled is not None:
            check_cancelled()
        if self._selection_changed(project_id):
            raise PackRegistryError("资料版本在准备期间已切换，请重新准备。")
        return prepared

    def _inspect_current_index(self, project_id, check_cancelled):
        """Read only index inputs. No live model or authorization for a scene."""
        self.require_current(project_id)
        version = self._local_version(project_id)
        source = self
        if version:
            from .material_versions import check_import_index, version_registry

            source = version_registry(self.paths, project_id, version)
            check_import_index(source.paths.project_root(project_id) / "knowledge/semantic_index.npz")
        fingerprint = source._project_material_fingerprint(project_id, check_cancelled=check_cancelled)
        if version and fingerprint != version:
            raise PackRegistryError("保存的资料包与已验证版本的文件摘要不符。")
        check_cancelled()
        pack = source._prepare_once(project_id, publication=bool(version), load_semantic_model=False)
        # The index owner rechecks this digest after reading the passage vectors.
        return replace(pack, material_fingerprint=fingerprint)

    def selection_options(self) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
        """Read chooser labels without allowing a bad manifest to mask its peers."""
        options, unavailable = [], []
        for project_id in sorted(self.formal_ids):
            try:
                descriptor = self.descriptor(project_id)
            except (OSError, ValueError, RecursionError):
                descriptor = None
            if descriptor is None:
                unavailable.append(project_id)
                continue
            label = " · ".join(filter(None, (descriptor.company, descriptor.role)))
            options.append((project_id, label or project_id))
        return tuple(options), tuple(unavailable)

    def _local_version(self, project_id: str) -> str:
        value = self._local_versions.get(project_id, {}).get('active')
        return value if value not in (None, 'base') else ''

    def is_strict(self, project_id):
        root = self.paths.project_root(project_id)
        return project_id in self.formal_ids or (root / 'knowledge' / 'context_manifest.json').is_file()

    def descriptor(self, project_id, *, publication=False):
        version = self._local_version(project_id)
        if version:
            from .material_versions import version_registry

            return version_registry(self.paths, project_id, version).descriptor(project_id, publication=publication)
        descriptor, _manifest = self._read_descriptor(project_id, publication=publication)
        return descriptor

    def _read_descriptor(self, project_id, *, publication=False):
        """Bind the descriptor and each strict runtime reader to one decode."""
        path = self.paths.project_root(project_id) / 'knowledge' / 'context_manifest.json'
        if not publication and not path.exists() and not self.is_strict(project_id):
            return None, None
        try:
            data, digest = _read_json(path)
            if data.get('project_id') != project_id:
                raise PackRegistryError('资料包清单属于其他项目，拒绝激活。')
            require_strict_pack_routing(data)
            topics = manifest_topics(data, require_complete=publication)
            company, role = data.get('company', ''), data.get('role', '')
            if not isinstance(company, str) or not isinstance(role, str):
                raise PackRegistryError('项目清单的公司和岗位必须为文本。')
            company, role = company.strip(), role.strip()
            if publication and (not company or not role or data.get('semantic_identity_required') is not True):
                raise PackRegistryError('正式候选清单缺少岗位身份或强语义索引绑定。')
            return PackDescriptor(project_id, company, role, digest, topics, int(data.get('schema_version', 0))), data
        except PackRegistryError:
            raise
        except FileNotFoundError as exc:
            raise PackRegistryError('资料包缺少 knowledge/context_manifest.json。') from exc
        except (OSError, UnicodeError, ValueError, TypeError, OverflowError, RecursionError) as exc:
            raise PackRegistryError(f'项目 {project_id} 注册验证失败：{type(exc).__name__}') from exc

    def prepare(
        self, project_id, *, publication=False,
        check_cancelled: Callable[[], None] | None = None,
    ):
        """Return one immutable, fully verified pack generation.

        A pack is made from several separately-authored files.  Checking each
        hash is necessary but is not sufficient when a pack publisher swaps
        files while this method is reading them: without a generation fence a
        manifest from generation A could be paired with a library or context
        from generation B.  Take a bounded whole-pack fingerprint before and
        after every validation attempt, and freeze the validated in-memory
        answer library before accepting the result.  An unstable pack is never
        activated as a plausible mixed generation.
        """
        version = self._local_version(project_id)
        if version:
            from .material_versions import prepare_version

            return prepare_version(self.paths, project_id, version, check_cancelled=check_cancelled)
        for _attempt in range(3):
            if check_cancelled is not None:
                check_cancelled()
            before = self._project_material_fingerprint(project_id, check_cancelled=check_cancelled)
            prepared = self._prepare_once(
                project_id, publication=publication, check_cancelled=check_cancelled,
            )
            # ``AnswerLibrary`` normally follows authoring-file mtime changes.
            # The active session instead owns the exact entries/manifest it
            # passed validation, so later replacement cannot change a live
            # request behind its pack_epoch.
            freeze = getattr(prepared.answer_library, 'freeze_snapshot', None)
            if callable(freeze):
                freeze()
            if check_cancelled is not None:
                check_cancelled()
            after = self._project_material_fingerprint(project_id, check_cancelled=check_cancelled)
            if before == after:
                if isinstance(prepared, PreparedProjectPack):
                    bind_generation = getattr(prepared.answer_library, 'bind_pack_generation', None)
                    if callable(bind_generation):
                        bind_generation(prepared.pack_epoch, material_fingerprint=after)
                    return replace(
                        prepared,
                        material_fingerprint=after,
                        material_stat_fingerprint=(
                            self._project_material_metadata_fingerprint(project_id)
                        ),
                    )
                return prepared
        raise PackRegistryError('资料包在验证期间发生变化，拒绝混合不同版本并激活。')

    def has_material_change(self, project_id: str, prepared: PreparedProjectPack) -> bool:
        """Detect any on-disk change without mutating a validated generation.

        A caller runs this away from the UI/SSE path.  A changed fingerprint is
        only a signal to call ``prepare`` again; it never authorizes reading a
        partially published pack into a live request.
        """
        return self.material_fingerprint_changed(project_id, prepared.material_fingerprint)

    def material_fingerprint_changed(
        self, project_id: str, fingerprint: str, *, check_cancelled: Callable[[], None] | None = None,
    ) -> bool:
        """Compare the full content without retaining a loaded pack between index jobs."""
        if not fingerprint:
            return True
        version = self._local_version(project_id)
        source = self
        if version:
            from .material_versions import version_registry

            source = version_registry(self.paths, project_id, version)
        if source._project_material_fingerprint(project_id, check_cancelled=check_cancelled) != fingerprint:
            return True
        return self._selection_changed(project_id)

    def _selection_changed(self, project_id: str) -> bool:
        if not self._local_catalog:
            return False
        version = self._local_version(project_id)
        # The active pointer can move while hashing an immutable version or
        # the bundled base. Staging alone leaves the active identity unchanged.
        from .material_versions import read_local_catalog

        current = read_local_catalog(self.paths)
        active = current.get('material_versions', {}).get(project_id, {}).get('active', 'base')
        return (active != (version or 'base')
                or (project_id in self.formal_ids) != (project_id in current['formal_projects']))

    @staticmethod
    def _project_material_files(root: Path) -> list[tuple[Path, os.stat_result]]:
        """List owned files within the same size limits as project import."""
        reparse_flag = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)
        root_info = root.lstat()
        if stat.S_ISLNK(root_info.st_mode) or getattr(root_info, 'st_file_attributes', 0) & reparse_flag:
            raise PackRegistryError('项目资料包根目录不允许通过符号链接或联接读取。')
        pending = [root]
        entries = 0
        size = 0
        files = []
        while pending:
            with os.scandir(pending.pop()) as children:
                for child in children:
                    entries += 1
                    if entries > MAX_COPY_ENTRIES:
                        raise PackRegistryError('资料包超过 4096 个文件或目录。')
                    path = Path(child.path)
                    info = path.lstat()
                    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & reparse_flag:
                        raise PackRegistryError('项目资料包不允许包含符号链接或联接。')
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(path)
                    elif stat.S_ISREG(info.st_mode):
                        size += info.st_size
                        if size > MAX_COPY_BYTES:
                            raise PackRegistryError('资料包超过 512 MiB。')
                        files.append((path, info))
        return sorted(files, key=lambda item: item[0].as_posix())

    def _project_material_metadata_fingerprint(self, project_id: str) -> str:
        """Cheap change hint; a later full-content check remains authoritative.

        This scans names and file metadata, including replacement identities.
        It is only used between periodic full hashes while a DeepSeek stream
        is live. Every new physical request still crosses the full-content
        ``has_material_change`` boundary.
        """

        root = self.paths.project_root(project_id)
        try:
            digest = sha256()
            for path, info in self._project_material_files(root):
                relative = path.relative_to(root).as_posix().encode('utf-8')
                metadata = (
                    int(info.st_size), int(info.st_mtime_ns),
                    int(info.st_ctime_ns), int(info.st_ino), int(info.st_dev),
                )
                digest.update(len(relative).to_bytes(4, 'big'))
                digest.update(relative)
                digest.update(repr(metadata).encode('ascii'))
            return digest.hexdigest()
        except PackRegistryError:
            raise
        except OSError as exc:
            raise PackRegistryError('项目资料包在读取时不可用，拒绝激活。') from exc

    def _project_material_fingerprint(
        self, project_id: str, *, file_digests: dict[str, str] | None = None,
        check_cancelled: Callable[[], None] | None = None,
    ) -> str:
        """Fingerprint every regular file owned by one project pack.

        This is deliberately broader than the current manifest declarations:
        a newly introduced dependency cannot silently evade the consistency
        fence.  Reparse points fail closed so an external directory cannot be
        substituted between the two observations.
        """
        root = self.paths.project_root(project_id)
        try:
            digest = sha256()
            remaining = MAX_COPY_BYTES
            for path, _ in self._project_material_files(root):
                relative = path.relative_to(root).as_posix().encode('utf-8')
                file_hash = sha256()
                with path.open('rb') as handle:
                    # A file can grow after enumeration, so also bound bytes actually read.
                    while block := handle.read(min(1024 * 1024, remaining + 1)):
                        if check_cancelled is not None:
                            check_cancelled()
                        remaining -= len(block)
                        if remaining < 0:
                            raise PackRegistryError('资料包超过 512 MiB。')
                        file_hash.update(block)
                digest.update(len(relative).to_bytes(4, 'big'))
                digest.update(relative)
                digest.update(file_hash.digest())
                if file_digests is not None:
                    file_digests[relative.decode('utf-8')] = file_hash.hexdigest()
            return digest.hexdigest()
        except (PackRegistryError, InterruptedError):
            raise
        except OSError as exc:
            raise PackRegistryError('项目资料包在读取时不可用，拒绝激活。') from exc

    def verify_archive_material(
        self, project_id: str, *, publication: bool, expected_fingerprint: str = '',
        capture_digests: bool = False,
        check_cancelled: Callable[[], None] | None = None,
    ) -> dict[str, str]:
        """Verify the selected source or private restore tree without ONNX assets."""
        from .material_versions import check_declared_source_material, check_import_index
        from .personal_materials import parse_self_check

        root = self.paths.project_root(project_id)
        if capture_digests:
            before = self._project_material_fingerprint(project_id, check_cancelled=check_cancelled)
        else:
            self._project_material_files(root)
            before = ''
        if expected_fingerprint and before != expected_fingerprint:
            raise PackRegistryError('保存的资料包与已验证版本的文件摘要不符。')
        if check_cancelled is not None:
            check_cancelled()
        check_import_index(root / 'knowledge/semantic_index.npz')
        pack = self._prepare_once(project_id, publication=publication, load_semantic_model=False)
        if not pack.manifest_epoch:
            raise PackRegistryError('已声明资料身份的备份缺少有效 pack_epoch。')
        if publication:
            parse_self_check(pack.answer_library._manifest_data().get('self_check', []))
        else:
            check_declared_source_material(root, project_id, pack.answer_library._manifest_data(), pack.answer_library)
        file_digests: dict[str, str] = {}
        if capture_digests and self._project_material_fingerprint(
                project_id, file_digests=file_digests, check_cancelled=check_cancelled) != before:
            raise PackRegistryError('资料包在备份验证期间发生变化，请重新预览。')
        return file_digests

    def _prepare_once(
        self, project_id, *, publication=False, load_semantic_model=True,
        check_cancelled: Callable[[], None] | None = None,
    ):
        """Read and verify once; caller supplies the generation fence."""
        if check_cancelled is not None:
            check_cancelled()
        from .answer_library import AnswerLibrary
        from .context_pack import ContextPackIsolationError, load_context_pack

        descriptor, manifest = self._read_descriptor(project_id, publication=publication)
        if check_cancelled is not None:
            check_cancelled()
        strict = descriptor is not None
        model_relative = Path('semantic/bge-small-zh-v1.5/onnx/model.onnx')
        model_path = self.paths.models / model_relative
        bundled = getattr(sys, '_MEIPASS', None)
        if bundled and not model_path.is_file():
            packaged_model = Path(bundled) / model_relative
            if packaged_model.is_file():
                model_path = packaged_model
        library = AnswerLibrary(self.paths.project_answer_library_file(project_id),
                                semantic_index_path=self.paths.project_root(project_id) / 'knowledge' / 'semantic_index.npz',
                                semantic_model_path=model_path,
                                manifest_snapshot=manifest,
                                pack_epoch=str((manifest or {}).get('pack_epoch', '')))
        try:
            identity = library.require_project_isolation(project_id, strict_required=strict)
        except PackRegistryError:
            raise
        except RuntimeError as exc:
            # The library rejects invalid physical identities with RuntimeError.
            # Activation/handoff owners consume the registry's declared error;
            # retain the original validation reason/cause rather than leaking a
            # different type past their failure-state and no-dispatch boundary.
            raise PackRegistryError(str(exc)) from exc
        try:
            context = load_context_pack(self.paths, project_id, manifest_snapshot=manifest,
                                        enforce_section_length=self._new_material_import)
        except ContextPackIsolationError as exc:
            # Keep context identity rejection on the same declared activation
            # boundary as library rejection. Direct loader callers retain their
            # original error; handoff keeps the exact cause and failure status.
            raise PackRegistryError(str(exc)) from exc
        if check_cancelled is not None:
            check_cancelled()
        if strict and context is None:
            raise PackRegistryError('正式项目缺少资料正文 knowledge/interview_context.md。')
        if publication or strict:
            library._require_semantic_identity(project_id, library._manifest_data(), identity)
            if load_semantic_model:
                if not model_path.is_file():
                    raise PackRegistryError(
                        f'缺少本地语义模型。请将与资料包索引匹配的模型放到 models/{model_relative.as_posix()}，'
                        '并将同版本 tokenizer.json 放到模型目录后重试。'
                    )
                index = library._semantic_index()
                if index is None or not index.load():
                    if index is not None and index.load_error == 'encoder_asset_mismatch':
                        raise PackRegistryError('本地 model.onnx 或 tokenizer.json 与资料包的语义索引版本不匹配。')
                    if index is not None and index.load_error == 'FileNotFoundError':
                        raise PackRegistryError('缺少本地语义模型文件，请核对 model.onnx 与 tokenizer.json。')
                    raise PackRegistryError('无法完整加载 knowledge/semantic_index.npz，请核对索引与本地模型。')
            else:
                from .semantic_index import read_semantic_rows, semantic_encoder_options

                _, _, _, metadata = read_semantic_rows(library.semantic_index_path)
                semantic_encoder_options(metadata)
        manifest_data = manifest or {}
        if check_cancelled is not None:
            check_cancelled()
        fact_review = None
        if publication:
            from .material_versions import check_declared_source_material

            declared_epoch = str(manifest_data.get('pack_epoch', '')).strip().lower()
            declared_index = str(manifest_data.get('semantic_index_sha256', '')).strip().lower()
            if not re.fullmatch(r'[0-9a-f]{64}', declared_epoch):
                raise PackRegistryError('正式候选清单缺少有效 pack_epoch。')
            if not re.fullmatch(r'[0-9a-f]{64}', declared_index):
                raise PackRegistryError('正式候选清单缺少顶层语义索引哈希。')
            fact_review = check_declared_source_material(
                self.paths.project_root(project_id), project_id, manifest_data, library,
                require_archive_paths=self._new_material_import,
            )
        declared_epoch = str(manifest_data.get('pack_epoch', '')).strip().lower()
        if declared_epoch:
            expected_epoch = calculate_pack_epoch(
                project_id,
                manifest_data,
                context_sha256=context.sha256 if context else '',
                answer_library_sha256=str(identity.get('answer_library_sha256', '')),
                semantic_index_sha256=str(identity.get('semantic_index_sha256', '')),
            )
            if declared_epoch != expected_epoch:
                raise PackRegistryError('正式资料包 pack_epoch 与当前内容身份不一致，拒绝激活。')
            epoch = declared_epoch
        else:
            # Legacy packs remain loadable until the candidate is promoted;
            # their old epoch algorithm is intentionally preserved.
            epoch = sha256(json.dumps({'project_id': project_id,
                                     'manifest': descriptor.manifest_sha256 if descriptor else '',
                                     'context': context.sha256 if context else '',
                                     'answer': identity.get('answer_library_sha256', ''),
                                     'index': identity.get('semantic_index_sha256', '')}, sort_keys=True).encode()).hexdigest()
        if descriptor is None:
            epoch = context.sha256 if context else ''
        if context is not None:
            epoch = scoped_pack_epoch(epoch, has_declared_asr_aliases=bool(declared_epoch and context.asr_aliases))
            context = replace(context, pack_epoch=epoch)
        bind_generation = getattr(library, 'bind_pack_generation', None)
        if callable(bind_generation):
            bind_generation(epoch)
        return PreparedProjectPack(descriptor, context, library, epoch, manifest_epoch=declared_epoch,
                                   fact_review=fact_review)
