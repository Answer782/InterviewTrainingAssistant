"""Own the optional Qwen retrieval component inside this app's model directory."""

import os
import shutil
from contextlib import contextmanager
from hashlib import sha256
from io import BufferedReader, RawIOBase
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ..paths import _is_reparse_path

QWEN_DIRECTORY = Path("semantic/qwen3-embedding-4b-q4")
QWEN_WEIGHTS = "Qwen3-Embedding-4B-Q4_K_M.gguf"
QWEN_WEIGHTS_SHA256 = "2b0cf8f17b4c723c27303015383c27ec4bf2d8314bb677d05e920dd70bb0f16b"
QWEN_WEIGHTS_BYTES = 2_496_703_776
QWEN_RUNTIME_FILES = tuple(sorted((
    "ggml-base.dll", "ggml-vulkan.dll", "ggml.dll", "libomp.dll", "LICENSE-LLVM-OpenMP",
    "llama-common.dll", "llama-server-impl.dll", "llama-server.exe", "llama.dll", "mtmd.dll",
    *(f"ggml-cpu-{arch}.dll" for arch in (
        "alderlake", "cannonlake", "cascadelake", "cooperlake", "haswell", "icelake", "ivybridge",
        "piledriver", "sandybridge", "sapphirerapids", "skylakex", "sse42", "x64", "zen4",
    )),
)))
QWEN_RUNTIME_SHA256 = "066f03a71a86f41d276308b764a0650822b0b21cf53530c49d1409a2b0694765"
QWEN_RUNTIME_BYTES = 93_212_445
QWEN_NOTICES = ("LICENSE-llama.cpp.txt", "LICENSE-Qwen3-Embedding.txt")
QWEN_RELEASE_PART_BYTES = 1_500_000_000
_BLOCK_BYTES = 8 * 1024 * 1024


class QwenInstallError(ValueError):
    """An installation error safe to display in the settings dialog."""


def _copy_digest(source, target=None, *, cancelled=lambda: False):
    digest = sha256()
    while block := source.read(_BLOCK_BYTES):
        if cancelled():
            raise QwenInstallError("4B 安装已取消。")
        digest.update(block)
        if target is not None:
            target.write(block)
    return digest.hexdigest()


def _runtime_entry(name, size, digest):
    return f"{name}\0{size}\0{digest}\n".encode()


class _ReleaseParts(RawIOBase):
    """Let ZipFile seek across the two GitHub assets without a joined disk copy."""

    def __init__(self, first, second, total):
        self._parts = (first, second)
        self._total = total
        self._position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._position

    def seek(self, offset, whence=0):
        position = (0, self._position, self._total)[whence] + offset
        if position < 0:
            raise OSError("Negative archive position")
        self._position = position
        return position

    def readinto(self, buffer):
        if self._position >= self._total:
            return 0
        second = self._position >= QWEN_RELEASE_PART_BYTES
        beginning = QWEN_RELEASE_PART_BYTES if second else 0
        end = self._total if second else QWEN_RELEASE_PART_BYTES
        file = self._parts[second]
        file.seek(self._position - beginning)
        count = file.readinto(memoryview(buffer)[:end - self._position])
        self._position += count
        return count


@contextmanager
def _component_archive(archive):
    if not archive.name.lower().endswith(".zip.part1"):
        with ZipFile(archive) as source:
            yield source
        return
    second = archive.with_suffix(".part2")
    if archive.stat().st_size != QWEN_RELEASE_PART_BYTES or not second.is_file():
        raise QwenInstallError("请把 4B 安装包的第 1 片和第 2 片放在同一目录。")
    tail = second.stat().st_size
    if not 0 < tail < QWEN_RELEASE_PART_BYTES:
        raise QwenInstallError("4B 安装包的第 2 片大小无效。")
    with archive.open("rb") as first, second.open("rb") as last:
        with BufferedReader(_ReleaseParts(first, last, QWEN_RELEASE_PART_BYTES + tail)) as stream:
            with ZipFile(stream) as source:
                yield source


def qwen_component(models: Path) -> Path:
    return models / QWEN_DIRECTORY


def check_component_path(path: Path) -> None:
    path = path.absolute()
    for component in (path, *path.parents):
        if os.path.lexists(component) and _is_reparse_path(component):
            raise QwenInstallError("4B 的模型目录不能通过链接或重解析目录访问。")


def qwen_runtime(models: Path) -> tuple[Path, Path] | None:
    root = qwen_component(models)
    weights = root / QWEN_WEIGHTS
    server = root / "runtime" / "llama-server.exe"
    if weights.is_file() and server.is_file():
        check_component_path(weights)
        check_component_path(server)
        return weights, server
    return None


def verify_qwen_runtime(root: Path, *, cancelled=lambda: False) -> None:
    names = {item.name for item in root.iterdir()}
    if names != set(QWEN_RUNTIME_FILES):
        raise QwenInstallError("4B 运行组件不完整。")
    digest = sha256()
    for name in QWEN_RUNTIME_FILES:
        path = root / name
        check_component_path(path)
        with path.open("rb") as stream:
            digest.update(_runtime_entry(name, path.stat().st_size, _copy_digest(stream, cancelled=cancelled)))
    if digest.hexdigest() != QWEN_RUNTIME_SHA256:
        raise QwenInstallError("4B 运行组件校验失败。")


def install_qwen_component(archive: Path, models: Path, *, cancelled) -> None:
    """Verify and extract a pinned offline component, then publish it in one rename."""
    component = qwen_component(models)
    check_component_path(component)
    if component.exists():
        raise QwenInstallError("已有 4B 组件。请先删除后再安装。")
    component.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(component.parent).free < QWEN_WEIGHTS_BYTES + QWEN_RUNTIME_BYTES + 1024 * 1024:
        raise QwenInstallError("磁盘剩余空间不足，无法安装 4B。")
    expected = {QWEN_WEIGHTS, *QWEN_NOTICES, *(f"runtime/{name}" for name in QWEN_RUNTIME_FILES)}
    with _component_archive(archive) as source, TemporaryDirectory(
        prefix=".qwen-install-", dir=component.parent,
    ) as temporary:
        members = source.infolist()
        entries = {entry.filename: entry for entry in members}
        if (len(entries) != len(members) or set(entries) != expected
                or entries[QWEN_WEIGHTS].file_size != QWEN_WEIGHTS_BYTES
                or sum(entries[f"runtime/{name}"].file_size for name in QWEN_RUNTIME_FILES) != QWEN_RUNTIME_BYTES
                or any(entries[name].file_size > 100_000 for name in QWEN_NOTICES)):
            raise QwenInstallError("这份 ZIP 与当前版本的 4B 安装包不匹配。")
        stage = Path(temporary) / "component"
        (stage / "runtime").mkdir(parents=True)
        runtime_digest = sha256()
        for name in (QWEN_WEIGHTS, *QWEN_NOTICES, *(f"runtime/{name}" for name in QWEN_RUNTIME_FILES)):
            entry = entries[name]
            with source.open(entry) as original, (stage / name).open("xb") as target:
                digest = _copy_digest(original, target, cancelled=cancelled)
            if name == QWEN_WEIGHTS and digest != QWEN_WEIGHTS_SHA256:
                raise QwenInstallError("4B 模型文件校验失败。")
            if name.startswith("runtime/"):
                runtime_digest.update(_runtime_entry(Path(name).name, entry.file_size, digest))
        if runtime_digest.hexdigest() != QWEN_RUNTIME_SHA256:
            raise QwenInstallError("4B 运行组件校验失败。")
        if cancelled():
            raise QwenInstallError("4B 安装已取消。")
        stage.rename(component)


def delete_qwen_component(models: Path) -> None:
    """Permanently remove the app-owned component and its derived indexes."""
    component = qwen_component(models)
    check_component_path(component)
    if component.exists():
        shutil.rmtree(component)
