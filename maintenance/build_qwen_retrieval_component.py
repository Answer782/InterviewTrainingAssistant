"""Build the optional offline model ZIP from the pinned Qwen and llama.cpp assets."""

import argparse
import json
import os
from hashlib import file_digest, sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from interview_assistant.knowledge.qwen_model_files import (  # noqa: E402
    QWEN_NOTICES, QWEN_RELEASE_PART_BYTES, QWEN_RUNTIME_FILES, QWEN_RUNTIME_SHA256, QWEN_WEIGHTS,
    QWEN_WEIGHTS_BYTES, QWEN_WEIGHTS_SHA256, _copy_digest, _runtime_entry,
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_release_parts(archive: Path) -> list[dict]:
    size = archive.stat().st_size
    if not QWEN_RELEASE_PART_BYTES < size < 2 * QWEN_RELEASE_PART_BYTES:
        raise ValueError("Unexpected component archive size")
    records = []
    with archive.open("rb") as source:
        for number, remaining in enumerate((QWEN_RELEASE_PART_BYTES, size - QWEN_RELEASE_PART_BYTES), 1):
            part = Path(f"{archive}.part{number}")
            with part.open("xb") as output:
                while remaining:
                    block = source.read(min(8 * 1024 * 1024, remaining))
                    if not block:
                        raise OSError("Unexpected end of component archive")
                    output.write(block)
                    remaining -= len(block)
            records.append(dict(name=part.name, bytes=part.stat().st_size, sha256=digest(part)))
    return records


def _write_verified_input(package: ZipFile, path: Path, member: str) -> tuple[int, str]:
    entry = ZipInfo.from_file(path, member)
    with path.open("rb") as source, package.open(entry, "w") as target:
        checksum = _copy_digest(source, target)
    return entry.file_size, checksum


def build(weights: Path, runtime: Path, output: Path) -> None:
    if weights.stat().st_size != QWEN_WEIGHTS_BYTES:
        raise ValueError("Qwen GGUF does not match the pinned model")
    if os.path.lexists(output):
        raise FileExistsError(f"Component output already exists: {output}")
    notices = zip(
        (ROOT / "docs/licenses/llama-cpp-MIT.txt", ROOT / "docs/licenses/qwen3-embedding-Apache-2.0.txt"),
        QWEN_NOTICES, strict=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".qwen-release-", dir=output.parent) as temporary:
        stage = Path(temporary) / "release"
        stage.mkdir()
        archive = stage / "InterviewAssistant-Qwen4B-Setup.zip"
        with ZipFile(archive, "x") as package:
            size, checksum = _write_verified_input(package, weights, QWEN_WEIGHTS)
            if (size, checksum) != (QWEN_WEIGHTS_BYTES, QWEN_WEIGHTS_SHA256):
                raise ValueError("Qwen GGUF does not match the pinned model")
            runtime_hash = sha256()
            for name in QWEN_RUNTIME_FILES:
                size, checksum = _write_verified_input(package, runtime / name, f"runtime/{name}")
                runtime_hash.update(_runtime_entry(name, size, checksum))
            if runtime_hash.hexdigest() != QWEN_RUNTIME_SHA256:
                raise ValueError("Use the pinned llama.cpp b13043 Windows Vulkan distribution")
            for path, member in notices:
                package.write(path, member)
        parts = write_release_parts(archive)
        (stage / "component-receipt.json").write_text(json.dumps({
            "archive": archive.name, "archive_bytes": archive.stat().st_size, "archive_sha256": digest(archive),
            "github_release_assets": parts,
            "model": "Qwen/Qwen3-Embedding-4B-GGUF", "weights_sha256": QWEN_WEIGHTS_SHA256,
            "model_origin": "https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF/tree/f4602530db1d980e16da9d7d3a70294cf5c190be",
            "runtime_origin": "https://github.com/ggml-org/llama.cpp/releases/tag/b13043",
            "runtime_sha256": QWEN_RUNTIME_SHA256,
        }, indent=2) + "\n", encoding="utf-8")
        # Windows publishes the complete directory without overwriting a competing output.
        if os.path.lexists(output):
            raise FileExistsError(f"Component output already exists: {output}")
        stage.rename(output)
    print(output / archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.weights, args.runtime, args.output)
