"""Prepare the GitHub downloads for a portable build with preinstalled 4B."""

import argparse
import json
import shutil
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .build_portable import ARCHIVE_NAME, NAME, ROOT
from .build_qwen_retrieval_component import digest, write_release_parts

sys.path.insert(0, str(ROOT / "src"))

from interview_assistant.knowledge.qwen_model_files import (  # noqa: E402
    QWEN_DIRECTORY,
    QWEN_NOTICES,
    QWEN_RUNTIME_FILES,
    QWEN_WEIGHTS,
    install_qwen_component,
    qwen_component,
)


def assemble(base: Path, component_archive: Path, output: Path) -> None:
    """Copy a verified public build and add only the pinned model files."""
    if output.exists():
        raise FileExistsError(output)
    base_hash = digest(base)
    if base.with_suffix(".zip.sha256").read_text(encoding="ascii").split() != [base_hash, base.name]:
        raise ValueError("The lightweight ZIP does not match its build checksum")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".portable-qwen-", dir=output.parent) as temporary:
        stage = Path(temporary)
        models = stage / "models"
        install_qwen_component(component_archive, models, cancelled=lambda: False)
        parts = stage / "release"
        parts.mkdir()
        archive = parts / ARCHIVE_NAME.replace(".zip", "-with-Qwen4B.zip")
        with ZipFile(base) as source, ZipFile(archive, "x") as target:
            names = source.namelist()
            if len(names) != len(set(names)) or f"{NAME}/{NAME}.exe" not in names:
                raise ValueError("Invalid lightweight ZIP")
            for entry in source.infolist():
                path = PurePosixPath(entry.filename)
                if (not path.parts or path.parts[0] != NAME
                        or any(part.casefold().rstrip(" .") == "user-data" for part in path.parts)
                        or ".." in path.parts or "\\" in entry.filename or entry.is_dir()):
                    raise ValueError(f"Unexpected member in lightweight package: {entry.filename}")
                member = ZipInfo(entry.filename)
                member.compress_type = ZIP_DEFLATED
                with source.open(entry) as incoming, target.open(member, "w") as outgoing:
                    shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
            model_names = (QWEN_WEIGHTS, *QWEN_NOTICES, *(f"runtime/{name}" for name in QWEN_RUNTIME_FILES))
            model_root = PurePosixPath(NAME, "user-data", "models", QWEN_DIRECTORY.as_posix())
            for name in model_names:
                target.write(qwen_component(models) / name, (model_root / name).as_posix())
        with ZipFile(archive) as readback:
            names = readback.namelist()
            if (len(names) != len(set(names)) or f"{NAME}/{NAME}.exe" not in names
                    or readback.testzip() is not None):
                raise ValueError("Enhanced ZIP verification failed")
        records = write_release_parts(archive)
        receipt = {
            "archive": archive.name,
            "archive_sha256": digest(archive),
            "archive_bytes": archive.stat().st_size,
            "lightweight_archive_sha256": base_hash,
            "github_release_assets": records,
        }
        archive.unlink()
        (parts / "portable-qwen-receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8",
        )
        parts.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--component", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    assemble(args.base, args.component, args.output)
