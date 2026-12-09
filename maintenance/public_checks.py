"""Run the published offline smoke tests in one isolated Windows Job."""

from pathlib import Path

from .light_test_runner import run_selected

PUBLIC_TESTS = (
    "tests/test_answer_markdown.py",
    "tests/test_paths.py",
    "tests/test_portable_bundle.py",
    "tests/test_public_exports.py",
    "tests/test_simplified_question_assembler.py",
)


def main() -> int:
    result = run_selected(PUBLIC_TESTS, timeout_seconds=150, native=("gui",),
                          runs_root=Path("test-results"))
    print(result["counts"], result["run_root"])
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
