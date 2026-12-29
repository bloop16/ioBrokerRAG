import subprocess
import sys
from pathlib import Path

from tools.release_notes import section

SAMPLE = """# Changelog

## 0.5.0
- topics
- fixes

## 0.4.0
- adapters
"""


def test_section_of_one_version():
    assert section(SAMPLE, "0.5.0") == "- topics\n- fixes"
    assert section(SAMPLE, "0.4.0") == "- adapters"


def test_missing_version_is_empty():
    assert section(SAMPLE, "0.6.0") == ""


def test_cli_accepts_tag_and_fails_without_section(tmp_path: Path):
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(SAMPLE, encoding="utf-8")
    ok = subprocess.run([sys.executable, "tools/release_notes.py", "v0.4.0", str(changelog)], capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.strip() == "- adapters"
    missing = subprocess.run([sys.executable, "tools/release_notes.py", "0.6.0", str(changelog)], capture_output=True, text=True)
    assert missing.returncode == 1 and "0.6.0" in missing.stderr


def test_current_version_has_a_section():
    import iobroker_rag
    assert section(Path("CHANGELOG.md").read_text(encoding="utf-8"), iobroker_rag.__version__)
