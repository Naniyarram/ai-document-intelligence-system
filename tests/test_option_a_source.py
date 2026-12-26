"""Keep the public demo files tied to the locally tested candidate."""
import hashlib
from pathlib import Path


def test_option_a_source():
    root = Path(__file__).resolve().parents[1] / "deploy" / "option-a"
    paths = [root / "Dockerfile", root / ".dockerignore"]
    paths.extend(p for p in (root / "overlay").rglob("*") if p.is_file()
                 and "__pycache__" not in p.parts)
    fingerprint = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.relative_to(root).as_posix()):
        assert not path.is_symlink()
        fingerprint.update(path.relative_to(root).as_posix().encode() + b"\0")
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    assert fingerprint.hexdigest() == "c5822f9516f0f9587f5cfbc62e77b034b923643a9c76d7713aa8c17240c03cec"
