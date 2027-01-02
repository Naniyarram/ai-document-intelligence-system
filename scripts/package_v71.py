"""Bundle only the source files needed on the pinned local image."""

import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]

FILES = (
    "scripts/check_intelligence.py",
    "scripts/check_user_documents.py",
    "scripts/evaluate_user_retrieval.py",
    "scripts/check_v71.py",
    "scripts/validate_v71.py",
    "src/comparison.py",
    "src/generation/evidence.py",
    "src/generation/model_pair.py",
    "src/ingestion/guarded.py",
    "src/extraction/structured.py",
    "src/providers.py",
    "src/retrieval/hybrid_retriever.py",
    "src/session_documents.py",
    "src/evaluation/scoring.py",
    "src/verification/__init__.py",
    "src/verification/claims.py",
    "src/verification/validator.py",
    "src/verification/totals.py",
)


def package(destination):
    sources = {name: ROOT / name for name in FILES}
    sources["ui/documents.py"] = ROOT / "deploy/uploads/ui/documents.py"
    sources["ui/questions.py"] = ROOT / "deploy/intelligence/questions.py"
    manifest = {}
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        for name, source in sources.items():
            data = source.read_bytes()
            manifest[name] = hashlib.sha256(data).hexdigest()
            archive.writestr("overlay/" + name, data)
        archive.write(ROOT / "scripts/validate_v71.py", "validate_v71.py")
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        archive.write(ROOT / "docs/v71.md", "README.md")


if __name__ == "__main__":
    package(sys.argv[1])
