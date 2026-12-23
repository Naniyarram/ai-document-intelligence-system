"""Only the bundled agreement can enter the public demo's index."""
from hashlib import sha256
from pathlib import Path

SAMPLE = Path(__file__).resolve().parents[1] / "data/sample_consulting_agreement.txt"
EXPECTED = "e0866afb4704c284586181d949b0abdda29249f52b42a97d27384fd528d5fc03"


def digest(data):
    return sha256(data).hexdigest()


def validate_file(name, data):
    if name != SAMPLE.name or digest(data) != EXPECTED:
        raise ValueError("Only the original sample agreement is available.")


def register(scope, name, data):
    raise PermissionError("Document registration is disabled in this demo.")


submit = register
