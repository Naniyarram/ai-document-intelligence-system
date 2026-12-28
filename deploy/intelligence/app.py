"""The upload demo keeps models local except for consented visual and answer calls."""

import os

# Disable implicit provider paths in the legacy UI. Only the explicit model pair can send data.
os.environ.update(
    PYTHON_DOTENV_DISABLED="1",
    ALLOW_EXTERNAL_TEXT="false",
    ALLOW_EXTERNAL_VISION="false",
    ENABLE_LOCAL_LLM_FALLBACK="false",
    SESSION_AI="1",
)
from ui.app import main

if __name__ == "__main__":
    main()
