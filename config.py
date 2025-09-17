import os
import re
from openai import OpenAI
from qdrant_client import QdrantClient


# -------------------------
# CONFIG
# -------------------------
FOLDER_PATH = "/Users/sanjays/Downloads/QE_TEST_CASE/Parani_folder"
COLLECTION_NAME = "qe_test_document"
MODEL = "text-embedding-3-large"

# -------------------------
# INIT CLIENTS
# -------------------------
OPEN_AI_API_KEY = os.environ.get(
    "OPEN_AI_API_KEY",
    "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"
)

client = OpenAI(api_key=OPEN_AI_API_KEY)
qdrant = QdrantClient(
                url="https://371af2d8-4757-4859-8c9a-b195803d1f9e.us-east4-0.gcp.cloud.qdrant.io:6333",
                api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.oJO0wQ2lQFsVASu1TYn2fksS1jQsTsv96q6hH0Ft3Fc",
    timeout=60
            )

# -------------------------
# REDACTION HELPERS
# -------------------------
EMAIL_RE = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')
URL_RE = re.compile(r'\b(?:https?://|www\.)[^\s,;()<>"]+')
PASSWORD_FIELD_RE = re.compile(r'(?i)\b(?:password|passwd|pwd|pass|secret)\b\s*[:=]\s*([^\s,;\n\r"\'<>]{3,100})')

def redact_text(text):
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = URL_RE.sub("[REDACTED_URL]", text)

    def pwd_repl(m):
        return m.group(0).replace(m.group(1), "[REDACTED_PASSWORD]")

    text = PASSWORD_FIELD_RE.sub(pwd_repl, text)
    return text