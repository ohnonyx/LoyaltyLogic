"""
Database and API client setup. Mirrors the Colab notebook's connections,
but reads config from environment variables instead of hardcoded keys/paths,
and uses a local/server filesystem path instead of Google Drive.
"""
import os
import threading
from pathlib import Path

from dotenv import load_dotenv

import chromadb
from neo4j import GraphDatabase
from google import genai
from sentence_transformers import SentenceTransformer

# Load .env into the process environment BEFORE reading any os.environ[...]
# below. Without this, having a .env file on disk does nothing by itself --
# something has to actually read it and inject its contents.
load_dotenv()

# ---------------------------------------------------------------
# Config -- all from environment, with sensible local defaults.
# Set real values in a .env file (see .env.example) for production.
# ---------------------------------------------------------------

NEO4J_URI = os.environ["NEO4J_URI"]
NEO4J_USERNAME = os.environ["NEO4J_USERNAME"]
NEO4J_PASSWORD = os.environ["NEO4J_PASSWORD"]

# Local data directory replaces Google Drive's PROJECT_DIR. Same internal
# layout (chroma_db/, registry.db, etc.) so existing Drive data can just be
# copied here unchanged.
DATA_DIR = Path(os.environ.get("LOYALTY_DATA_DIR", "./data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_PATH = str(DATA_DIR / "chroma_db")

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


class GeminiKeyPool:
    """
    Dynamically loads GEMINI_API_KEY_1 .. GEMINI_API_KEY_N from the
    environment (sequentially, no gaps). Thread-safe round-robin dispatch.
    """

    def __init__(self, prefix: str = "GEMINI_API_KEY_"):
        self._clients = []
        self._labels = []
        self._exhausted = set()
        self._lock = threading.Lock()
        self._idx = -1

        i = 1
        while True:
            key = os.environ.get(f"{prefix}{i}")
            if not key:
                break
            self._clients.append(genai.Client(api_key=key))
            self._labels.append(f"key_{i}")
            i += 1

        if not self._clients:
            raise RuntimeError(
                f"No {prefix}1, {prefix}2, ... found in environment. "
                f"Add at least one Gemini API key using this naming pattern."
            )

    def __len__(self):
        return len(self._clients)

    def next_client(self):
        """Round-robin, skipping keys marked exhausted this process and keys
        flagged by the daily quota tracker."""
        with self._lock:
            n = len(self._clients)
            for _ in range(n):
                self._idx = (self._idx + 1) % n
                label = self._labels[self._idx]
                if label not in self._exhausted and not is_likely_exhausted(label):
                    return self._clients[self._idx], label

            self._idx = (self._idx + 1) % n
            return self._clients[self._idx], self._labels[self._idx]

    def mark_exhausted(self, label: str):
        with self._lock:
            self._exhausted.add(label)

    def all_labels(self):
        return list(self._labels)


from app.quota_tracker import is_likely_exhausted


# ---------------------------------------------------------------
# Embedding function -- identical to the notebook's, including the
# embed_query/embed_documents fix (Chroma's query path needs embed_query
# specifically; without it collection.query() raises AttributeError).
# ---------------------------------------------------------------
class SentenceTransformerEmbeddingFunction:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def __call__(self, input: list[str]) -> list[list[float]]:
        embeddings = self._model.encode(input, normalize_embeddings=True)
        return embeddings.tolist()

    def embed_documents(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

    def embed_query(self, input) -> list[list[float]]:
        texts = [input] if isinstance(input, str) else list(input)
        return self.__call__(texts)

    def name(self) -> str:
        return f"sentence_transformer_{self.model_name}"

    @staticmethod
    def build_from_config(config: dict) -> "SentenceTransformerEmbeddingFunction":
        return SentenceTransformerEmbeddingFunction(model_name=config.get("model_name", "all-MiniLM-L6-v2"))

    def get_config(self) -> dict:
        return {"model_name": self.model_name}


# ---------------------------------------------------------------
# Singleton clients -- created once at import time, reused across requests.
# FastAPI will hold these for the lifetime of the process.
# ---------------------------------------------------------------
embed_fn = SentenceTransformerEmbeddingFunction()

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(
    name="loyalty_programs",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"},
)

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
gemini_pool = GeminiKeyPool()

print(f"Connected: Chroma at {CHROMA_PATH} ({collection.count()} chunks), "
    f"Neo4j at {NEO4J_URI}, Gemini model {GEMINI_MODEL}, Gemini keys {len(gemini_pool)}")