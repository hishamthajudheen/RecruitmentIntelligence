import sys
sys.path.insert(0, '.')

# Confirm OpenAI-only embedding
from ingestion.embeddings import _EMBED_MODEL, embed_texts, embed_query, embed_chunks
assert _EMBED_MODEL == "text-embedding-3-small", f"Expected text-embedding-3-small, got {_EMBED_MODEL}"

# Confirm no sentence_transformers import in embeddings module
import importlib, importlib.util
spec = importlib.util.spec_from_file_location("emb", "ingestion/embeddings.py")
src = open("ingestion/embeddings.py").read()
assert "SentenceTransformer" not in src, "SentenceTransformer must not be in embeddings.py"
assert "sentence_transformers" not in src, "sentence_transformers must not be in embeddings.py"
assert "text-embedding-3-small" in src, "text-embedding-3-small must be in embeddings.py"
print(f"[OK] Embeddings model: {_EMBED_MODEL}")

# Confirm OpenAI-only reranker
from retrieval.reranker import _RERANK_MODEL, rerank
assert _RERANK_MODEL == "gpt-4o-mini", f"Expected gpt-4o-mini, got {_RERANK_MODEL}"
reranker_src = open("retrieval/reranker.py").read()
assert "CrossEncoder" not in reranker_src, "CrossEncoder must not be in reranker.py"
assert "sentence_transformers" not in reranker_src, "sentence_transformers must not be in reranker.py"
assert "gpt-4o-mini" in reranker_src, "gpt-4o-mini must be in reranker.py"
print(f"[OK] Reranker model: {_RERANK_MODEL}")

# Confirm requirements.txt has no local model packages
req_src = open("requirements.txt").read()
assert "sentence-transformers" not in req_src, "sentence-transformers must be removed from requirements.txt"
assert "torch>=" not in req_src, "torch must be removed from requirements.txt"
print("[OK] requirements.txt: no local model packages")

# Confirm pyproject.toml has no local model packages
pyproject_src = open("pyproject.toml").read()
assert "sentence-transformers" not in pyproject_src
assert "torch>=" not in pyproject_src
print("[OK] pyproject.toml: no local model packages")

# Confirm full import chain still works
from models import Candidate, CandidateScore
from pipeline import RecruitmentPipeline
from api.main import app
routes = [r.path for r in app.routes if hasattr(r, "path")]
assert "/match-candidates" in routes
print(f"[OK] API routes intact: {routes}")

print("\nALL CHECKS PASSED — 100% OpenAI models, no local models in project code")
