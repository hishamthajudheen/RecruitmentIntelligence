import sys
sys.path.insert(0, '.')
from models import Candidate, CandidateScore, JobRequirement
from agents.ranking_agent import compute_final_score
from retrieval.bm25_search import BM25Index
from retrieval.hybrid_search import hybrid_search, _rrf_score, RRF_K
from retrieval.vector_store import semantic_search
from ingestion.chunking import chunk_text
from evaluation.metrics import compute_retrieval_metrics
from ingestion.cleaner import standardize_skills
from pipeline import _build_metadata_filter, _build_bm25_allowed_ids

c = Candidate(
    candidate_id='test-123', name='Jane',
    skills=['Python'],
    years_of_experience=5,
    location='new york',
    resume_text='Python ML engineer with 5 years experience in machine learning deep learning'
)
s = CandidateScore(
    candidate_id='test-123',
    skill_score=0.9, experience_score=0.8, technical_score=0.85,
    culture_score=0.7, judge_score=0.88
)
s = compute_final_score(s)
print(f'Final score: {s.final_score}')

bm25 = BM25Index()
bm25.build([c])
results = bm25.search('machine learning Python')
print(f'BM25 results: {results}')

chunks = chunk_text('A ' * 600, 'test-123')
print(f'Chunks: {len(chunks)}')

rel = {'a', 'b', 'c'}
ret = ['a', 'd', 'b', 'e', 'c']
m = compute_retrieval_metrics(rel, ret, k_values=[3, 5])
print(f'Metrics: {m}')

skills = standardize_skills(['python3', 'js', 'react.js', 'k8s'])
print(f'Skills: {skills}')

# ── RRF unit tests ──────────────────────────────────────────────────────────
# A document ranked 1st in both lists should beat one ranked 1st in only one.
score_both = _rrf_score([1, 1])
score_one  = _rrf_score([1])
assert score_both > score_one, f"RRF: dual-list score {score_both} should exceed single-list {score_one}"

# Score decreases as rank worsens
assert _rrf_score([1]) > _rrf_score([2]) > _rrf_score([10]), "RRF: scores should decrease with higher rank"

# Verify the standard smoothing constant
assert RRF_K == 60, f"Expected RRF_K=60, got {RRF_K}"
print(f'RRF unit tests passed (score_both={score_both:.4f}, score_one={score_one:.4f})')

# ── hybrid_search (RRF structure & ordering) ─────────────────────────────────
# Clear any persisted ChromaDB data so the semantic leg returns nothing and
# BM25 alone drives ranking — this keeps the test self-contained.
from retrieval.vector_store import clear_collection
clear_collection()

# BM25Okapi requires at least 3 documents with distinct vocabulary so that
# IDF scores are non-zero (single-corpus IDF collapses to 0).
c2 = Candidate(
    candidate_id='test-456', name='Bob',
    skills=['Java', 'Spring'],
    resume_text='Java Spring Boot microservices backend REST API developer'
)
c3 = Candidate(
    candidate_id='test-789', name='Carol',
    skills=['React', 'JavaScript'],
    resume_text='React JavaScript frontend CSS HTML web developer'
)
bm25_multi = BM25Index()
bm25_multi.build([c, c2, c3])

# Zero-vector embedding — semantic leg returns nothing for an empty collection,
# so BM25 alone drives result: enough to exercise full RRF end-to-end.
dummy_embedding = [0.0] * 1536
hybrid_results = hybrid_search(
    query_embedding=dummy_embedding,
    query_text='machine learning Python',
    bm25_index=bm25_multi,
    top_k=5,
)
# Results must carry the RRF fields and be sorted by rrf_score descending
assert all('rrf_score' in r for r in hybrid_results), "Each hybrid result must have rrf_score"
if len(hybrid_results) >= 2:
    assert hybrid_results[0]['rrf_score'] >= hybrid_results[1]['rrf_score'], \
        "Hybrid results must be sorted by rrf_score descending"
# BM25 should surface test-123 (Python/ML doc) as the top result
ids = [r['candidate_id'] for r in hybrid_results]
assert 'test-123' in ids, "test-123 (Python/ML) should appear in hybrid results"
top_candidate = hybrid_results[0]['candidate_id']
assert top_candidate == 'test-123', f"Expected test-123 at rank 1 for Python/ML query, got {top_candidate}"
print(f'Hybrid search (RRF) results: {hybrid_results}')

# ── metadata_filter smoke test (empty collection) ────────────────────────────
# semantic_search with a filter against an empty collection must return []
semantic_filtered = semantic_search([0.0] * 1536, top_k=5, metadata_filter={"candidate_id": "nonexistent"})
assert isinstance(semantic_filtered, list), "semantic_search with metadata_filter must return a list"
assert semantic_filtered == [], f"Expected empty list from empty collection, got {semantic_filtered}"
print(f'Metadata filter smoke test passed (results: {semantic_filtered})')

# ── API routes & MatchRequest schema ─────────────────────────────────────────
from api.main import app, MatchRequest
routes = [r.path for r in app.routes if hasattr(r, 'path')]
print(f'API routes: {routes}')

mr = MatchRequest(
    job_description="Senior Python Engineer with Django and FastAPI experience.",
    top_k_final=3,
)
assert mr.top_k_final == 3
assert "Python" in mr.job_description
print('API MatchRequest field tests passed')

# ── _build_metadata_filter (pipeline helper) ─────────────────────────────────
# Both constraints present
j1 = JobRequirement(location="mumbai", min_years_of_experience=5)
w1 = _build_metadata_filter(j1)
assert w1 == {"$and": [{"location": {"$eq": "mumbai"}}, {"years_of_experience": {"$gte": 5}}]}, \
    f"Unexpected where clause: {w1}"

# Location only
j2 = JobRequirement(location="bangalore")
w2 = _build_metadata_filter(j2)
assert w2 == {"location": {"$eq": "bangalore"}}, f"Unexpected: {w2}"

# YOE only
j3 = JobRequirement(min_years_of_experience=3)
w3 = _build_metadata_filter(j3)
assert w3 == {"years_of_experience": {"$gte": 3}}, f"Unexpected: {w3}"

# No constraints → None
j4 = JobRequirement()
assert _build_metadata_filter(j4) is None

# Intern/entry (min_yoe=None after normalisation) → None
j5 = JobRequirement(min_years_of_experience=None)
assert _build_metadata_filter(j5) is None

print("_build_metadata_filter tests passed")

# ── chunking carries new metadata fields ─────────────────────────────────────
chunks_with_meta = chunk_text('A ' * 600, 'test-123', location='mumbai', years_of_experience=5)
assert all('location' in ch for ch in chunks_with_meta), "chunks must carry location"
assert all(ch['years_of_experience'] == 5 for ch in chunks_with_meta), "chunks must carry years_of_experience"
assert all(ch['location'] == 'mumbai' for ch in chunks_with_meta), "chunk location must match"
print(f"Chunking metadata fields test passed ({len(chunks_with_meta)} chunks)")

# ── Candidate.years_of_experience: None = unknown, int = known ───────────────
assert c.years_of_experience == 5, f"Expected 5, got {c.years_of_experience}"
assert Candidate(candidate_id='x', name='y').years_of_experience is None, "Default must be None (unknown)"
assert Candidate(candidate_id='x', name='y', years_of_experience=0).years_of_experience == 0, "0 is a valid value"
print("Candidate.years_of_experience field tests passed")

# ── _build_bm25_allowed_ids (pipeline helper) ────────────────────────────────
from models import Candidate as _C
_ca = _C(candidate_id='c1', location='mumbai', years_of_experience=6, resume_text='x')
_cb = _C(candidate_id='c2', location='bangalore', years_of_experience=4, resume_text='x')
_cc = _C(candidate_id='c3', location='', years_of_experience=7, resume_text='x')        # unknown location
_cd = _C(candidate_id='c4', location='mumbai', years_of_experience=None, resume_text='x')  # unknown yoe
_store = {'c1': _ca, 'c2': _cb, 'c3': _cc, 'c4': _cd}

# No constraints → None (all pass)
assert _build_bm25_allowed_ids(JobRequirement(), _store) is None

# Location filter only — 'mumbai': c1 and c4 pass; c3 excluded (empty location)
j_loc = JobRequirement(location='mumbai')
ids_loc = _build_bm25_allowed_ids(j_loc, _store)
assert ids_loc == {'c1', 'c4'}, f"Expected {{c1, c4}}, got {ids_loc}"

# YOE filter only — min 5: c1 (6) and c3 (7) pass; c4 (None) excluded
j_yoe = JobRequirement(min_years_of_experience=5)
ids_yoe = _build_bm25_allowed_ids(j_yoe, _store)
assert ids_yoe == {'c1', 'c3'}, f"Expected {{c1, c3}}, got {ids_yoe}"

# Both constraints — location=mumbai AND min_yoe=5: only c1 passes (c4 has None yoe)
j_both = JobRequirement(location='mumbai', min_years_of_experience=5)
ids_both = _build_bm25_allowed_ids(j_both, _store)
assert ids_both == {'c1'}, f"Expected {{c1}}, got {ids_both}"

# BM25 search respects allowed_ids
bm25_filter = BM25Index()
bm25_filter.build([_ca, _cb, _cc])
results_filtered = bm25_filter.search('x', top_k=10, allowed_ids={'c1'})
assert all(r['candidate_id'] == 'c1' for r in results_filtered), \
    f"allowed_ids filter should only return c1, got {results_filtered}"
results_unfiltered = bm25_filter.search('x', top_k=10, allowed_ids=None)
result_ids_unfiltered = {r['candidate_id'] for r in results_unfiltered}
# With equal text scores the result set may vary but all IDs must be valid
assert result_ids_unfiltered <= {'c1', 'c2', 'c3'}, f"Unexpected ids: {result_ids_unfiltered}"

print('_build_bm25_allowed_ids tests passed')

print('ALL TESTS PASSED')
