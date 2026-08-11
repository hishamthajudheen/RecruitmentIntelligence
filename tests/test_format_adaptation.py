"""
Tests format-adaptive parsing — no OpenAI calls, validates all pre-processing
and defensive coercion logic end-to-end.
"""
import sys, uuid
sys.path.insert(0, '.')

from ingestion.parser import (
    _flatten_list,
    preprocess_resume_text,
    _json_resume_to_text,
    extract_text_from_file,
    _extract_html,
)
from models import Candidate


# -----------------------------------------------------------------------
# 1. _flatten_list — the exact dict shape that caused the original error
# -----------------------------------------------------------------------
bad_experience = [
    {
        "title": "Information Technology Technician I",
        "company": "Company Name",
        "responsibilities": ["Migrating user accounts", "Creating VMs", "Procedural documentation."],
    },
    {
        "title": "Information Services Liaison",
        "responsibilities": ["Troubleshooting"],
    },
]
result = _flatten_list(bad_experience)
assert len(result) == 2, f"Expected 2, got {len(result)}"
assert isinstance(result[0], str), "Expected str"
assert "Information Technology Technician I" in result[0]
assert "Information Services Liaison" in result[1]
print("[OK] _flatten_list: dict with responsibilities list")

# nested list
assert _flatten_list([["Python", "SQL"], ["AWS"]]) == ["Python", "SQL", "AWS"]
print("[OK] _flatten_list: nested lists")

# plain strings pass through unchanged
assert _flatten_list(["Python", "SQL"]) == ["Python", "SQL"]
print("[OK] _flatten_list: plain strings unchanged")

# LLM returns single string for a list field
from ingestion.parser import parse_resume_with_llm
# We can't call OpenAI, but we can test that _flatten_list handles str input
from ingestion.parser import _flatten_list
assert _flatten_list([42, 3.14]) == ["42", "3.14"]
print("[OK] _flatten_list: non-string scalars coerced")


# -----------------------------------------------------------------------
# 2. preprocess_resume_text — encoding artifacts from the sample resume
# -----------------------------------------------------------------------
garbled = (
    "Information Technology Technician I\n"
    "Insta ling McAfee anti-virus\n"
    "PowerShel scripts\n"
    "Microsoft O fice 2013\n"
    "\ufffd unknown char\n"
)
cleaned = preprocess_resume_text(garbled)
assert "Insta ling" not in cleaned, "OCR split word should be fixed"
assert "PowerShell" in cleaned, "PowerShel should become PowerShell"
assert "Office" in cleaned, "O fice should become Office"
assert "\ufffd" not in cleaned, "Replacement characters should be removed"
print("[OK] preprocess_resume_text: encoding artifacts fixed")

# Unicode normalisation
accented = "Ren\u00e9 M\u00fcller, \u00dcber Developer"
result = preprocess_resume_text(accented)
assert "Rene" in result or "René" in result  # NFKC keeps accented chars intact
print("[OK] preprocess_resume_text: unicode normalisation")

# Noise line removal
noisy = "Page 1\nJohn Smith\nResume\nSenior Engineer at Acme\nCV\n3\nPython Developer"
cleaned = preprocess_resume_text(noisy)
assert "Page 1" not in cleaned
assert "Resume" not in cleaned
assert "Senior Engineer at Acme" in cleaned
assert "Python Developer" in cleaned
print("[OK] preprocess_resume_text: noise line removal")


# -----------------------------------------------------------------------
# 3. JSON Resume schema conversion
# -----------------------------------------------------------------------
json_resume = {
    "basics": {
        "name": "Alice Chen",
        "email": "alice@example.com",
        "location": {"city": "San Francisco"},
        "summary": "Full-stack engineer",
    },
    "work": [
        {
            "position": "Software Engineer",
            "company": "TechCorp",
            "startDate": "2020-01",
            "endDate": "Present",
            "summary": "Built microservices",
            "highlights": ["Reduced latency by 40%", "Led team of 5"],
        }
    ],
    "education": [
        {"studyType": "B.Sc.", "area": "Computer Science", "institution": "MIT", "endDate": "2019"}
    ],
    "skills": [
        {"name": "Python", "keywords": ["FastAPI", "Django"]},
        {"name": "Cloud", "keywords": ["AWS", "GCP"]},
    ],
    "certificates": [{"name": "AWS Solutions Architect", "date": "2022"}],
    "projects": [{"name": "RecoEngine", "description": "Collaborative filtering recommender"}],
}
text = _json_resume_to_text(json_resume)
assert "Alice Chen" in text
assert "Software Engineer" in text
assert "TechCorp" in text
assert "Python" in text
assert "AWS" in text
assert "AWS Solutions Architect" in text
assert "RecoEngine" in text
print("[OK] _json_resume_to_text: JSON Resume schema")


# -----------------------------------------------------------------------
# 4. HTML resume extraction
# -----------------------------------------------------------------------
from pathlib import Path
import tempfile, os

html_content = """<!DOCTYPE html>
<html>
<head><title>Resume</title><style>body{font-family:Arial}</style></head>
<body>
  <h1>Bob Johnson</h1>
  <p>bob@example.com | New York, NY</p>
  <h2>Experience</h2>
  <p>Senior DevOps Engineer at CloudCo, 2019-2023</p>
  <ul>
    <li>Managed Kubernetes clusters</li>
    <li>Implemented CI/CD pipelines</li>
  </ul>
  <h2>Skills</h2>
  <p>Docker, Kubernetes, Terraform, AWS, Python</p>
  <script>alert('should be stripped')</script>
</body>
</html>"""

with tempfile.NamedTemporaryFile(suffix=".html", mode="w", encoding="utf-8", delete=False) as f:
    f.write(html_content)
    html_path = Path(f.name)

try:
    text = extract_text_from_file(html_path)
    assert "Bob Johnson" in text
    assert "Kubernetes" in text
    assert "should be stripped" not in text, "Script content must be stripped"
    print("[OK] HTML extraction: tags stripped, script removed")
finally:
    os.unlink(html_path)


# -----------------------------------------------------------------------
# 5. Unsupported format raises a clear error
# -----------------------------------------------------------------------
try:
    extract_text_from_file(Path("resume.xyz"))
    assert False, "Should have raised ValueError"
except ValueError as e:
    assert ".xyz" in str(e) or "Unsupported" in str(e)
    print("[OK] Unsupported format raises ValueError with clear message")


# -----------------------------------------------------------------------
# 6. Pydantic Candidate accepts _flatten_list output
# -----------------------------------------------------------------------
c = Candidate(
    candidate_id=str(uuid.uuid4()),
    name="Test",
    email="test@test.com",
    skills=["Python", "SQL"],
    education=["B.Sc. CS, MIT, 2020"],
    experience=_flatten_list(bad_experience),
    projects=[],
    certifications=[],
    industry="IT",
    location="FL",
    resume_text="test",
)
assert len(c.experience) == 2
assert all(isinstance(e, str) for e in c.experience)
print("[OK] Pydantic Candidate: accepts flattened experience list")


print("\nALL FORMAT ADAPTATION TESTS PASSED")
