"""
Smoke-test parse_resume_from_text() using the sample IT Technician resume.
Does NOT call OpenAI — validates that the text flows correctly through
cleaning, chunking, and that the Candidate model is well-formed.
"""
import sys
sys.path.insert(0, '.')

from pathlib import Path
from ingestion.cleaner import normalize_text, standardize_skills
from ingestion.chunking import chunk_text
from models import Candidate
import uuid

# Load the saved sample resume
raw_text = Path("resumes/sample_it_technician.txt").read_text(encoding="utf-8")
print(f"Raw resume length: {len(raw_text)} chars")

# Simulate what parse_resume_from_text does (minus the LLM call)
cleaned_text = normalize_text(raw_text)
print(f"Cleaned length: {len(cleaned_text)} chars")

chunks = chunk_text(cleaned_text, "test-id")
print(f"Chunks produced: {len(chunks)}")
for i, c in enumerate(chunks):
    print(f"  chunk[{i}]: {len(c['text'])} chars — '{c['text'][:60].strip()}…'")

# Simulate what the LLM would return for this well-known resume
mock_candidate = Candidate(
    candidate_id=str(uuid.uuid4()),
    name="IT Technician Sample",
    email="",
    skills=standardize_skills([
        "Active Directory", "PowerShell", "VMware", "Azure",
        "Exchange", "Windows Server", "Linux", "Backup Exec",
        "Veeam", "DNS", "DHCP", "VPN", "SQL", "Python"
    ]),
    education=["Bachelor of Science, Information Technology - Florida International University, 2005"],
    experience=[
        "Information Technology Technician I, Aug 2007 - Current",
        "Information Services Liaison, Aug 2005 - Aug 2007",
    ],
    projects=[],
    certifications=["CompTIA Network+ - 2014"],
    industry="Information Technology",
    location="Florida, USA",
    resume_text=cleaned_text,
)
print(f"\nMock Candidate:")
print(f"  Name:     {mock_candidate.name}")
print(f"  Skills:   {mock_candidate.skills}")
print(f"  Industry: {mock_candidate.industry}")
print(f"  Certs:    {mock_candidate.certifications}")
print(f"  Edu:      {mock_candidate.education}")

# Validate pipeline imports all work
from pipeline import RecruitmentPipeline
from ingestion.parser import parse_resume_from_text
print("\nAll imports OK")
print("SMOKE TEST PASSED")
