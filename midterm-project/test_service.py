"""Send a suspicious and a legitimate-looking posting to the running service.

Usage: python test_service.py [base_url]   (default http://localhost:9696)
"""

from __future__ import annotations

import json
import sys
import urllib.request

BASE_URL = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://localhost:9696"

suspicious = {
    "title": "Data Entry Clerk - Work From Home",
    "location": "US, TX, Houston",
    "salary_range": "50000-80000",
    "company_profile": "",
    "description": (
        "Earn up to $5000 weekly working from home! No experience needed. "
        "We will provide all training. Send your details to #EMAIL_1# or call #PHONE_1# today."
    ),
    "requirements": "Must have a computer and internet access.",
    "benefits": "Weekly pay, flexible hours.",
    "telecommuting": 1,
    "has_company_logo": 0,
    "has_questions": 0,
    "employment_type": "Part-time",
    "required_experience": "Entry level",
    "required_education": "High School or equivalent",
    "industry": "Oil & Energy",
    "function": "Administrative",
}

legit = {
    "title": "Senior Backend Engineer (Python)",
    "location": "GB, LND, London",
    "department": "Engineering",
    "company_profile": (
        "We build analytics software used by over 2,000 retailers across Europe. "
        "Our team of 120 people works from our London office."
    ),
    "description": (
        "You will design and maintain the APIs behind our reporting platform, work with product "
        "managers on new features, and mentor junior engineers."
    ),
    "requirements": "5+ years with Python, experience with PostgreSQL and cloud infrastructure.",
    "benefits": "Pension, private health insurance, 25 days holiday, learning budget.",
    "telecommuting": 0,
    "has_company_logo": 1,
    "has_questions": 1,
    "employment_type": "Full-time",
    "required_experience": "Mid-Senior level",
    "required_education": "Bachelor's Degree",
    "industry": "Computer Software",
    "function": "Engineering",
}


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


if __name__ == "__main__":
    for name, posting in [("suspicious", suspicious), ("legit", legit)]:
        print(f"{name:>10}: {post('/predict', posting)}")
