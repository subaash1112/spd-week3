# SPD Week 3 — Deployment & Operations

Starter materials and labs for **Week 3** of the Software Product Development module.
Clone this repo, then work through each lab in its folder.

## Setup

```bash
git clone https://github.com/subaash1112/spd-week3.git
cd spd-week3
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## What's inside

| Folder | Lab | What you do |
|--------|-----|-------------|
| `fastapi/` | FastAPI | Build a prediction API. Start from `main.py` and follow `Lab3_FastAPI_Tutorial.md`. Run: `uvicorn main:app --reload`. |
| `docker/` | Docker | Containerise your API following `Lab3_Docker_Tutorial.md`. |
| `cicd/` | CI/CD | Set up a GitHub Actions pipeline following `Lab3_CICD_Tutorial.md`. |
| `streamlit/` | Streamlit Demo | Run and adapt the demo app: `streamlit run streamlit/Lab3_Streamlit_Demo.py`. |
| `bughunt/` | Bug Hunt | `BugHunt_BuggyCode.py` contains seeded bugs — find, document, and fix as many as you can. |

## Notes

- The code files contain **intentional bugs and TODOs** — that is the exercise.
- These are the student to-do versions. Solutions are provided separately by your instructor.
