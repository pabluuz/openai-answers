# CSV RAG + grading

This program reads a CSV file, answers each question (column 1) using OpenAI RAG over your uploaded PDF documents (writes the answer to column 3 in `*.answers.csv`), then grades the agent answer (column 3) against the gold answer (column 2) and writes a 0–100% match score (column 4) plus a short justification (column 5) in `*.graded.csv`. Critical/gross mistakes are forced to 0%.

This program is intended as demo, not to be used on production. All answers are in polish.

## Setup

### Create venv and install requirements

Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows:
```cmd
py -m venv .venv
.\.venv\Scripts\activate.bat
pip install -r requirements.txt
```

### OpenAI key and storage

Visit OpenAI API dashboard and create
- Api key
- Storage with document to read

### Create .env
```
OPENAI_API_KEY=sk-...
VECTOR_STORE_ID=vs_...
```

## Run
```
python main.py pytania.csv
```

## Expected outputs
- pytania.answers.csv (col 3 filled by RAG)
- pytania.answers.graded.csv (col 4 score 0-100, col 5 justification)

## Costs
For 33 questions it was around 200k tokens on GPT mini(0.08 USD as of december 2025). Further optymization is encouraged.