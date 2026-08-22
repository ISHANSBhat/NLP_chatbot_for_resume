# Recruiter AI

Recruiter AI is an automated candidate evaluation and skill extraction platform. It combines rule-based taxonomy extraction, zero-shot named entity recognition (GLiNER), semantic text similarity, and local Large Language Model reasoning via Retrieval-Augmented Generation (RAG) to parse resumes, match candidates to job descriptions, identify skill gaps, and provide recruitment insights.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation and Setup](#installation-and-setup)
- [Configuration](#configuration)
- [Running the Application](#running-the-application)
  - [1. Start the FastAPI Backend](#1-start-the-fastapi-backend)
  - [2. Start the Streamlit Frontend](#2-start-the-streamlit-frontend)
- [API Reference](#api-reference)
- [Running Tests](#running-tests)
- [License](#license)

---

## Overview

Traditional applicant tracking systems (ATS) often rely solely on exact keyword searches, missing synonymous technologies or contextual skill demonstrations. Recruiter AI addresses this limitation by using a multi-tiered analysis pipeline:

1. **Document Ingestion**: Extracts text from PDF, DOCX, and TXT resume formats.
2. **Hybrid Skill Extraction**: Integrates taxonomy-based exact phrase matching, fuzzy string matching (RapidFuzz), and zero-shot Named Entity Recognition (GLiNER) to capture both standard and novel technical skills.
3. **Multi-Faceted Matching**: Evaluates structured skill overlap and semantic text similarity (TF-IDF or dense embeddings) against target role profiles and specific job descriptions.
4. **RAG Recruiter Insights**: Uses a local LLM (via Ollama) coupled with a vector/TF-IDF document store to answer questions about candidate suitability and generate structured fit recommendations.

---

## Key Features

- **Multi-Format Resume Parsing**: Supports `.pdf` (via `pdfplumber`), `.docx`/`.doc` (via `python-docx`), and plain `.txt` files.
- **Hybrid Skill Extractor**:
  - **Taxonomy Engine**: Exact and alias matching using SpaCy's `PhraseMatcher` against a categorized skill database (`taxonomy.json`).
  - **Fuzzy Matcher**: RapidFuzz token matching to identify typos or variations.
  - **Zero-Shot NER (GLiNER)**: Optional deep learning model (`urchade/gliner_small-v2.1`) to discover emerging tools, soft skills, and uncataloged frameworks.
- **Intelligent Role & JD Matching**:
  - Automatically matches resumes against predefined role benchmarks in `role_skill_map.json`.
  - Calculates percentage match scores for custom job descriptions.
  - Breaks down matched skills, missing prerequisites, and extra candidate proficiencies.
  - Ranks multiple candidates simultaneously for a single job requirement.
- **RAG-Powered AI Recruiter**:
  - Retrieves relevant resume and job description sections to ground LLM responses.
  - Generates clear verdicts (Strong Fit, Partial Fit, Not a Fit) with evidence-backed reasoning using local models like Llama 3 via Ollama.
- **Dual Interface**:
  - Complete RESTful API built on FastAPI.
  - Interactive web application built with Streamlit.

---

## System Architecture

```
+-------------------------------------------------------------+
|                      User Interfaces                        |
|   +-----------------------+     +-----------------------+   |
|   |  Streamlit Dashboard  |     |   External REST API   |   |
|   +-----------+-----------+     +-----------+-----------+   |
+---------------|-----------------------------|---------------+
                |                             |
                +--------------+--------------+
                               |
                               v
+-------------------------------------------------------------+
|                     FastAPI Backend (api.py)                |
+------------------------------+------------------------------+
                               |
       +-----------------------+-----------------------+
       |                       |                       |
       v                       v                       v
+---------------+      +---------------+      +----------------+
| Resume Parser |      | Hybrid Engine |      | Match Engine   |
| (PDF/DOCX/TXT)|      | (SpaCy+GLiNER)|      | (TF-IDF/Embed) |
+---------------+      +-------+-------+      +-------+--------+
                               |                      |
                               +-----------+----------+
                                           |
                                           v
                             +--------------------------+
                             | RAG Recruiter Module     |
                             | - DocumentStore          |
                             | - Ollama Client (LLaMA3) |
                             +--------------------------+
```

---

## Project Structure

```
.
|-- api.py                 # FastAPI backend server exposing REST endpoints
|-- streamlit_app.py       # Streamlit interactive web dashboard
|-- hybrid_extractor.py    # Hybrid skill extraction (Taxonomy + GLiNER)
|-- extractor.py           # SpaCy and RapidFuzz taxonomy-based skill extractor
|-- gliner_extractor.py    # Zero-shot entity recognition using GLiNER
|-- matcher.py             # Role suggestion and JD matching engine
|-- rag_recruiter.py       # RAG pipeline for candidate evaluation
|-- document_store.py      # In-memory document chunking and retrieval store
|-- ollama_client.py       # Client for communicating with local Ollama instance
|-- resume_parser.py       # PDF, DOCX, and TXT resume text parser
|-- taxonomy.json          # Curated skill, technology, and language taxonomy
|-- role_skill_map.json    # Standard role definitions with required skills
|-- requirements.txt       # Python package dependencies
|-- .gitignore             # Git ignore patterns
`-- tests/                 # Unit and integration test suite
    |-- test_api.py
    |-- test_extractor.py
    |-- test_gliner_extractor.py
    |-- test_hybrid_extractor.py
    |-- test_matcher.py
    `-- test_resume_parser.py
```

---

## Prerequisites

- **Python**: Version 3.10 or higher.
- **Ollama** (Optional, required for LLM chat and recommendation features):
  - Download and install from [ollama.com](https://ollama.com).
  - Recommended model: `llama3:8b`.

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd <repository-directory>
```

### 2. Create and Activate a Virtual Environment

On Windows (Command Prompt / PowerShell):
```bash
python -m venv venv
venv\Scripts\activate
```

On macOS / Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download SpaCy Model

```bash
python -m spacy download en_core_web_sm
```

### 5. Setup Ollama (Optional, for RAG Evaluation)

1. Start the Ollama server:
   ```bash
   ollama serve
   ```
2. Pull the default language model:
   ```bash
   ollama pull llama3:8b
   ```

---

## Configuration

Environment variables can be set in your shell or environment:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `USE_GLINER` | `true` | Set to `false` to disable deep learning GLiNER entity extraction and run purely on the lightweight taxonomy engine. |

---

## Running the Application

### 1. Start the FastAPI Backend

Run the API server with Uvicorn:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

Or execute directly with Python:

```bash
python api.py
```

The interactive Swagger API documentation will be available at:
`http://127.0.0.1:8000/docs`

### 2. Start the Streamlit Frontend

In a separate terminal window (with the virtual environment activated):

```bash
streamlit run streamlit_app.py
```

The application interface will open automatically in your browser at `http://localhost:8501`.

---

## API Reference

### POST `/extract`
Extracts skills, technologies, and spoken languages from arbitrary text.

**Request Body:**
```json
{
  "text": "Experienced Python backend developer with PostgreSQL and Docker skills."
}
```

**Response:**
```json
{
  "skills": ["backend development"],
  "technologies": ["Docker", "PostgreSQL", "Python"],
  "languages": [],
  "novel_terms": {
    "skills": [],
    "technologies": [],
    "languages": []
  }
}
```

---

### POST `/suggest-roles`
Suggests top matching roles for a given resume based on predefined benchmark profiles.

**Request Body:**
```json
{
  "resume_text": "Experienced in PyTorch, TensorFlow, CNN, and Python.",
  "top_k": 3
}
```

**Response:**
```json
{
  "candidate_profile": { ... },
  "suggested_roles": [
    {
      "role": "ML Engineer",
      "match_score": 0.85,
      "matched_terms": ["CNN", "PyTorch", "Python", "TensorFlow"],
      "missing_terms": ["Docker", "Scikit-Learn"]
    }
  ]
}
```

---

### POST `/match-jd`
Compares a resume against a specific job description.

**Request Body:**
```json
{
  "resume_text": "Full stack engineer with React, Node.js, and TypeScript.",
  "jd_text": "Looking for a Frontend Developer with React, TypeScript, and Tailwind CSS."
}
```

**Response:**
```json
{
  "candidate_profile": { ... },
  "jd_profile": { ... },
  "match_score_percent": 75.0,
  "matched_terms": ["React", "TypeScript"],
  "missing_terms": ["Tailwind CSS"],
  "extra_candidate_terms": ["Node.js"]
}
```

---

### POST `/rank-candidates`
Ranks multiple candidate resumes against a single job description.

**Request Body:**
```json
{
  "resumes": {
    "Candidate 1": "Skilled in Python, PyTorch, and Deep Learning.",
    "Candidate 2": "Skilled in JavaScript, React, and CSS."
  },
  "jd_text": "Machine Learning Engineer with Python and PyTorch experience."
}
```

**Response:**
```json
[
  {
    "candidate": "Candidate 1",
    "match_score_percent": 90.0,
    "matched_terms": ["Deep Learning", "PyTorch", "Python"],
    "missing_terms": []
  },
  {
    "candidate": "Candidate 2",
    "match_score_percent": 10.0,
    "matched_terms": [],
    "missing_terms": ["Deep Learning", "PyTorch", "Python"]
  }
]
```

---

### POST `/upload-resume`
Uploads and parses a `.pdf`, `.docx`, or `.txt` file, returning suggested roles and preview text.

**Request:** `multipart/form-data` with `file` field.

---

### POST `/recommend`
Generates an AI evaluation verdict for a resume and job description using the local LLM.

**Request Body:**
```json
{
  "resume_text": "Candidate resume text...",
  "jd_text": "Job description text..."
}
```

---

### POST `/ask`
Allows custom recruitment Q&A over the candidate and job description context.

**Request Body:**
```json
{
  "resume_text": "Candidate resume text...",
  "jd_text": "Job description text...",
  "question": "Does this candidate have experience leading teams?"
}
```

---

### GET `/health`
Health check endpoint reporting system status and whether GLiNER is enabled.

**Response:**
```json
{
  "status": "ok",
  "gliner_enabled": true
}
```

---

## Running Tests

Execute the automated test suite with pytest:

```bash
python -m pytest
```

To run individual test modules:

```bash
python -m pytest tests/test_matcher.py
python -m pytest tests/test_api.py
```

---

