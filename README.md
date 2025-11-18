# Tvara Technical Assessment

This repository contains solutions for three technical tasks covering DSA, API integration, and ML embeddings.

## Task A — DSA (LeetCode 142: Linked List Cycle II)

**Problem:** [Linked List Cycle II](https://leetcode.com/problems/linked-list-cycle-ii/)

**Solution:** `TASK_A/linked_list_cycle_II.py`

Implements Floyd's Cycle Detection Algorithm (Tortoise and Hare) to detect if a linked list has a cycle and return the node where the cycle begins.

**Key Logic:**
- Uses two pointers (slow and fast) to detect cycle existence
- Applies mathematical proof to find the cycle start node
- Includes detailed comments explaining the reasoning

## Task B — API Integration (Gemini 2.0 Flash)

**Endpoint:** `POST https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent`

**Documentation:** [Gemini API Docs](https://ai.google.dev/gemini-api/docs)

**Solution:** `TASK_B/gemini.py`

A clean, minimal implementation that:
- Exposes a simple interface to interact with Gemini 2.0 Flash API
- Accepts user prompts and forwards them to the API
- Returns formatted responses
- Supports debug mode for viewing raw API payloads

**Usage:**
```bash
cd TASK_B
python gemini.py
```

## Task C — Vectorization with Hugging Face

**Model:** [intfloat/e5-small-v2](https://huggingface.co/intfloat/e5-small-v2)

**Solution:** `TASK_C/mvp_embedding_search.py`

Implements semantic similarity search using sentence transformers:
- Downloads and loads the e5-small-v2 embedding model programmatically
- Extracts text from PDF documents
- Embeds sentences using the transformer model
- Performs similarity search to find the most relevant sentences for a given query

**Usage:**
```bash
cd TASK_C
python mvp_embedding_search.py --pdf test.pdf --query "What was the fox doing ?" --top_k 3
```

## Setup

### Prerequisites
- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/suryansh-sr-17/tvara-technical-assessment.git
cd tvara-technical-assessment

# Install dependencies (if requirements.txt exists)
pip install -r requirements.txt
```

### Dependencies
- `sentence-transformers` (Task C)
- `requests` (Task B)
- `PyPDF2` or `pdfplumber` (Task C, for PDF processing)

## Project Structure

```
.
├── TASK_A/
│   ├── linked_list_cycle_II.py
│   └── solution.pdf
├── TASK_B/
│   ├── gemini.py
│   └── output.png
├── TASK_C/
│   ├── mvp_embedding_search.py
│   ├── output.pdf
│   └── test.pdf
└── README.md
```

## Notes

- Task A includes comprehensive comments explaining the Floyd's Cycle Detection algorithm
- Task B uses a test API key (for demonstration purposes only)
- Task C demonstrates practical use of embedding models for semantic search

## Author

Suryansh SR

## License

This project is part of a technical assessment.
