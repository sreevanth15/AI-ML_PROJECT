# Customer Support Chatbot (NLP Retrieval-Based Dialog System)

## Problem Statement

Build a customer-help chatbot that answers common support questions quickly and consistently using NLP. The system should reduce repetitive workload for human agents while providing accurate, on-brand answers drawn from a curated knowledge base.

## NLP Approach

This project uses a **retrieval-based** NLP pipeline. Instead of generating new text, the bot retrieves the most relevant question from a knowledge base and returns its approved answer. This keeps responses factual and consistent.

## Agent Architecture

**Components**
- **User Interface:** Web chat UI for customers.
- **API Server:** Flask endpoint that receives messages and returns responses.
- **Knowledge Base:** `knowledge_base.csv` with approved question-answer pairs.
- **Retriever:** SentenceTransformer embeddings + cosine similarity.
- **Response Policy:** Exact match first, then best semantic match if above a threshold.

**Flow**
User -> Web UI -> Flask API -> Retriever -> Response Policy -> Answer

**Optional Extension (LLM/RAG)**
An LLM can be added as a generator to rephrase answers, but this project keeps responses strictly from the CSV to avoid hallucinations.

## Dialog System (Implementation)

The dialog system is a single-turn retrieval pipeline:
1. Normalize the user query.
2. Check for an exact match in the `question` column.
3. If no exact match, compute semantic similarity and select the best match.
4. If the best score is below a threshold, return an “I don’t know” message.
5. Otherwise, return the exact answer from the CSV.

This behavior is implemented in [app.py](app.py).

## Evaluation

**Offline Evaluation**
- Create a small test set of user queries with expected answers.
- Measure **Top-1 Accuracy**: proportion of queries that return the correct answer.
- Measure **Coverage**: proportion of queries above the similarity threshold.
- Track **Latency**: average response time per query.

**Qualitative Evaluation**
- Human review for correctness and helpfulness.
- Check consistency with company policy wording.

## Project Files

- [app.py](app.py) - Flask server and retrieval logic
- [knowledge_base.csv](knowledge_base.csv) - Approved Q/A pairs
- [templates/index.html](templates/index.html) - Web UI
- [static/style.css](static/style.css) - Styling

## How to Run

1. Install dependencies:
   ```bash
   pip install flask pandas sentence-transformers torch
   ```
2. Start the server:
   ```bash
   python app.py
   ```
3. Open the browser at `http://127.0.0.1:5000`.

## Future Improvements

- Add multi-turn context tracking.
- Expand the knowledge base with more scenarios.
- Add an LLM rephrasing layer behind a strict answer-approval filter.
