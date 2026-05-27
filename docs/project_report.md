# Claims Chat Studio: Multilingual Damage-Report Chatbot (Retrieval-Based)

## Abstract
This project delivers a web-based chatbot for customer support and damage reporting. It uses a retrieval-based NLP pipeline to return vetted FAQ answers, requests photo uploads for damage assessment, and supports human handoff. The system is lightweight, runs locally on a laptop, and tracks basic analytics for usage and coverage gaps.

## 1. Introduction
Support teams repeatedly handle questions about orders, returns, refunds, and damaged items. A fast retrieval-based chatbot reduces workload while keeping answers consistent. This project extends a standard FAQ bot with damage-report photo upload, multilingual UI, and human escalation.

## 2. Problem Statement
Design and implement a web chatbot that:
- Understands user questions in natural language.
- Retrieves the most relevant FAQ response from a knowledge base.
- Requests and stores damage photos locally.
- Allows handoff to a human agent when needed.
- Tracks usage metrics (messages, uploads, handoffs).

## 3. Objectives
- Build a curated knowledge base of support FAQs.
- Implement semantic retrieval with exact-match fallback.
- Provide a modern web UI with multilingual support.
- Add damage-report workflow with photo upload.
- Log analytics and handoff requests locally.

## 4. Dataset / Knowledge Base
The knowledge base is stored in `knowledge_base.csv` with columns:
- `question`: canonical support questions.
- `answer`: approved responses.
- Optional multilingual columns: `answer_es`, `answer_hi`, `answer_fr`.

Content covers:
- Orders and shipping
- Returns and refunds
- Payments and billing
- Damage reports
- Greetings and contact information

## 5. System Architecture
**Core Modules**
- **UI**: HTML/CSS/JS chat interface with quick actions.
- **API**: Flask server for chat, uploads, handoff, and analytics.
- **Retriever**: SentenceTransformer embeddings + cosine similarity.
- **Storage**: Local uploads folder + JSON logs.

**Flow**
User -> Web UI -> Flask API -> Retriever -> Response Policy -> Answer
User -> Upload endpoint -> Local storage -> Confirmation
User -> Handoff form -> Ticket log -> Confirmation

## 6. NLP Pipeline
1. Input normalization (trim, lowercase for exact match).
2. Exact match: return approved answer when matched.
3. Semantic match: compute cosine similarity against embedded questions.
4. Thresholding: fallback response when confidence is low.
5. Multilingual output: return `answer_xx` if available.

## 7. Damage-Report Workflow
- Detect damage intent using keyword rules.
- Prompt user to upload clear photos.
- Accept JPG/PNG/WEBP files up to 8MB.
- Store photos locally and return confirmation.

## 8. Human Handoff
- Form collects name, email, order ID, and issue summary.
- Ticket ID is generated and logged in a JSONL file.
- User receives a confirmation message with ticket ID.

## 9. Analytics
Local analytics include:
- Total messages
- Unknown queries
- Photo uploads
- Human handoff requests

These metrics help identify knowledge base gaps.

## 10. Implementation Details
- **Language**: Python
- **Libraries**: Flask, pandas, sentence-transformers, torch
- **Core files**:
  - `app.py`: API, retrieval logic, uploads, analytics
  - `knowledge_base.csv`: FAQ data
  - `templates/index.html`: UI
  - `static/style.css`: UI styling

## 11. Evaluation Plan
### 11.1 Offline Metrics
- Top-1 Accuracy
- Coverage above threshold
- Average response latency

### 11.2 Qualitative Metrics
- Response correctness and helpfulness
- User satisfaction in demo
- Reduction in unknown queries over time

## 12. Results (To Be Filled After Testing)
- Top-1 Accuracy: ____
- Coverage: ____
- Avg Latency: ____
- Notes: ____________________________

## 13. Limitations
- Single-turn only (no memory across turns).
- No image damage classification.
- Local storage only (no database or cloud).

## 14. Future Work
- Add vision model for damage severity estimation.
- Store claims and analytics in a database.
- Build an agent dashboard for support staff.
- Add multi-turn context handling.

## 15. Conclusion
Claims Chat Studio provides fast, consistent FAQ responses while supporting damage-report photo uploads and human escalation. The system is practical for local demos and can be extended with more data and advanced vision models.

## References
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.
- Hugging Face Sentence Transformers: https://www.sbert.net/
