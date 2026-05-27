# Claims Chat Studio (Multilingual Damage-Report Chatbot)

## Slide 1: Title
- Claims Chat Studio: Multilingual Damage-Report Chatbot
- Retrieval-Based NLP System + Photo Upload
- Course: AIML Honors Project
- Team Members: [Add names]

## Slide 2: Motivation
- Damage claims need photos and quick triage
- Support teams repeat the same FAQs daily
- Instant answers reduce workload and improve response time

## Slide 3: Problem Statement
- Build a web chatbot for support + damage reports
- Retrieve accurate answers from a curated knowledge base
- Request/upload photos for damage assessment
- Enable human handoff and track usage analytics

## Slide 4: Dataset / Knowledge Base
- CSV with `question`, `answer`
- Optional multilingual columns: `answer_es`, `answer_hi`, `answer_fr`
- Covers orders, returns, payments, refunds, damage

## Slide 5: User Experience
- Multilingual toggle
- Quick action FAQ chips
- Damage-report CTA + upload zone
- Confidence label and status messages

## Slide 6: Architecture
- Web UI -> Flask API -> Retriever -> Response Policy
- Upload service stores photos locally
- Handoff endpoint creates a ticket log
- Analytics endpoint tracks usage

## Slide 7: NLP Retrieval
- SentenceTransformer embeddings
- Cosine similarity for matching
- Exact match first, then semantic match
- Threshold for out-of-domain queries

## Slide 8: Damage Workflow
- Detect damage keywords
- Request photo upload
- Save image, return confirmation
- Continue conversation for resolution

## Slide 9: Human Handoff
- Form collects name, email, order ID, issue
- Ticket ID generated and logged locally

## Slide 10: Analytics
- Total messages
- Unknown queries
- Photo uploads
- Human requests

## Slide 11: Implementation
- Python, Flask, pandas
- sentence-transformers + torch
- HTML/CSS/JS UI
- Local file storage for uploads and logs

## Slide 12: Evaluation Plan
- Top-1 Accuracy, Coverage, Latency
- Qualitative review for helpfulness
- Track unknowns to expand KB

## Slide 13: Limitations
- Single-turn only
- No image damage classification yet
- Local storage only (no DB)

## Slide 14: Future Work
- Add vision model for damage severity
- Database for claims and analytics
- Agent dashboard and multi-turn memory

## Slide 15: Conclusion
- Reliable, fast support with photo-based claims
- Local, lightweight, and exam-ready

## Slide 16: Q&A
- Thank you
