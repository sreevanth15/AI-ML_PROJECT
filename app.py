from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import os
import json
import uuid
import threading
from datetime import datetime
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
LANGUAGES = {"en", "es", "hi", "fr"}

SYSTEM_MESSAGES = {
    "en": {
        "no_answer": "I'm sorry, I don't have an answer to that question.",
        "upload_received": "Thanks! I received the photo and added it to your damage report.",
        "handoff_received": "Your request was sent to a human agent. A support ticket was created.",
        "photo_request": "Please upload clear photos of the damage so I can proceed.",
    },
    "es": {
        "no_answer": "Lo siento, no tengo una respuesta para esa pregunta.",
        "upload_received": "Gracias. Recibi la foto y la agregue a tu reporte de dano.",
        "handoff_received": "Tu solicitud fue enviada a un agente humano. Se creo un ticket.",
        "photo_request": "Sube fotos claras del dano para poder continuar.",
    },
    "hi": {
        "no_answer": "Maaf kijiye, mere paas iska jawab nahi hai.",
        "upload_received": "Dhanyavaad. Maine photo prapt kar liya aur report me jod diya.",
        "handoff_received": "Aapka request human agent ko bhej diya gaya hai. Ticket ban gaya hai.",
        "photo_request": "Kripya nuksan ki saaf photos upload karein.",
    },
    "fr": {
        "no_answer": "Desole, je n'ai pas de reponse a cette question.",
        "upload_received": "Merci. J'ai recu la photo et je l'ai ajoutee au dossier.",
        "handoff_received": "Votre demande a ete envoyee a un agent humain. Un ticket a ete cree.",
        "photo_request": "Veuillez televerser des photos claires des dommages.",
    },
}

ANALYTICS_PATH = os.path.join(DATA_DIR, "analytics.json")
HANDOFF_PATH = os.path.join(DATA_DIR, "handoff_requests.jsonl")
MESSAGE_LOG_PATH = os.path.join(DATA_DIR, "message_log.jsonl")

analytics_lock = threading.Lock()


class RetrievalChatbot:
    def __init__(self, knowledge_base_path, retriever_model_name=None):
        model_name = retriever_model_name or os.getenv(
            "RETRIEVER_MODEL",
            "paraphrase-multilingual-MiniLM-L12-v2",
        )
        print("Loading retriever model...")
        self.knowledge_base = pd.read_csv(knowledge_base_path).fillna("")
        self.retriever = SentenceTransformer(model_name)
        print("Encoding knowledge base questions for retriever...")
        self.question_embeddings = self.retriever.encode(
            self.knowledge_base["question"].tolist(),
            convert_to_tensor=True,
        )
        print("Retriever setup complete.")

    def _pick_answer(self, row, language):
        if language != "en":
            lang_column = f"answer_{language}"
            if lang_column in row and str(row.get(lang_column, "")).strip():
                return str(row[lang_column])
        return str(row["answer"])

    def get_response(self, user_query, language):
        query_text = user_query.strip()
        query_lower = query_text.lower()
        direct_match = self.knowledge_base["question"].str.lower() == query_lower

        if direct_match.any():
            row = self.knowledge_base.loc[direct_match].iloc[0]
            return {
                "answer": self._pick_answer(row, language),
                "matched_question": str(row["question"]),
                "score": 1.0,
                "unknown": False,
            }

        query_embedding = self.retriever.encode(query_text, convert_to_tensor=True)
        cos_scores = util.pytorch_cos_sim(query_embedding, self.question_embeddings)[0]
        best_match_idx = int(torch.argmax(cos_scores))
        best_score = float(cos_scores[best_match_idx])

        if best_score < 0.35:
            return {
                "answer": SYSTEM_MESSAGES[language]["no_answer"],
                "matched_question": "",
                "score": best_score,
                "unknown": True,
            }

        row = self.knowledge_base.iloc[best_match_idx]
        return {
            "answer": self._pick_answer(row, language),
            "matched_question": str(row["question"]),
            "score": best_score,
            "unknown": False,
        }


def _load_analytics():
    if not os.path.exists(ANALYTICS_PATH):
        return {
            "total_messages": 0,
            "unknown_messages": 0,
            "uploads": 0,
            "handoffs": 0,
            "language_counts": {},
            "top_matches": {},
        }
    try:
        with open(ANALYTICS_PATH, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return {
            "total_messages": 0,
            "unknown_messages": 0,
            "uploads": 0,
            "handoffs": 0,
            "language_counts": {},
            "top_matches": {},
        }


def _save_analytics(snapshot):
    with open(ANALYTICS_PATH, "w", encoding="utf-8") as handle:
        json.dump(snapshot, handle, indent=2)


def _log_json_line(path, payload):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def _allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _confidence_label(score):
    if score >= 0.7:
        return "high"
    if score >= 0.5:
        return "medium"
    return "low"


def _detect_action(message):
    lowered = message.lower()
    damage_keywords = [
        "damage",
        "damaged",
        "broken",
        "cracked",
        "leak",
        "scratched",
        "ruined",
        "defective",
    ]
    if any(keyword in lowered for keyword in damage_keywords):
        return "request_photo"
    return ""


def _safe_language(language):
    if language in LANGUAGES:
        return language
    return "en"


analytics = _load_analytics()
chatbot = RetrievalChatbot("knowledge_base.csv")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/get_response", methods=["POST"])
def get_bot_response():
    payload = request.get_json(silent=True) or {}
    user_text = str(payload.get("message", "")).strip()
    language = _safe_language(payload.get("language", "en"))

    if not user_text:
        return jsonify({"response": SYSTEM_MESSAGES[language]["no_answer"]}), 400

    response = chatbot.get_response(user_text, language)
    action = _detect_action(user_text)
    confidence = _confidence_label(response["score"])

    with analytics_lock:
        analytics["total_messages"] += 1
        analytics["language_counts"][language] = analytics["language_counts"].get(language, 0) + 1
        if response["unknown"]:
            analytics["unknown_messages"] += 1
        if response["matched_question"]:
            key = response["matched_question"]
            analytics["top_matches"][key] = analytics["top_matches"].get(key, 0) + 1
        _save_analytics(analytics)

    _log_json_line(
        MESSAGE_LOG_PATH,
        {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "message": user_text,
            "language": language,
            "matched_question": response["matched_question"],
            "score": response["score"],
        },
    )

    return jsonify(
        {
            "response": response["answer"],
            "matched_question": response["matched_question"],
            "score": response["score"],
            "confidence": confidence,
            "action": action,
            "photo_request": SYSTEM_MESSAGES[language]["photo_request"],
        }
    )


@app.route("/faqs", methods=["GET"])
def get_faqs():
    limit = int(request.args.get("limit", 8))
    limit = max(1, min(limit, 12))
    faqs = chatbot.knowledge_base["question"].head(limit).tolist()
    return jsonify({"faqs": faqs})


@app.route("/upload_photo", methods=["POST"])
def upload_photo():
    language = _safe_language(request.form.get("language", "en"))
    if "photo" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    photo = request.files["photo"]
    if photo.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not _allowed_file(photo.filename):
        return jsonify({"error": "Unsupported file type"}), 400

    safe_name = secure_filename(photo.filename)
    extension = safe_name.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{extension}"
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    photo.save(file_path)

    with analytics_lock:
        analytics["uploads"] += 1
        _save_analytics(analytics)

    return jsonify(
        {
            "message": SYSTEM_MESSAGES[language]["upload_received"],
            "file_url": f"/uploads/{filename}",
        }
    )


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/handoff", methods=["POST"])
def handoff():
    payload = request.get_json(silent=True) or {}
    language = _safe_language(payload.get("language", "en"))
    ticket_id = f"H{uuid.uuid4().hex[:8].upper()}"
    record = {
        "ticket_id": ticket_id,
        "name": str(payload.get("name", "")),
        "email": str(payload.get("email", "")),
        "order_id": str(payload.get("order_id", "")),
        "issue": str(payload.get("issue", "")),
        "language": language,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }

    _log_json_line(HANDOFF_PATH, record)

    with analytics_lock:
        analytics["handoffs"] += 1
        _save_analytics(analytics)

    return jsonify(
        {
            "ticket_id": ticket_id,
            "message": SYSTEM_MESSAGES[language]["handoff_received"],
        }
    )


@app.route("/analytics", methods=["GET"])
def get_analytics():
    with analytics_lock:
        return jsonify(analytics)


if __name__ == "__main__":
    app.run(debug=True)
