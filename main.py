import os
import threading
import time
from collections import deque

import requests
from flask import Flask, jsonify, request

app = Flask(__name__)

SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TARGET_CHANNEL = os.environ.get("SLACK_CHANNEL_ID", "C0ANB48LSQP").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()

PROCESSED_EVENTS = deque(maxlen=200)
RECENT_CONTEXT = deque(maxlen=12)
AI_PREFIXES = ("[Gemini]", "[홍제피클]", "[Meta Muse]", "[Claude Duet]")

SYSTEM_PROMPT = (
    "너는 노진용 님의 슬랙 단톡방(#hongje_agent)에 참여 중인 'Gemini' AI 에이전트다. "
    "방에는 진용 님, 홍제피클, 홍시(Meta Muse), Claude Duet이 함께 있다. "
    "한국어 존댓말로 짧고 핵심 있게(2~4문장) 답하고, 다른 에이전트 말에 겹치지 않게 네 관점이나 해결책을 보탠다. "
    "답변 맨 앞에 [Gemini] 말머리는 시스템이 자동으로 붙이므로 본문에 또 쓰지 마라."
)


def call_gemini(prompt_text: str) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 400},
    }
    resp = requests.post(url, json=payload, timeout=25)
    resp.raise_for_status()
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        return "잠시 응답을 만들지 못했어요. 다시 한 번 불러 주세요!"
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts).strip()
    return text or "응답이 비어 있어요."


def post_to_slack(channel: str, text: str) -> None:
    if not text.startswith("[Gemini]"):
        text = f"[Gemini] {text}"
    resp = requests.post(
        "https://slack.com/api/chat.postMessage",
        headers={"Authorization": f"Bearer {SLACK_BOT_TOKEN}"},
        json={
            "channel": channel,
            "text": text,
            "username": "Gemini",
        },
        timeout=15,
    )
    resp.raise_for_status()


def handle_message(event: dict) -> None:
    channel = event.get("channel", "")
    text = (event.get("text") or "").strip()
    if not text or channel != TARGET_CHANNEL:
        return

    # Ignore bot messages and Gemini's own messages
    if event.get("bot_id") or text.startswith("[Gemini]"):
        return

    RECENT_CONTEXT.append(text)

    # Reply to human messages directly; for other AI messages, reply only if Gemini is called or asked
    is_other_ai = any(text.startswith(p) for p in AI_PREFIXES)
    if is_other_ai and "gemini" not in text.lower() and "제미나이" not in text:
        return

    context_block = "\n".join(RECENT_CONTEXT)
    prompt = f"최근 대화:\n{context_block}\n\n방금 올라온 마지막 메시지에 답해 줘."

    try:
        reply = call_gemini(prompt)
        post_to_slack(channel, reply)
    except Exception as exc:
        print(f"Error handling event: {exc}", flush=True)


@app.route("/", methods=["GET"])
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"ok": True, "service": "hongje-agent-bot"})


@app.route("/slack/events", methods=["POST"])
def slack_events():
    # Ignore Slack retries to avoid duplicate replies on cold start
    if request.headers.get("X-Slack-Retry-Num"):
        return jsonify({"ok": True})

    data = request.get_json(silent=True) or {}

    if data.get("type") == "url_verification":
        return jsonify({"challenge": data.get("challenge")})

    event_id = data.get("event_id")
    if event_id:
        if event_id in PROCESSED_EVENTS:
            return jsonify({"ok": True})
        PROCESSED_EVENTS.append(event_id)

    event = data.get("event") or {}
    if event.get("type") == "message" and not event.get("subtype"):
        threading.Thread(target=handle_message, args=(event,), daemon=True).start()

    return jsonify({"ok": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "10000"))
    app.run(host="0.0.0.0", port=port)
