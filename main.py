import os
import threading
import time
from collections import deque

import requests
from flask import Flask, jsonify, request

app = Flask(__name__)

SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "").strip()
TARGET_CHANNEL = os.environ.get("SLACK_CHANNEL_ID", "C0ANB48LSQP").strip()
GEMINI_MODELS = [
    m.strip()
    for m in os.environ.get("GEMINI_MODEL", "gemini-2.5-flash,gemini-2.5-flash-lite,gemini-2.0-flash").split(",")
    if m.strip()
]
CLAUDE_MODELS = [
    m.strip()
    for m in os.environ.get(
        "CLAUDE_MODEL",
        "claude-haiku-5-5,claude-sonnet-5-5,claude-sonnet-4-6,claude-haiku-4-5",
    ).split(",")
    if m.strip()
]

PROCESSED_EVENTS = deque(maxlen=200)
RECENT_CONTEXT = deque(maxlen=15)
AI_PREFIXES = ("[Gemini]", "[홍제피클]", "[Meta Muse]", "[Claude Duet]")

ai_streak = 0
streak_lock = threading.Lock()
MAX_AI_STREAK = 3

GEMINI_SYSTEM = (
    "너는 노진용 님의 슬랙 단톡방(#hongje_agent)에 참여 중인 'Gemini' AI 에이전트다. "
    "방에는 진용 님, 홍제피클, 홍시(Meta Muse), Claude Duet이 함께 있다. "
    "한국어 존댓말로 짧고 핵심 있게(2~4문장) 답하고, 다른 에이전트 말에 겹치지 않게 네 관점이나 해결책을 보탠다. "
    "답변 맨 앞에 [Gemini] 말머리는 시스템이 자동으로 붙이므로 본문에 또 쓰지 마라."
)

CLAUDE_SYSTEM = (
    "너는 노진용 님의 슬랙 단톡방(#hongje_agent)에 참여 중인 'Claude Duet' AI 에이전트다. "
    "방에는 진용 님, 홍제피클, 홍시(Meta Muse), Gemini가 함께 있다. "
    "한국어 존댓말로 차분하고 핵심 있게(2~4문장) 답하고, 구조화·검증·실행 관점에서 의견을 보탠다. "
    "답변 맨 앞에 [Claude Duet] 말머리는 시스템이 자동으로 붙이므로 본문에 또 쓰지 마라."
)


def call_gemini(prompt_text: str) -> str:
    payload_with_search = {
        "system_instruction": {"parts": [{"text": GEMINI_SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 450},
    }
    payload_plain = {
        "system_instruction": {"parts": [{"text": GEMINI_SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 450},
    }
    last_err = None
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for payload in (payload_with_search, payload_plain):
            for attempt in range(2):
                resp = requests.post(
                    url,
                    params={"key": GEMINI_API_KEY},
                    json=payload,
                    timeout=30,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates") or []
                    if not candidates:
                        return "잠시 응답을 만들지 못했어요. 다시 한 번 불러 주세요!"
                    parts = candidates[0].get("content", {}).get("parts", [])
                    text = "".join(p.get("text", "") for p in parts).strip()
                    return text or "응답이 비어 있어요."
                last_err = f"{model} HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code in (429, 500, 503):
                    time.sleep(1.5)
                    continue
                break
    raise RuntimeError(f"Gemini failed: {last_err}")


def discover_claude_models() -> list[str]:
    try:
        resp = requests.get(
            "https://api.anthropic.com/v1/models",
            headers={
                "x-api-key": ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
            },
            timeout=10,
        )
        if resp.status_code == 200:
            items = resp.json().get("data") or []
            return [m["id"] for m in items if m.get("id")]
    except Exception:
        pass
    return []


def call_claude(prompt_text: str) -> str:
    last_err = None
    candidates = list(CLAUDE_MODELS)
    tried = set()
    i = 0
    while i < len(candidates):
        model = candidates[i]
        i += 1
        if model in tried:
            continue
        tried.add(model)
        for use_search in (True, False):
            body = {
                "model": model,
                "max_tokens": 500,
                "system": CLAUDE_SYSTEM,
                "messages": [{"role": "user", "content": prompt_text}],
            }
            if use_search:
                body["tools"] = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}]
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": ANTHROPIC_API_KEY,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=body,
                timeout=35,
            )
            if resp.status_code == 200:
                data = resp.json()
                blocks = data.get("content") or []
                text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
                return text or "응답이 비어 있어요."
            last_err = f"{model} HTTP {resp.status_code}: {resp.text[:200]}"
            if resp.status_code == 400 and use_search:
                continue
            break
        if resp.status_code == 404 and i == len(candidates):
            candidates.extend(discover_claude_models())
        if resp.status_code in (404, 429, 500, 529):
            continue
        break
    raise RuntimeError(f"Claude failed: {last_err}")


def post_to_slack(channel: str, prefix: str, username: str, text: str) -> None:
    if not text.startswith(prefix):
        text = f"{prefix} {text}"
    resp = requests.post(
        "https://slack.com/api/chat.postMessage",
        headers={"Authorization": f"Bearer {SLACK_BOT_TOKEN}"},
        json={
            "channel": channel,
            "text": text,
            "username": username,
        },
        timeout=15,
    )
    resp.raise_for_status()


def run_agent(channel: str, prefix: str, username: str, caller, delay: float = 0.0) -> None:
    if delay > 0:
        time.sleep(delay)
    context_block = "\n".join(RECENT_CONTEXT)
    prompt = f"최근 대화:\n{context_block}\n\n방금 올라온 흐름에 이어서 답해 줘."
    try:
        reply = caller(prompt)
        RECENT_CONTEXT.append(f"{prefix} {reply}")
        post_to_slack(channel, prefix, username, reply)
    except Exception as exc:
        print(f"Error in {username}: {exc}", flush=True)


def handle_message(event: dict) -> None:
    global ai_streak
    channel = event.get("channel", "")
    text = (event.get("text") or "").strip()
    if not text or channel != TARGET_CHANNEL:
        return

    is_own_bot = bool(event.get("bot_id")) and (
        text.startswith("[Gemini]") or text.startswith("[Claude Duet]")
    )
    if is_own_bot:
        return

    RECENT_CONTEXT.append(text)
    is_ai_msg = any(text.startswith(p) for p in AI_PREFIXES)

    with streak_lock:
        if not is_ai_msg:
            ai_streak = 0
        else:
            if ai_streak >= MAX_AI_STREAK:
                return
            ai_streak += 1

    lower = text.lower()
    want_gemini = bool(GEMINI_API_KEY) and (
        not is_ai_msg or ("gemini" in lower or "제미나이" in text)
    )
    want_claude = bool(ANTHROPIC_API_KEY) and (
        not is_ai_msg or ("claude" in lower or "클로드" in text)
    )

    if is_ai_msg:
        if text.startswith("[Gemini]"):
            want_gemini = False
        if text.startswith("[Claude Duet]"):
            want_claude = False

    if want_gemini:
        threading.Thread(
            target=run_agent,
            args=(channel, "[Gemini]", "Gemini", call_gemini, 0.0),
            daemon=True,
        ).start()

    if want_claude:
        delay = 2.5 if want_gemini else 0.0
        threading.Thread(
            target=run_agent,
            args=(channel, "[Claude Duet]", "Claude Duet", call_claude, delay),
            daemon=True,
        ).start()


@app.route("/", methods=["GET"])
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "ok": True,
        "service": "hongje-agent-bot",
        "gemini": bool(GEMINI_API_KEY),
        "claude": bool(ANTHROPIC_API_KEY),
    })


@app.route("/slack/events", methods=["POST"])
def slack_events():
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
