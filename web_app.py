#!/usr/bin/env python3
"""
StudyAI v2 – FastAPI web backend
"""

import os
import sys
import json
import re
import asyncio
import uuid
import base64
from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import anthropic

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from studyai import StudyAI, run_tool_loop, PDF_URL

app = FastAPI(title="StudyAI v2")
app.mount("/static", StaticFiles(directory="static"), name="static")

sessions: dict[str, StudyAI] = {}


def get_ai(session_id: str) -> StudyAI:
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session nenájdená")
    return sessions[session_id]


def states_list(ai: StudyAI) -> list:
    out = []
    for i, t in enumerate(ai.topics):
        s = ai.states.get(t)
        if s:
            out.append({
                "topic": t,
                "confidence": s.confidence,
                "status": s.status,
                "accuracy": round(s.accuracy() * 100),
                "total_q": s.total_questions,
                "is_current": i == ai.current_topic_idx,
            })
    return out


# ── Models ────────────────────────────────────────────────────────────────────

class TopicsRequest(BaseModel):
    session_id: str
    topics: list[str] | None = None
    use_pdf: bool = False

class ChatRequest(BaseModel):
    session_id: str
    message: str

class StartRequest(BaseModel):
    session_id: str


# ── Streaming helper ──────────────────────────────────────────────────────────

async def stream_ai_response(ai: StudyAI, system: str):
    """Async generator: streams SSE chunks from Claude, saves to history."""
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    cached_system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]

    def run_sync():
        try:
            with ai.client.messages.stream(
                model=ai.model_tutor,
                max_tokens=1500,
                system=cached_system,
                messages=ai.history,
            ) as stream:
                for event in stream:
                    if event.type == "content_block_delta":
                        if event.delta.type == "text_delta":
                            asyncio.run_coroutine_threadsafe(
                                queue.put(event.delta.text), loop
                            )
        except anthropic.BadRequestError:
            resp = ai.client.messages.create(
                model=ai.model_tutor,
                max_tokens=1500,
                system=cached_system,
                messages=ai.history,
            )
            for block in resp.content:
                if block.type == "text":
                    asyncio.run_coroutine_threadsafe(queue.put(block.text), loop)
        except Exception as e:
            asyncio.run_coroutine_threadsafe(queue.put(f"\n[Chyba: {e}]"), loop)
        finally:
            asyncio.run_coroutine_threadsafe(queue.put(None), loop)

    loop.run_in_executor(None, run_sync)

    full = ""
    while True:
        chunk = await queue.get()
        if chunk is None:
            break
        full += chunk
        yield f"data: {json.dumps({'type': 'chunk', 'text': chunk})}\n\n"

    if full:
        ai.history.append({"role": "assistant", "content": full})
    if len(ai.history) > 14:
        ai.history = ai.history[:2] + ai.history[-12:]

    yield f"data: {json.dumps({'type': 'done', 'states': states_list(ai)})}\n\n"


SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.post("/api/session")
async def create_session():
    sid = str(uuid.uuid4())
    sessions[sid] = StudyAI()
    return {"session_id": sid}


@app.post("/api/topics")
async def set_topics(req: TopicsRequest):
    ai = get_ai(req.session_id)
    if req.use_pdf:
        topics = await asyncio.to_thread(ai.extract_topics_from_pdf, PDF_URL)
        if not topics:
            return {"success": False, "error": "PDF načítanie zlyhalo – skús manuálne"}
        ai.topics = topics
    elif req.topics:
        ai.topics = req.topics
    else:
        return {"success": False, "error": "Žiadne témy"}
    ai.init_states()
    return {"success": True, "topics": ai.topics}


@app.post("/api/upload_pdf")
async def upload_pdf(session_id: str = Form(...), files: list[UploadFile] = File(...)):
    ai = get_ai(session_id)
    pdf_files = [f for f in files if f.filename.lower().endswith(".pdf")]

    async def generate():
        if not pdf_files:
            yield f"data: {json.dumps({'type': 'error', 'msg': 'Žiadne PDF súbory'})}\n\n"
            return

        for i, f in enumerate(pdf_files):
            yield f"data: {json.dumps({'type': 'progress', 'file': f.filename, 'i': i+1, 'total': len(pdf_files)})}\n\n"
            content = await f.read()
            pdf_b64 = base64.b64encode(content).decode()
            topics = await asyncio.to_thread(ai.extract_from_uploaded_pdf, f.filename, pdf_b64)
            for t in topics:
                if t not in ai.topics:
                    ai.topics.append(t)
            yield f"data: {json.dumps({'type': 'done_file', 'file': f.filename, 'topics_found': len(topics)})}\n\n"

        if not ai.topics:
            yield f"data: {json.dumps({'type': 'error', 'msg': 'Nepodarilo sa extrahovať témy z PDF'})}\n\n"
            return

        ai.init_states()
        yield f"data: {json.dumps({'type': 'complete', 'topics': ai.topics})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/resources")
async def find_resources(session_id: str):
    ai = get_ai(session_id)

    async def generate():
        topics_to_search = ai.topics[:5]  # max 5, inak trvá večnosť
        for i, topic in enumerate(topics_to_search):
            yield f"data: {json.dumps({'type': 'progress', 'topic': topic, 'i': i+1, 'total': len(topics_to_search)})}\n\n"

            prompt = f"""Nájdi najlepšie vzdelávacie materiály pre tému: "{topic}"
Použi web_search a web_fetch. Hľadaj vysvetlenia, príklady, YouTube videá.
Odpovedz IBA JSON-om:
{{
  "key_points": ["bod1","bod2","bod3"],
  "sources": [{{"type":"web|video","url":"https://...","desc":"krátky popis"}}],
  "quick_summary": "2-3 vety o téme"
}}"""

            raw = await asyncio.to_thread(
                run_tool_loop,
                ai.client, ai.model_fast,
                [{"role": "user", "content": prompt}],
                StudyAI.TOOLS_SEARCH,
                2048,
            )

            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                try:
                    ai.resources[topic] = json.loads(m.group())
                except json.JSONDecodeError:
                    ai.resources[topic] = {"quick_summary": raw[:600]}
            else:
                ai.resources[topic] = {"quick_summary": raw[:600]}

            yield f"data: {json.dumps({'type': 'done_topic', 'topic': topic})}\n\n"

        yield f"data: {json.dumps({'type': 'complete'})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.get("/api/status/{session_id}")
async def get_status(session_id: str):
    ai = get_ai(session_id)
    return {"states": states_list(ai)}


@app.post("/api/chat/start")
async def chat_start(req: StartRequest):
    ai = get_ai(req.session_id)
    topic = ai._current_topic()
    kick = (
        f"Ahoj! Predstav sa v 1-2 vetách a stručne vymenuj 8 techník ktoré budeš používať "
        f"(po jednej vete každú). Potom okamžite začni s témou '{topic}' – "
        f"použij AKTÍVNE VYBAVOVANIE: opýtaj sa čo o tejto téme viem, "
        f"potom vysvetli s ASCII schémou a chunking-om (max 5 bodov). Skúška je o 2 dni!"
    )
    ai.history = [{"role": "user", "content": kick}]
    system = ai._build_system_prompt()
    return StreamingResponse(stream_ai_response(ai, system), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/chat")
async def chat(req: ChatRequest):
    ai = get_ai(req.session_id)
    message = req.message
    msg_lower = message.lower().strip()

    # Handle sidebar topic-click
    m_goto = re.match(r"goto:(\d+)", message)
    if m_goto:
        idx = min(int(m_goto.group(1)), len(ai.topics) - 1)
        ai.current_topic_idx = idx
        message = f"Prejdi na tému číslo {idx+1}: '{ai._current_topic()}'. Začni aktívnym vybavovaním."

    # Navigation
    elif msg_lower in ("ďalej", "dalej", "next"):
        ai.current_topic_idx = min(ai.current_topic_idx + 1, len(ai.topics) - 1)
    elif msg_lower in ("späť", "spat", "back"):
        ai.current_topic_idx = max(ai.current_topic_idx - 1, 0)
    elif msg_lower in ("slabé", "slabe"):
        sorted_t = ai.sorted_topics_by_priority()
        if sorted_t:
            ai.current_topic_idx = ai.topics.index(sorted_t[0])

    # SM-2 confidence update
    m_konf = re.match(r"konf\s+([1-5])", msg_lower)
    if m_konf:
        score = int(m_konf.group(1))
        topic = ai._current_topic()
        if topic in ai.states:
            ai.states[topic].update_sm2(score)

    ai.history.append({"role": "user", "content": message})
    system = ai._build_system_prompt()
    return StreamingResponse(stream_ai_response(ai, system), media_type="text/event-stream", headers=SSE_HEADERS)


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8091))
    uvicorn.run("web_app:app", host="0.0.0.0", port=port, reload=False)
