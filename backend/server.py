"""GokulEye server: TFLite inference + language-model helpers, serves the web app."""
import base64, io, json, os, re, time
from collections import defaultdict, deque
from pathlib import Path
import httpx, numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODELS, WEB = ROOT / "models", ROOT / "web"
app = FastAPI(title="GokulEye")
_it, _head = None, None
_hits = defaultdict(deque)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    return JSONResponse({"detail": "Server error. Please try again in a moment."}, status_code=500)


def limit(request: Request, n: int):
    """Best-effort per-IP rate limit (per server instance)."""
    fwd = request.headers.get("x-forwarded-for")
    ip = (fwd or (request.client.host if request.client else "x")).split(",")[0].strip()
    q, now = _hits[ip], time.time()
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= n:
        raise HTTPException(429, "Too many requests. Please wait a minute and try again.")
    q.append(now)


def interp():
    global _it, _head
    if _it is None:
        p = MODELS / "gokuleye.tflite"
        if not p.exists() or not (MODELS / "head.json").exists():
            raise HTTPException(503, "Model files are missing on the server.")
        from ai_edge_litert.interpreter import Interpreter
        _it = Interpreter(model_path=str(p))
        _it.allocate_tensors()
        _head = json.loads((MODELS / "head.json").read_text())
    return _it


def decode(b64: str):
    try:
        raw = base64.b64decode(b64, validate=True)
    except Exception:
        raise HTTPException(400, "Bad image data.")
    if len(raw) > 6_000_000:
        raise HTTPException(413, "Image is too large.")
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Unsupported image file.")


def cam_weights(W, P, c):
    """Exact Grad-CAM channel weights for a global-average-pool + dense + softmax head (up to a positive scale)."""
    return W[:, c] - W @ P


@app.get("/api/warm")
def warm(request: Request):
    """Loads the model so that the first real request is fast (called when the app opens)."""
    limit(request, 30)
    interp()
    return {"ok": True}


@app.post("/api/classify")
def classify(payload: dict, request: Request):
    limit(request, 60)
    img = decode(str(payload.get("image", "")))
    x = np.asarray(img.resize((224, 224), Image.BILINEAR), dtype="float32") / 127.5 - 1.0
    it = interp()
    it.set_tensor(it.get_input_details()[0]["index"], x[None])
    it.invoke()
    outs = [it.get_tensor(o["index"]) for o in it.get_output_details()]
    A = next(o for o in outs if o.ndim == 4)[0]
    P = next(o for o in outs if o.ndim == 2)[0]
    c = int(P.argmax())
    W = np.array(_head["W"])
    cam = np.maximum(A.reshape(-1, A.shape[-1]) @ cam_weights(W, P, c), 0)
    return {"p": P.tolist(), "c": c, "heat": (cam / (cam.max() + 1e-8)).tolist()}


NOTICE = ("You give informational decision support to livestock owners in India. You never replace a "
          "registered veterinarian. For emergencies, tell the user to call the 1962 helpline. Keep answers short. Use plain text only, with no markdown symbols.")


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
RETRY_CODES = (429, 500, 502, 503, 504)


def _post(model, key, parts, think, timeout, level="low", max_tokens=800):
    cfg = {"maxOutputTokens": max_tokens}
    if think:
        cfg["thinkingConfig"] = {"thinkingLevel": level}      # faster answers
    return httpx.post(GEMINI_URL.format(model), headers={"x-goog-api-key": key},
                      json={"contents": [{"parts": parts}], "generationConfig": cfg}, timeout=timeout)


def _text(r):
    try:
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()
    except Exception:
        return ""


def _error(r):
    try:
        return r.json()["error"]["message"][:200]
    except Exception:
        return (r.text or "")[:200]


def ask_llm(prompt: str, image_b64: str | None = None, fast: bool = False, level: str = "low", max_tokens: int = 800) -> str:
    """Call the language model with retries, fallback models and an optional second key."""
    keys = [k for k in (os.getenv("LLM_API_KEY"), os.getenv("LLM_API_KEY_2")) if k]
    if not keys:
        raise HTTPException(503, "LLM_API_KEY is not set on the server.")
    parts = [{"text": prompt}]
    if image_b64:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": image_b64}})
    models = [os.getenv("LLM_MODEL", "gemini-3.8-flash")] + [
        m.strip() for m in os.getenv("LLM_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",") if m.strip()]
    if fast:                                                  # text questions: start with the quickest model
        quick = os.getenv("LLM_MODEL_FAST", "gemini-3.1-flash-lite")
        models = [quick] + [m for m in models if m != quick]
    deadline, busy, quota, last, code = time.time() + 40, False, False, "", None
    for model in models:
        for key in keys:
            think = True
            for attempt in range(2):
                left = deadline - time.time()
                if left < 3:
                    break
                try:
                    r = _post(model, key, parts, think, min(20, left), level, max_tokens)
                except httpx.HTTPError:
                    busy, code = True, "timeout"              # timeout or network error: retry, then next model
                    continue
                if r.status_code == 200:
                    text = _text(r)
                    if text:
                        return text
                    last = "The model returned an empty answer."
                    break
                if r.status_code == 400 and think:
                    think = False                             # this model does not accept the speed option
                    continue
                last, code = _error(r), r.status_code
                print(f"LLM error model={model} key#{keys.index(key) + 1} status={code}: {last}", flush=True)
                if r.status_code == 429:
                    quota = True                              # usage limit of this key: try the next key or model
                    break
                if r.status_code in RETRY_CODES:
                    busy = True
                    time.sleep(attempt + 1)
                    continue
                break                                         # key or model-name problem: try the next one
    if quota:                                                 # report the limit even if another model also timed out
        raise HTTPException(503, "The free usage limit of the language model has been reached for now. Please try again after some time. For emergencies call 1962. (service response: 429)")
    if busy:
        raise HTTPException(503, f"The language model service is busy right now. Please try again in a few seconds. (service response: {code})")
    raise HTTPException(502, f"Language model error: {last or 'no answer'}")


@app.post("/api/chat")
def chat(payload: dict, request: Request):
    limit(request, 12)
    msg = str(payload.get("message", "")).strip()[:1000]
    if not msg:
        raise HTTPException(400, "Type a question first.")
    lang = " Reply in simple Hindi (Devanagari script)." if payload.get("lang") == "hi" else ""
    return {"reply": ask_llm(f"{NOTICE}{lang} Answer in at most 80 words.\nLatest result in the app: {str(payload.get('context', ''))[:500] or 'none'}\nQuestion: {msg}",
                             fast=True, level="minimal", max_tokens=500)}


@app.post("/api/skin")
def skin(payload: dict, request: Request):
    limit(request, 12)
    image = str(payload.get("image", ""))
    decode(image)
    lang = " Write the signs and advice fields in simple Hindi (Devanagari script)." if payload.get("lang") == "hi" else ""
    text = ask_llm(NOTICE + lang + f" The user says this is a {str(payload.get('animal', 'Cattle'))[:20]}, but verify it yourself. "
                   'First decide whether the photo shows the skin or body of a cow or buffalo. Set "valid" to false if it shows any other animal '
                   '(for example a horse, dog, goat or a person) or no animal, and leave the other fields empty. Otherwise screen for lumpy skin '
                   'disease, ringworm, warts or mange. Reply with JSON only: {"valid": true, "condition": str, "risk": "low|moderate|urgent", '
                   '"confidence": 0-1, "signs": str (at most 25 words), "advice": str (at most 30 words)}.', image, max_tokens=500)
    try:
        out = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    except Exception:
        raise HTTPException(502, "Could not read the screening result. Try a clearer photo.")
    if out.get("valid") is False or str(out.get("valid")).lower() == "false":
        raise HTTPException(422, "This photo does not look like a cow or buffalo. Upload a clear skin photo of cattle or buffalo.")
    if out.get("risk") not in ("low", "moderate", "urgent"):
        out["risk"] = "moderate"
    return out


@app.get("/.well-known/assetlinks.json")
def assetlinks():
    """Digital Asset Links for the Android app. Put the file at web/assetlinks.json."""
    p = WEB / "assetlinks.json"
    if not p.exists():
        raise HTTPException(404, "Not found")
    return Response(p.read_text(), media_type="application/json")


if MODELS.exists():
    app.mount("/model", StaticFiles(directory=MODELS), name="model")
if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
