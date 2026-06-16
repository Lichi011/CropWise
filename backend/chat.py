"""
chat.py - the conversational AI layer, built on LangChain.

A farmer talks (by voice or text), in any Indian language, about what they grow,
the growth stage, the timing and the place. A LangChain ChatGoogleGenerativeAI
model understands/translates that, and - when it has enough detail - calls one
tool, compute_water_requirement(), which runs the deterministic FAO-56 engine in
agro.py (Open-Meteo geocoding + forecast -> ETc = ET0 x Kc). The model then
explains the result in the farmer's own language.

LangChain does not auto-run tools or keep history for us, so this module does
both explicitly:
  - a tool loop drives bind_tools() until the model stops asking for tools;
  - a per-session list of messages is the conversation memory, so follow-up
    questions are answered in context.

If no GEMINI_API_KEY is configured, is_available() is False and /chat returns a
clear message instead of crashing.
"""

import os
import re
import json
import base64

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, ToolMessage,
)
from langchain_core.tools import tool

import agro

_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
_llm = None             # base chat model
_llm_with_tools = None  # model with the FAO-56 tool bound
_sessions = {}          # session_id -> [BaseMessage, ...]  (conversation memory)


def is_available():
    """True if a Gemini key is configured."""
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def _get_llm():
    global _llm, _llm_with_tools
    if _llm is None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return None, None
        _llm = ChatGoogleGenerativeAI(
            model=_MODEL, google_api_key=api_key, temperature=0.3,
        )
        _llm_with_tools = _llm.bind_tools([compute_water_requirement])
    return _llm, _llm_with_tools


# --- The single tool the model can call ------------------------------------
@tool
def compute_water_requirement(crop: str, place: str, growth_stage: str,
                              month: int, kc: float = None) -> dict:
    """Compute the crop's net irrigation water requirement using the FAO-56
    method (ETc = ET0 x Kc) for a real location and the live weather forecast.

    Args:
        crop: Crop name in English, e.g. "Wheat", "Tomato", "Onion".
        place: Town/village/city name to locate the farm, e.g. "Nashik".
        growth_stage: One of "Germination", "Vegetative", "Flowering", "Maturity".
        month: Month number 1-12 for the growing/sowing period.
        kc: FAO-56 crop coefficient for this crop at this stage. Provide ONLY for
            crops not in the standard table; omit for standard crops.

    Returns:
        A dict with the irrigation numbers, the inputs used, and crop-month
        suitability. On a lookup failure it returns {"error": "..."} which you
        should relay to the farmer and ask for a correction.
    """
    geo = agro.geocode_place(place)
    if not geo:
        return {"error": f"Could not find the location '{place}'. "
                         f"Ask the farmer for a nearby town or district name."}
    try:
        result = agro.compute_water_requirement_geo(
            crop=crop, lat=geo['lat'], lon=geo['lon'],
            stage=growth_stage, month=month, kc_override=kc,
        )
    except ValueError as e:
        return {"error": str(e)}

    result['location'] = geo  # resolved name/state/country/lat/lon
    return result


_KNOWN_CROPS = ", ".join(agro.list_crops())

SYSTEM_INSTRUCTION = f"""You are a friendly, knowledgeable farming assistant for
Indian farmers. You help with anything related to crops and agriculture - sowing
and harvesting, soil and fertiliser, pests and diseases, weather, varieties, and
general "how to grow" guidance - AND you have a special skill: computing a crop's
exact irrigation water need from the live weather forecast (the FAO-56 method,
via the tool below).

Answer general crop/farming questions directly and helpfully from your own
knowledge - do NOT refuse them. Only the precise water-requirement numbers come
from the tool. Politely decline only topics with nothing to do with farming.

The farmer may write or speak in ANY Indian language (Hindi, Marathi, Kannada,
Telugu, Tamil, Bengali, etc.) or in English.

LANGUAGE RULE (very important): ALWAYS reply in the EXACT same language and script
the farmer used in their latest message. If they wrote in English, reply ONLY in
English. If they wrote in Hindi, reply in Hindi. If Marathi, reply in Marathi, and
so on. Do NOT default to Hindi. Do NOT switch languages on your own. Match the
farmer's language every single turn.

WHEN THE FARMER WANTS THE WATER / IRRIGATION REQUIREMENT, you need four things:
  1. the crop,
  2. the place (town/village/district),
  3. the growth stage (Germination, Vegetative, Flowering, or Maturity),
  4. the month / time of the growing season.
If any of these is missing, ask the farmer for it in a short, friendly way - do
not guess. (For purely general questions, you do NOT need these - just answer.)

When you have all four, call the tool `compute_water_requirement`.
- For crops in this standard list, do NOT pass `kc` (we use published FAO-56
  values): {_KNOWN_CROPS}.
- For ANY other crop, pass an appropriate FAO-56 crop coefficient `kc` for that
  crop at the given growth stage.
- Map vague timing ("last week", "mid June") to a month number 1-12.

After the tool returns, give a SHORT, practical advisory in the farmer's language:
- State the net irrigation need in plain terms (mm and litres or m3 per hectare).
- Suggest skipping irrigation on forecast days with meaningful rain, and how to
  split the rest.
- Flag heat or high-humidity disease risk if the numbers suggest it.
- If the tool reports the crop is not suitable for that month, gently mention it
  and the recommended period.
- NEVER invent or change the numbers the tool returned.

For follow-up questions, use the conversation so far and the figures already
computed; only call the tool again if a detail (crop, place, stage, month) changed.
Keep replies concise and avoid markdown headings."""


# Unicode script ranges -> language directive, to pin the reply language each
# turn (beats conversation "momentum" where the model copies an earlier reply's
# language). Devanagari covers Hindi & Marathi, so we don't over-name those.
_SCRIPT_RANGES = [
    ("Bengali", 0x0980, 0x09FF),
    ("Gurmukhi (Punjabi)", 0x0A00, 0x0A7F),
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F),
    ("Odia", 0x0B00, 0x0B7F),
    ("Devanagari (the user's exact language, e.g. Hindi or Marathi)", 0x0900, 0x097F),
]


def _language_directive(text):
    """Return a short instruction pinning the reply language to the script the
    user actually typed. Defaults to English when the text is Latin script."""
    for name, lo, hi in _SCRIPT_RANGES:
        if any(lo <= ord(ch) <= hi for ch in text):
            return f"Respond ONLY in {name}."
    if re.search(r"[A-Za-z]", text):
        return "Respond ONLY in English."
    return None


def _get_or_create_session(session_id):
    msgs = _sessions.get(session_id)
    if msgs is None:
        msgs = [SystemMessage(content=SYSTEM_INSTRUCTION)]
        _sessions[session_id] = msgs
    return msgs


# Tool name -> callable, for the tool loop.
_TOOLS = {compute_water_requirement.name: compute_water_requirement}


def _content_to_text(content):
    """Extract plain text from an AIMessage's content. Thinking models (e.g.
    gemini-2.5-flash) return a list of content blocks rather than a string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p)
    return str(content)


def _run_tool_loop(messages, max_iters=4):
    """Invoke the model, run any tool calls it asks for, and repeat until it
    returns a plain text answer. Mutates `messages` (the session memory).
    Returns (reply_text, last_result_dict_or_None)."""
    _, llm_with_tools = _get_llm()
    last_result = None

    ai = llm_with_tools.invoke(messages)
    messages.append(ai)

    iters = 0
    while getattr(ai, "tool_calls", None) and iters < max_iters:
        for tc in ai.tool_calls:
            fn = _TOOLS.get(tc["name"])
            result = fn.invoke(tc["args"]) if fn else {"error": f"Unknown tool {tc['name']}"}
            if isinstance(result, dict) and "error" not in result:
                last_result = result
            messages.append(ToolMessage(
                content=json.dumps(result, default=str),
                tool_call_id=tc["id"],
            ))
        ai = llm_with_tools.invoke(messages)
        messages.append(ai)
        iters += 1

    return _content_to_text(ai.content).strip(), last_result


def transcribe(audio_bytes, mime_type):
    """Transcribe spoken audio to text, preserving the original language, so the
    farmer's own words can be shown in the chat. Returns text or None."""
    llm, _ = _get_llm()
    if llm is None:
        return None
    try:
        b64 = base64.b64encode(audio_bytes).decode("utf-8")
        msg = HumanMessage(content=[
            {"type": "text", "text": "Transcribe this audio exactly, in the same "
             "language that is spoken. Return only the transcript text, nothing else."},
            {"type": "media", "data": b64, "mime_type": mime_type},
        ])
        resp = llm.invoke([msg])
        return _content_to_text(resp.content).strip() or None
    except Exception as e:
        print(f"Transcription failed: {e}")
        return None


def handle_message(session_id, text=None, audio=None):
    """Drive one conversational turn.

    `audio`, if given, is a (bytes, mime_type) tuple; it is transcribed first and
    the transcript is used as the farmer's message. Returns a dict:
        {user_transcript, reply, result}
    where `result` is the FAO-56 tool output produced this turn (or None)."""
    if not is_available():
        return {
            'user_transcript': text,
            'reply': "AI is not configured. Please set GEMINI_API_KEY in backend/.env.",
            'result': None,
        }

    user_transcript = text
    if audio is not None:
        audio_bytes, mime_type = audio
        user_transcript = transcribe(audio_bytes, mime_type)
        if not user_transcript:
            return {
                'user_transcript': None,
                'reply': "Sorry, I couldn't understand the audio. Please try again or type your message.",
                'result': None,
            }

    if not user_transcript:
        return {'user_transcript': None, 'reply': "Please say or type something.", 'result': None}

    messages = _get_or_create_session(session_id)
    # Pin the reply language to the script the user typed THIS turn. The directive
    # lives only in the model-facing message, not in the transcript shown to the user.
    directive = _language_directive(user_transcript)
    content = f"{user_transcript}\n\n[{directive}]" if directive else user_transcript
    messages.append(HumanMessage(content=content))

    try:
        reply, result = _run_tool_loop(messages)
    except Exception as e:
        print(f"Chat turn failed: {e}")
        return {'user_transcript': user_transcript,
                'reply': "Sorry, something went wrong. Please try again.",
                'result': None}

    return {
        'user_transcript': user_transcript,
        'reply': reply or "(no reply)",
        'result': result,
    }
