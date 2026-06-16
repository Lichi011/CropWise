# 🌾 Crop Water Advisor

A conversational, multilingual farming assistant. A farmer **types or speaks** —
in any Indian language (Hindi, Marathi, Kannada, Telugu, Tamil, Bengali…) or
English — describing what they grow, where, the growth stage and the time of
year. **Gemini** understands them, answers general farming questions directly,
and for irrigation queries calls a tool that runs the **FAO-56** method to
compute the crop's exact water need. The two physical quantities (ET₀ and Kc)
come from **trained ML models**; the **live Open-Meteo forecast supplies the
weather only**. The whole conversation has memory, so follow-up questions are
answered in context.

```
ETc = ET0 × Kc            (crop water requirement)
NIR = max(ETc − rain, 0)  (net irrigation need)
```

- **ET₀** (reference evapotranspiration) → **ML model** (`ml/et0_model`) predicting
  FAO-56 Penman-Monteith ET₀ from daily weather features (temp, humidity, wind,
  radiation). Trained on Open-Meteo *historical* `et0_fao_evapotranspiration`.
- **Kc** (crop coefficient) → **ML model** (`ml/kc_model`) predicting Kc from crop
  features (category, height) + growth stage; for crops it doesn't know, Gemini
  supplies a Kc.
- The Open-Meteo **forecast** is used **only** for the live weather (temperature,
  humidity, wind, radiation, rainfall) — no longer for ET₀.
- The AI layer handles language + advice; the agronomy is the two models + the
  deterministic FAO-56 arithmetic.

---

## 📁 Project structure

```
Weather Crop Analysis/
├── README.md                  ← this file
├── backend/                   Flask + LangChain (Python)
│   ├── app.py                 HTTP layer: the /chat and /status endpoints
│   ├── chat.py                Conversational AI layer (LangChain + Gemini + tool loop + memory)
│   ├── agro.py                FAO-56 arithmetic + Open-Meteo forecast; calls the ML models
│   ├── ml/                    The trained ML models (Kc + ET0) and their training code
│   │   ├── crop_data.py       FAO-56 crop table (Kc + features) — Kc training source
│   │   ├── generate_et0_data.py  Build ET0 dataset from Open-Meteo archive
│   │   ├── generate_kc_data.py   Build Kc dataset from crop_data.py
│   │   ├── train_et0.py / train_kc.py  Train + save the two models
│   │   ├── predict.py         Inference: predict_et0_daily(), predict_kc()
│   │   ├── data/              Generated training CSVs (git-ignored, regenerable)
│   │   └── models/            Saved et0_model.pkl / kc_model.pkl (committed)
│   ├── requirements.txt       Python dependencies
│   ├── .env                   Secrets (GEMINI_API_KEY) — not committed
│   └── .env.example           Template for .env
└── frontend/                  React + Material-UI (JavaScript)
    ├── public/index.html
    ├── package.json
    └── src/
        ├── index.js           React entry point
        ├── App.js             Chat screen: holds messages, session id, loading state
        ├── api.js             axios calls to the backend (/chat, /status)
        └── components/
            ├── ChatWindow.js  Scrollable message list (user/assistant bubbles)
            ├── MessageInput.js Text field + Send + mic (MediaRecorder)
            └── ResultCard.js  Compact FAO-56 numbers card under an assistant reply
```

---

## 🐍 The Python files (backend)

There are **three** Python files. The dependency direction is one-way:

```
app.py  ──imports──►  chat.py  ──imports──►  agro.py  ──imports──►  ml/
(HTTP)                (AI/LLM)               (FAO-56 math + weather)  (Kc + ET0 models)
```

`agro.py` knows nothing about the web or the LLM. `chat.py` knows about the LLM
and calls `agro.py`. `app.py` only knows about `chat.py`. `ml/` knows nothing
about any of them — it just trains and serves two regressors.

### 0. `ml/` — the trained models (Kc and ET0)

Two scikit-learn models replace what used to be a Kc lookup table and the API's
own ET₀. Both are trained offline; `agro.py` calls them through `ml/predict.py`.

- **ET₀ model** (`GradientBoostingRegressor`) — learns FAO-56 Penman-Monteith ET₀
  from 7 daily weather features (`temp_max/min/mean`, `rh_max/min`, `wind_max`,
  `radiation_sum`). Trained on ~9.5k days of Open-Meteo *archive* data across 13
  Indian climate zones, with the archive's `et0_fao_evapotranspiration` as the
  label. Test R² ≈ 0.98, MAE ≈ 0.16 mm/day. The forecast at runtime provides the
  exact same 7 features, so prediction matches training.
- **Kc model** (`RandomForestRegressor` in a one-hot pipeline) — predicts Kc from
  crop identity + category + height + growth-stage index. Trained on the FAO-56
  table in `crop_data.py` (20 crops × 4 stages). Fit tightly so known crops
  reproduce their published Kc; `category`/`height` give cross-crop signal.

**Train your own** (from `backend/`):
```bash
python -m ml.generate_et0_data   # pull archive weather + ET0  -> ml/data/et0_train.csv
python -m ml.train_et0           # fit + save ml/models/et0_model.pkl  (prints R²/MAE)
python -m ml.generate_kc_data    # build Kc rows from crop_data.py -> ml/data/kc_train.csv
python -m ml.train_kc            # fit + save ml/models/kc_model.pkl
```
Edit `ml/crop_data.py` (crops/Kc/features) or the `LOCATIONS`/date range in
`ml/generate_et0_data.py` to change the training data, then re-run the above.

### 1. `agro.py` — the FAO-56 arithmetic + weather

No Flask, no LLM. Talks to Open-Meteo for the **forecast only** and to `ml/` for
the predicted ET₀ and Kc.

**Data tables**
- `CROP_CALENDAR` — sowing/harvest months per crop, for suitability checks.
- `MONTH_NAMES` — 1-12 → month name.
- (Kc values + crop features now live in `ml/crop_data.py`, not here.)

**Functions**
| Function | What it does |
|---|---|
| `list_crops()` | Crops the Kc model knows (from `ml/crop_data.py`). Used by `chat.py` to build the system prompt. |
| `geocode_place(name)` | **Free-form place name → coordinates** via Open-Meteo's geocoding API. Returns `{name, state, country, lat, lon}` or `None`. No API key needed. |
| `get_season_for_month(month)` | Indian season label: Kharif / Rabi / Zaid. |
| `get_weather_by_coords(lat, lon, days=5)` | **Fetches the live forecast** (weather features only), then asks the **ET₀ model** to predict per-day ET₀. Returns total ET₀ (mm), total rainfall, avg temp/humidity, and a per-day breakdown (`data_source='forecast+ml'`). Falls back to a typical ET₀ (4.5 mm/day) if the API is unreachable. |
| `compute_water_requirement_geo(crop, lat, lon, stage, month, kc_override, days)` | **The core calculation.** Gets Kc from the **Kc model** (`source='ml_model'`, or `'model_supplied'` for unknown crops), gets weather + ML ET₀, computes `ETc = ET0×Kc` and `NIR = max(ETc − rain, 0)`, converts to litres / m³ per hectare, runs suitability, and returns one dict with `etc_mm`, `net_irrigation_mm/litres/cubic_meters`, `daily_forecast`, `suitability`, and `inputs` (kc, kc_source, et0, rainfall, temp, humidity, season, data_source). |
| `validate_crop_month(crop, month)` | Is this crop suitable in this month? Returns `(is_suitable, message, recommendation)`. Never blocks the calculation — advice only. |

**Features:** free-form geography, live forecast with graceful fallback, ML-predicted ET₀ + Kc, handles crops outside the table via a model-supplied Kc, agronomic-calendar suitability.

### 2. `chat.py` — the conversational AI layer (LangChain + Gemini)

Wraps `ChatGoogleGenerativeAI` (default model `gemini-2.5-flash`). LangChain does
**not** auto-run tools or store history, so this file implements both explicitly.

**Module state**
- `_MODEL` — model name (`GEMINI_MODEL` env, default `gemini-2.5-flash`).
- `_llm`, `_llm_with_tools` — lazily built model and its tool-bound variant.
- `_sessions` — `dict[session_id → list[messages]]`, the **conversation memory**.
- `SYSTEM_INSTRUCTION` — the prompt: general farming assistant + FAO-56 tool skill, the **language rule**, when to call the tool, and how to phrase the advisory.

**The tool**
- `compute_water_requirement(crop, place, growth_stage, month, kc=None)` — decorated with LangChain's `@tool`. This is the **only** function Gemini can call. It geocodes `place` (via `agro.geocode_place`), then runs `agro.compute_water_requirement_geo(...)`, attaches the resolved location, and returns the result dict (or `{"error": ...}` for the model to relay).

**Functions**
| Function | What it does |
|---|---|
| `is_available()` | True if a Gemini key is configured (`GEMINI_API_KEY`/`GOOGLE_API_KEY`). |
| `_get_llm()` | Lazily builds the model and binds the tool; returns `(llm, llm_with_tools)`. |
| `_language_directive(text)` | Detects the **script** of the user's message (Devanagari, Tamil, Telugu, … or Latin) and returns an instruction like `"Respond ONLY in English."` This pins the reply language each turn and beats "language momentum" from earlier replies. |
| `_get_or_create_session(id)` | Returns the session's message list, seeding it with the `SystemMessage` on first use. |
| `_content_to_text(content)` | Flattens an `AIMessage`'s content to plain text (thinking models like `gemini-2.5-flash` return a list of blocks, not a string). |
| `_run_tool_loop(messages)` | **The agent loop.** Invokes the tool-bound model; while it returns `tool_calls`, runs each tool, appends a `ToolMessage`, and re-invokes — until it produces a plain-text answer. Returns `(reply_text, last_tool_result)`. |
| `transcribe(audio_bytes, mime_type)` | Sends recorded **audio** to Gemini and returns the transcript in the original language (used to show the farmer's spoken words). |
| `handle_message(session_id, text, audio)` | **The single entry point** used by `app.py`. Transcribes audio if present, applies the language directive, appends the user turn to memory, runs the tool loop, and returns `{user_transcript, reply, result}`. |

**Features:** multilingual understanding + strict reply-language matching, voice (audio→text) input, general Q&A *and* precise FAO-56 calculation via one tool, per-session memory for contextual follow-ups, graceful messages when no key is set.

### 3. `app.py` — the Flask HTTP layer

Thin. Loads `.env` (with `override=True` so the file always wins over stale shell
vars), enables CORS, and exposes two endpoints. It contains **no business logic**
— it just adapts HTTP to `chat.handle_message`.

| Endpoint | Method | What it does |
|---|---|---|
| `/chat` | POST | Accepts JSON `{session_id?, text}` **or** multipart form (`session_id?`, `text?`, `audio` file). Generates a `session_id` (uuid4) if absent. Calls `chat.handle_message(...)`. Returns `{session_id, user_transcript, reply, result}`. |
| `/status` | GET | Returns `{available: bool}` — whether a Gemini key is configured. |

---

## ⚛️ The frontend files (React)

| File | Role |
|---|---|
| `src/index.js` | Mounts `<App/>` into the page. |
| `src/App.js` | Owns the chat state: `messages[]`, `sessionId`, `loading`. Has `runTurn()` which sends a message (text or audio), stores the returned `session_id`, and appends the user transcript + assistant reply (with any `result`) to `messages`. |
| `src/api.js` | `sendChatText(sessionId, text)` (JSON POST), `sendChatAudio(sessionId, blob)` (multipart POST), `getStatus()`. Base URL: `http://localhost:5000`. |
| `src/components/ChatWindow.js` | Renders the scrollable bubble list; auto-scrolls; shows a `ResultCard` under any assistant message that carries a `result`. |
| `src/components/MessageInput.js` | Text field + Send + **mic button**. The mic uses `navigator.mediaDevices.getUserMedia` + `MediaRecorder` to record `audio/webm`, then sends the Blob. |
| `src/components/ResultCard.js` | Compact card of the FAO-56 numbers (net irrigation mm/L/m³, ETc, Kc + source, ET₀, rainfall, temp, season, suitability). |

---

## 🔄 End-to-end data flow

### A. Text message
```
User types in MessageInput.js
   │  onSendText(text)
   ▼
App.js runTurn()  ──►  api.js sendChatText(sessionId, text)
   │                        │  POST http://localhost:5000/chat  {session_id, text}
   ▼                        ▼
                        app.py  /chat  (parses JSON, makes session_id if none)
                                │  chat.handle_message(session_id, text=...)
                                ▼
                        chat.py
                          1. _language_directive(text)         → pin reply language
                          2. _get_or_create_session(id)        → append HumanMessage (memory)
                          3. _run_tool_loop(messages):
                               llm_with_tools.invoke(messages)
                               ├─ general question? → returns text directly (NO tool)
                               └─ wants water need? → returns a tool_call
                                       │  compute_water_requirement(crop, place, stage, month, kc)
                                       ▼
                                 agro.geocode_place(place)            → lat/lon  (Open-Meteo geocoding)
                                 agro.compute_water_requirement_geo(…)
                                       └─ agro.get_weather_by_coords(lat,lon)  → ET0, rain (Open-Meteo forecast)
                                       └─ ETc = ET0×Kc ; NIR = max(ETc−rain,0)
                                       ▼  result dict (ToolMessage) re-fed to the model
                               llm.invoke(...) → final natural-language advisory
                          4. returns {user_transcript, reply, result}
                                ▼
                        app.py jsonify {session_id, user_transcript, reply, result}
   ▲                        │
   │  response              ▼
App.js appends user bubble + assistant bubble (+ ResultCard if result present)
   ▼
ChatWindow.js / ResultCard.js render it
```

### B. Voice message
Same as above, except `MessageInput.js` records audio → `api.js sendChatAudio` →
`app.py` passes the bytes to `chat.handle_message(..., audio=(bytes, mime))` →
`chat.transcribe()` turns it into text first; from there the flow is identical.
The transcript is returned as `user_transcript` so the farmer's own words appear
as their chat bubble.

### Memory / follow-ups
Every turn is appended to `_sessions[session_id]` in `chat.py`. Because the whole
message list is sent to Gemini each turn, a follow-up like *"and for 2 hectares?"*
or *"what about pests?"* is answered using the earlier context — the tool is only
called again if a detail (crop, place, stage, month) actually changed.

---

## 🌐 External services

| Service | Used by | API key? |
|---|---|---|
| **Open-Meteo Forecast** (`api.open-meteo.com`) | `agro.get_weather_by_coords` (weather features only) | ❌ None (free, non-commercial) |
| **Open-Meteo Archive** (`archive-api.open-meteo.com`) | `ml/generate_et0_data.py` (training data, offline) | ❌ None |
| **Open-Meteo Geocoding** (`geocoding-api.open-meteo.com`) | `agro.geocode_place` | ❌ None |
| **Google Gemini** (via LangChain) | `chat.py` | ✅ `GEMINI_API_KEY` in `backend/.env` |

The **only** secret the project needs is the Gemini key. (The Archive API is only
used when you regenerate the ET₀ training data, not at runtime.)

---

## 🚀 Running it

**Prerequisites:** Python 3.10+, Node.js 16+.

### 1. Backend
```bash
cd backend
pip install -r requirements.txt
# create .env from the template and add your key:
#   GEMINI_API_KEY=your_key_here        (get one at https://aistudio.google.com/apikey)
#   GEMINI_MODEL=gemini-2.5-flash       (optional)
# The trained models are committed, so the app runs as-is. To retrain them:
#   python -m ml.generate_et0_data && python -m ml.train_et0
#   python -m ml.generate_kc_data  && python -m ml.train_kc
python app.py            # serves http://localhost:5000
```

### 2. Frontend
```bash
cd frontend
npm install
npm start                # opens http://localhost:3000
```

Open **http://localhost:3000** and chat by text or mic.

### Try it
- *"What should I keep in mind while growing carrots?"* → general advice (no calculation).
- *"I planted onions in Nashik, they're flowering, it's mid-June"* → FAO-56 water need + advisory + result card.
- Follow up: *"and for 2 hectares?"* → answered from memory.
- Type or speak in Hindi/Marathi/Kannada → the reply comes back in that language.

---

## ⚙️ Notes & limits
- ET₀ is predicted from the **live ~5-day forecast**; a far-future planting month informs season/stage/suitability but not the forecast itself.
- The **ET₀ model** approximates Penman-Monteith (R² ≈ 0.98) rather than computing it exactly — a deliberate trade so ET₀ comes from a trained model, not the API.
- The **Kc model** reproduces the FAO-56 table for known crops and only really *generalises* via crop category; truly unknown crops still rely on a Gemini-supplied Kc.
- Conversation memory is an in-process dict (`_sessions`) — fine for single-process dev; not shared across multiple workers or restarts.
- `gemini-2.5-flash` is a *thinking* model; `_content_to_text()` extracts the visible answer from its block-structured output.
