# CLAUDE.md

Guidance for working in this repo. The README is unusually accurate — trust it, but
this file is the fast-start summary.

## What this is

**Crop Water Advisor** — a conversational, multilingual farming assistant. A farmer
types or speaks (any Indian language or English); Gemini answers general farming
questions directly and, for irrigation queries, calls one tool that runs the FAO-56
arithmetic to compute exact water need. **ET₀ and Kc come from two trained ML
models; the Open-Meteo forecast supplies the weather only.** Conversations have
per-session memory.

```
ETc = ET0 × Kc            (ET0 from ML model, Kc from ML model)
NIR = max(ETc − rain, 0)  (rain from the forecast = effective rain)
1 mm depth over 1 ha = 10 m³ = 10,000 L
```

## Architecture — strict one-way dependency

```
app.py  ──►  chat.py  ──►  agro.py  ──►  ml/
(Flask)      (Gemini)      (FAO-56 math   (Kc + ET0 sklearn models;
                            + forecast)    knows nothing about web/LLM/agro)
```
Never make `agro.py` depend on Flask or the LLM, and never make `ml/` depend on
anything above it. Keep `app.py` free of business logic.

## Files

Backend (`backend/`, Python — Flask + LangChain + Gemini + scikit-learn):
- `ml/` — the two trained models and their training code. `crop_data.py` is the
  single source of truth for crops/Kc/features (Kc training source + `list_crops`).
  `generate_*_data.py` build CSVs (ET₀ from Open-Meteo *archive*, Kc from crop_data);
  `train_et0.py`/`train_kc.py` fit + save `models/*.pkl`; `predict.py` serves
  `predict_et0_daily(rows)` and `predict_kc(crop, stage, kc_override)`. Run training
  as modules from `backend/`: `python -m ml.train_et0`, etc.
  - **ET₀ model**: GradientBoosting, 7 weather features → Penman-Monteith ET₀, R²≈0.98.
  - **Kc model**: RandomForest (bootstrap=False so known crops reproduce the table
    exactly), one-hot crop+category + height + stage_idx. At runtime it's only ever
    asked about known crops — unknown crops take the `kc_override` path.
- `agro.py` — FAO-56 arithmetic + Open-Meteo **forecast (weather only)**; calls `ml/`.
  Data: `CROP_CALENDAR` (suitability), `MONTH_NAMES`. Key fn
  `compute_water_requirement_geo(...)` is the core calc; `get_weather_by_coords`
  fetches weather features then predicts ET₀ via `ml.predict` (`data_source='forecast+ml'`).
  **Falls back to 4.5 mm/day ET₀** if the API is unreachable. Unknown crops require a
  caller-supplied `kc_override`. (Kc tables/feature data now live in `ml/crop_data.py`.)
- `chat.py` — AI layer. Binds ONE tool `compute_water_requirement` to Gemini, runs an
  explicit tool loop (`_run_tool_loop`, max 4 iters). Per-session memory is the
  in-process `_sessions` dict (lost on restart, not shared across workers).
  `_language_directive()` detects the message's Unicode script and pins the reply
  language each turn. `transcribe()` sends audio to Gemini for voice input.
  `SYSTEM_INSTRUCTION` holds the prompt + language rule.
- `app.py` — thin HTTP. `POST /chat` (JSON `{session_id?, text}` OR multipart with
  `audio` file), `GET /status` (`{available: bool}`). Generates a uuid4 session_id if absent.

Frontend (`frontend/`, React + Material-UI):
- `src/App.js` — chat state (`messages`, `sessionId`, `loading`); `runTurn()` handles
  text + audio turns with optimistic user bubbles.
- `src/api.js` — axios to `http://localhost:5000` (hardcoded base URL).
- `src/components/` — `ChatWindow.js` (bubble list, auto-scroll), `MessageInput.js`
  (text + Send + mic via MediaRecorder → webm), `ResultCard.js` (FAO-56 numbers card).

## External services

- **Open-Meteo** Forecast (`api.open-meteo.com`, runtime weather) + Geocoding
  (`geocoding-api.open-meteo.com`) + Archive (`archive-api.open-meteo.com`, ET₀
  training data only) — no API key, free non-commercial.
- **Google Gemini** via LangChain — needs `GEMINI_API_KEY` in `backend/.env` (the only
  secret). Optional `GEMINI_MODEL`, default `gemini-2.5-flash`.

## Running

```bash
# backend (models are committed; app runs as-is)
cd backend && pip install -r requirements.txt && python app.py   # :5000
# retrain models (optional): python -m ml.generate_et0_data && python -m ml.train_et0
#                            python -m ml.generate_kc_data  && python -m ml.train_kc
# frontend
cd frontend && npm install && npm start                          # :3000
```

## Gotchas

- No test suite, no linter config. No CI.
- Git history is empty; the repo root is the user's home folder, so many unrelated
  files show as untracked — ignore them, work only under this project dir.
- ML run convention: always `python -m ml.<module>` from `backend/` (package imports
  like `from ml.crop_data import ...`), not `python ml/foo.py`.
- Train/predict **feature parity** is load-bearing: the ET₀ model's 7 features must
  exist in both the archive (training) and forecast (runtime) APIs. Don't add a
  feature to one without the other.
- The Kc model is fit with `bootstrap=False` on purpose — it's meant to reproduce the
  FAO-56 table for known crops, not smooth it. Don't "regularize" that away.
- `ml/data/*.csv` is git-ignored (regenerable); `ml/models/*.pkl` is committed so the
  app runs without retraining.
- `package.json` lists `chart.js` / `react-chartjs-2` but nothing charts — leftover deps.
- `gemini-2.5-flash` is a *thinking* model returning block-structured content;
  `_content_to_text()` extracts the visible answer. Don't assume `AIMessage.content`
  is a plain string.
- Never invent/alter the numbers the tool returns — the system prompt forbids it.
