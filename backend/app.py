"""
Flask backend for Weather Crop Analysis (conversational rebuild).

Three-file architecture:
    agro.py  - the FAO-56 agronomic engine (ETc = ET0 x Kc), location-agnostic
    chat.py  - the Gemini chat layer: understands voice/text in any language,
               calls the FAO-56 engine as a tool, keeps conversation memory
    app.py   - this file: the /chat HTTP endpoint wiring them to the React UI
"""

import uuid

from flask import Flask, jsonify, request
from flask_cors import CORS
from dotenv import load_dotenv

import chat

load_dotenv(override=True)  # read backend/.env (GEMINI_API_KEY, GEMINI_MODEL); .env wins over stale shell vars

app = Flask(__name__)
CORS(app)


@app.route('/chat', methods=['POST'])
def chat_endpoint():
    """One conversational turn.

    Accepts either:
      - multipart/form-data: fields `session_id` (optional), `text` (optional),
        and/or an `audio` file; or
      - application/json: {"session_id": ..., "text": ...}.

    Returns {session_id, user_transcript, reply, result}.
    """
    audio = None
    if request.content_type and 'multipart/form-data' in request.content_type:
        session_id = request.form.get('session_id') or str(uuid.uuid4())
        text = request.form.get('text') or None
        f = request.files.get('audio')
        if f is not None:
            audio = (f.read(), f.mimetype or 'audio/webm')
    else:
        data = request.get_json(silent=True) or {}
        session_id = data.get('session_id') or str(uuid.uuid4())
        text = data.get('text') or None

    if not text and audio is None:
        return jsonify({'error': 'Provide a text message or audio.'}), 400

    try:
        out = chat.handle_message(session_id, text=text, audio=audio)
        return jsonify({'session_id': session_id, **out})
    except Exception as e:
        print(f"/chat failed: {e}")
        return jsonify({'error': 'Chat failed', 'details': str(e)}), 500


@app.route('/status')
def status():
    """Whether the AI is configured (Gemini key present)."""
    return jsonify({'available': chat.is_available()})


if __name__ == '__main__':
    app.run(debug=True)
