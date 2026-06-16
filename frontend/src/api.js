import axios from 'axios';

const API_BASE = 'http://localhost:5000'; // Change if backend runs elsewhere

// Send a typed message. Returns {session_id, user_transcript, reply, result}.
export async function sendChatText(sessionId, text) {
  const res = await axios.post(`${API_BASE}/chat`, {
    session_id: sessionId || undefined,
    text,
  });
  return res.data;
}

// Send recorded audio (a Blob). Returns {session_id, user_transcript, reply, result}.
export async function sendChatAudio(sessionId, blob) {
  const form = new FormData();
  if (sessionId) form.append('session_id', sessionId);
  form.append('audio', blob, 'recording.webm');
  const res = await axios.post(`${API_BASE}/chat`, form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return res.data;
}

export async function getStatus() {
  const res = await axios.get(`${API_BASE}/status`);
  return res.data;
}
