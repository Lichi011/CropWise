import React, { useState, useEffect } from 'react';
import { Box, Typography, AppBar, Toolbar, Paper, Chip } from '@mui/material';
import ChatWindow from './components/ChatWindow';
import MessageInput from './components/MessageInput';
import { sendChatText, sendChatAudio, getStatus } from './api';

function App() {
  const [messages, setMessages] = useState([]); // {role, text, result?}
  const [sessionId, setSessionId] = useState(null);
  const [loading, setLoading] = useState(false);
  const [aiAvailable, setAiAvailable] = useState(true);

  useEffect(() => {
    getStatus().then((s) => setAiAvailable(s.available)).catch(() => {});
  }, []);

  // Shared handler for both text and audio turns.
  const runTurn = async (sender, optimisticUserText) => {
    setLoading(true);
    // For typed messages we can show the user bubble immediately.
    if (optimisticUserText) {
      setMessages((prev) => [...prev, { role: 'user', text: optimisticUserText }]);
    }
    try {
      const data = await sender();
      if (data.session_id) setSessionId(data.session_id);

      setMessages((prev) => {
        const next = [...prev];
        // For audio there was no optimistic bubble; add the transcript now.
        if (!optimisticUserText && data.user_transcript) {
          next.push({ role: 'user', text: data.user_transcript });
        }
        next.push({ role: 'assistant', text: data.reply, result: data.result || null });
        return next;
      });
    } catch (err) {
      setMessages((prev) => [...prev, {
        role: 'assistant',
        text: 'Sorry, I could not reach the server. Please check the backend is running.',
      }]);
    } finally {
      setLoading(false);
    }
  };

  const handleSendText = (text) => runTurn(() => sendChatText(sessionId, text), text);
  const handleSendAudio = (blob) => runTurn(() => sendChatAudio(sessionId, blob), null);

  return (
    <Box sx={{ height: '100vh', display: 'flex', flexDirection: 'column', bgcolor: '#f5f7f5' }}>
      <AppBar position="static" elevation={0} sx={{ bgcolor: '#2e7d32' }}>
        <Toolbar>
          <Typography variant="h6" fontWeight={700} sx={{ flexGrow: 1 }}>
            🌾 Crop Water Advisor
          </Typography>
          {!aiAvailable && (
            <Chip size="small" color="warning" label="AI not configured" />
          )}
        </Toolbar>
      </AppBar>

      <Paper
        elevation={0}
        sx={{
          flexGrow: 1, m: { xs: 0, sm: 2 }, display: 'flex', flexDirection: 'column',
          overflow: 'hidden', borderRadius: { xs: 0, sm: 3 }, bgcolor: '#fafafa',
        }}
      >
        <ChatWindow messages={messages} loading={loading} />
        <MessageInput
          onSendText={handleSendText}
          onSendAudio={handleSendAudio}
          disabled={loading}
        />
      </Paper>
    </Box>
  );
}

export default App;
