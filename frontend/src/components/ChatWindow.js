import React, { useEffect, useRef } from 'react';
import { Box, Typography, CircularProgress } from '@mui/material';
import ResultCard from './ResultCard';

// Renders the scrollable list of chat messages.
// messages: [{ role: 'user'|'assistant', text, result? }]
function ChatWindow({ messages, loading }) {
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  return (
    <Box sx={{ flexGrow: 1, overflowY: 'auto', px: 2, py: 3 }}>
      {messages.length === 0 && (
        <Box sx={{ textAlign: 'center', mt: 8, color: 'text.secondary' }}>
          <Typography variant="h6" gutterBottom>🌱 Crop Water Advisor</Typography>
          <Typography variant="body2">
            Tell me — in any language, by voice or text — what you are growing,
            where, the growth stage and the time of year. For example:
          </Typography>
          <Typography variant="body2" sx={{ mt: 1, fontStyle: 'italic' }}>
            “मैंने नासिक में प्याज लगाया है, अभी फूल आ रहे हैं, जून का महीना है।”
          </Typography>
        </Box>
      )}

      {messages.map((m, i) => {
        const isUser = m.role === 'user';
        return (
          <Box key={i} sx={{ display: 'flex', justifyContent: isUser ? 'flex-end' : 'flex-start', mb: 1.5 }}>
            <Box sx={{ maxWidth: '78%' }}>
              <Box sx={{
                px: 2, py: 1.25, borderRadius: 2,
                bgcolor: isUser ? '#2e7d32' : '#ffffff',
                color: isUser ? '#fff' : 'text.primary',
                border: isUser ? 'none' : '1px solid #e0e0e0',
                boxShadow: isUser ? 'none' : '0 1px 2px rgba(0,0,0,0.06)',
              }}>
                <Typography variant="body1" sx={{ whiteSpace: 'pre-line' }}>
                  {m.text}
                </Typography>
              </Box>
              {!isUser && m.result && <ResultCard result={m.result} />}
            </Box>
          </Box>
        );
      })}

      {loading && (
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, color: 'text.secondary', mb: 1.5 }}>
          <CircularProgress size={16} />
          <Typography variant="body2">Thinking…</Typography>
        </Box>
      )}
      <div ref={endRef} />
    </Box>
  );
}

export default ChatWindow;
