import React, { useState, useRef } from 'react';
import { Box, TextField, IconButton, Tooltip } from '@mui/material';
import SendIcon from '@mui/icons-material/Send';
import MicIcon from '@mui/icons-material/Mic';
import StopIcon from '@mui/icons-material/Stop';

// Text field + send button + mic (record -> webm Blob).
// Props: onSendText(text), onSendAudio(blob), disabled
function MessageInput({ onSendText, onSendAudio, disabled }) {
  const [text, setText] = useState('');
  const [recording, setRecording] = useState(false);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);

  const submitText = () => {
    const t = text.trim();
    if (!t || disabled) return;
    onSendText(t);
    setText('');
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submitText();
    }
  };

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];
      recorder.ondataavailable = (e) => { if (e.data.size > 0) chunksRef.current.push(e.data); };
      recorder.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || 'audio/webm' });
        stream.getTracks().forEach((t) => t.stop());
        if (blob.size > 0) onSendAudio(blob);
      };
      recorder.start();
      recorderRef.current = recorder;
      setRecording(true);
    } catch (err) {
      alert('Could not access the microphone. Please allow mic permission.');
    }
  };

  const stopRecording = () => {
    recorderRef.current?.stop();
    setRecording(false);
  };

  return (
    <Box sx={{ display: 'flex', alignItems: 'flex-end', gap: 1, p: 2, borderTop: '1px solid #e0e0e0', bgcolor: '#fff' }}>
      <TextField
        fullWidth
        multiline
        maxRows={4}
        size="small"
        placeholder={recording ? 'Recording… click stop when done' : 'Type in any language, or use the mic…'}
        value={text}
        disabled={disabled || recording}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={handleKeyDown}
      />
      <Tooltip title={recording ? 'Stop & send' : 'Speak'}>
        <span>
          <IconButton
            color={recording ? 'error' : 'success'}
            onClick={recording ? stopRecording : startRecording}
            disabled={disabled && !recording}
          >
            {recording ? <StopIcon /> : <MicIcon />}
          </IconButton>
        </span>
      </Tooltip>
      <Tooltip title="Send">
        <span>
          <IconButton color="success" onClick={submitText} disabled={disabled || recording || !text.trim()}>
            <SendIcon />
          </IconButton>
        </span>
      </Tooltip>
    </Box>
  );
}

export default MessageInput;
