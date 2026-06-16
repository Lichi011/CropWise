import React from 'react';
import { Box, Typography, Grid, Divider } from '@mui/material';

// Compact card showing the FAO-56 numbers returned by the /chat tool call.
function ResultCard({ result }) {
  if (!result) return null;
  const inp = result.inputs || {};
  const loc = result.location || {};
  const placeLabel = [loc.name, loc.state, loc.country].filter(Boolean).join(', ');

  const stat = (label, value) => (
    <Grid item xs={6} sm={4}>
      <Typography variant="caption" color="text.secondary">{label}</Typography>
      <Typography variant="body2" fontWeight={600}>{value}</Typography>
    </Grid>
  );

  return (
    <Box sx={{ mt: 1, p: 2, bgcolor: '#f1f8e9', borderRadius: 2, border: '1px solid #a5d6a7' }}>
      <Typography variant="subtitle2" color="success.main" gutterBottom>
        🌾 FAO-56 result — {result.crop} ({result.stage}){placeLabel ? ` · ${placeLabel}` : ''}
      </Typography>
      <Grid container spacing={1.5}>
        {stat('Net irrigation', `${result.net_irrigation_mm} mm`)}
        {stat('Per hectare', `${(result.net_irrigation_litres_per_ha || 0).toLocaleString()} L`)}
        {stat('Per hectare', `${(result.net_irrigation_cubic_meters_per_ha || 0).toLocaleString()} m³`)}
        {stat('Crop need ETc', `${result.etc_mm} mm`)}
        {stat(`Kc (${inp.kc_source === 'fao56_table' ? 'FAO-56' : 'estimated'})`, inp.kc)}
        {stat('ET₀ (forecast)', `${inp.et0_mm} mm`)}
        {stat('Rainfall', `${inp.rainfall_mm} mm`)}
        {stat('Avg temp', `${inp.temperature_c} °C`)}
        {stat('Season', inp.season)}
      </Grid>
      <Divider sx={{ my: 1 }} />
      <Typography variant="caption" color="text.secondary">
        {inp.data_source === 'forecast'
          ? `Live ${result.days}-day forecast (ET₀ from Open-Meteo)`
          : '📊 Historical average (forecast unavailable)'}
        {result.suitability && result.suitability.is_suitable === false
          ? ` · ⚠️ ${result.suitability.message}` : ''}
      </Typography>
    </Box>
  );
}

export default ResultCard;
