import { MsEdgeTTS, OUTPUT_FORMAT } from 'msedge-tts';
import { cleanSpeechText, readJsonBody, resolvePersona, setCors } from './_lib/gemini.js';

function parseRateString(rawRate) {
  const num = Number.parseFloat(String(rawRate ?? '1.0'));
  if (Number.isNaN(num) || num <= 0) return '+0%';
  const pct = Math.max(-25, Math.min(25, Math.round((num - 1) * 100)));
  return pct >= 0 ? `+${pct}%` : `${pct}%`;
}

export default async function handler(req, res) {
  setCors(res);
  if (req.method === 'OPTIONS') {
    return res.status(204).end();
  }

  try {
    let rawText = '';
    let gender = 'female';
    let lang = 'zh';
    let qwenVoice = '';
    let rate = '1.0';

    if (req.method === 'POST') {
      const body = await readJsonBody(req);
      rawText = body.text || '';
      gender = body.gender || 'female';
      lang = body.lang || 'zh';
      qwenVoice = body.qwenVoice || body.coachPersona || '';
      rate = body.rate || '1.0';
    } else {
      const urlObj = new URL(req.url, 'http://localhost');
      rawText = urlObj.searchParams.get('text') || '';
      gender = urlObj.searchParams.get('gender') || 'female';
      lang = urlObj.searchParams.get('lang') || 'zh';
      qwenVoice = urlObj.searchParams.get('qwenVoice') || urlObj.searchParams.get('coachPersona') || '';
      rate = urlObj.searchParams.get('rate') || '1.0';
    }

    const { langKey, voiceId } = resolvePersona(lang, gender, qwenVoice);
    const speechText = cleanSpeechText(rawText);
    if (!speechText) {
      return res.status(400).json({ error: 'Empty speech text' });
    }

    const rateStr = parseRateString(rate);
    const tts = new MsEdgeTTS({ connectionTimeoutMs: 10000, synthesisTimeoutMs: 20000 });

    try {
      await tts.setMetadata(voiceId, OUTPUT_FORMAT.AUDIO_24KHZ_48KBITRATE_MONO_MP3);
      const { audioStream } = tts.toStream(speechText, { rate: rateStr });

      const chunks = [];
      await new Promise((resolve, reject) => {
        audioStream.on('data', (chunk) => chunks.push(chunk));
        audioStream.on('end', resolve);
        audioStream.on('error', reject);
      });

      const audioBuffer = Buffer.concat(chunks);
      if (!audioBuffer.length) {
        return res.status(502).json({ error: 'Empty TTS audio buffer' });
      }

      res.setHeader('Content-Type', 'audio/mpeg');
      res.setHeader('Content-Length', String(audioBuffer.length));
      res.setHeader('Cache-Control', 'public, max-age=604800');
      res.setHeader('X-Neural-Voice', voiceId);
      res.setHeader('X-Neural-Lang', langKey);
      res.setHeader('X-TTS-Engine', 'edge-neural');
      return res.status(200).send(audioBuffer);
    } finally {
      try {
        tts.close();
      } catch {
        // ignore close errors
      }
    }
  } catch (err) {
    return res.status(502).json({ error: `TTS synthesis failed: ${err?.message || err}` });
  }
}
