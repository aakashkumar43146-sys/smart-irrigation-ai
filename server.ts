import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.use(express.json({ limit: '1mb' }));

const VALID_SOIL_TYPES = new Set(['sandy', 'clay', 'loamy']);

const localizedAdvisorySchema = {
  type: Type.OBJECT,
  properties: {
    verdictTitle: {
      type: Type.STRING,
      description:
        'Short, clear verdict headline (e.g. "Irrigation Recommended Today", "Monitor Soil Moisture", "No Irrigation Needed Right Now").',
    },
    verdictSummary: {
      type: Type.STRING,
      description:
        'Two clear sentences explaining why irrigation is or is not needed based on crop, soil water-holding behavior, temperature, and moisture percentage.',
    },
    waterRequirementEstimate: {
      type: Type.STRING,
      description:
        'Clearly labeled indicative estimate range in mm depth and approximate liters per acre (e.g. "Estimated 25–35 mm (approx. 1.0–1.4 lakh L/acre, indicative)"). If no irrigation is needed, state "0 mm — No watering needed currently".',
    },
    waterRequirementNote: {
      type: Type.STRING,
      description:
        'Brief note clarifying that this figure is an indicative estimate and varies with crop stage, rainfall, evapotranspiration, and drip vs. surface irrigation method.',
    },
    bestTimeToIrrigate: {
      type: Type.STRING,
      description:
        'Specific recommended time window suited to Indian field conditions (e.g. "Early Morning (5:30 AM – 8:00 AM)" or "Pause watering; re-check moisture tomorrow morning").',
    },
    bestTimeReason: {
      type: Type.STRING,
      description:
        'One to two sentences explaining why this window minimizes evaporation loss and prevents thermal stress at the given temperature.',
    },
    waterSavingTips: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description:
        '3 to 4 practical, actionable water-saving tips suited to Indian farms and the given soil type and crop.',
    },
    cropCareRecommendations: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description:
        '3 to 4 practical crop care recommendations tailored to the specific crop, soil moisture, and ambient temperature.',
    },
    disclaimer: {
      type: Type.STRING,
      description:
        'Clear disclaimer stating that water quantities are indicative AI estimates and actual requirements depend on crop growth stage, local weather/rainfall, and soil depth.',
    },
  },
  required: [
    'verdictTitle',
    'verdictSummary',
    'waterRequirementEstimate',
    'waterRequirementNote',
    'bestTimeToIrrigate',
    'bestTimeReason',
    'waterSavingTips',
    'cropCareRecommendations',
    'disclaimer',
  ],
};

const irrigationResponseSchema = {
  type: Type.OBJECT,
  properties: {
    irrigationNeeded: {
      type: Type.STRING,
      enum: ['yes', 'monitor', 'no'],
      description:
        'Whether irrigation is needed now ("yes"), should be monitored closely for watering within 24-48 hours ("monitor"), or is not needed now ("no").',
    },
    urgencyLevel: {
      type: Type.STRING,
      enum: ['high', 'moderate', 'low'],
      description: 'Urgency level for action.',
    },
    estimatedWaterMmMin: {
      type: Type.NUMBER,
      description:
        'Lower bound of indicative estimated irrigation depth in millimeters (0 if irrigationNeeded is "no").',
    },
    estimatedWaterMmMax: {
      type: Type.NUMBER,
      description:
        'Upper bound of indicative estimated irrigation depth in millimeters (0 if irrigationNeeded is "no").',
    },
    en: localizedAdvisorySchema,
    hi: {
      ...localizedAdvisorySchema,
      description:
        'The same advisory written in natural, easy-to-understand Indian agricultural Hindi (Devanagari script) suitable for Indian farmers.',
    },
  },
  required: [
    'irrigationNeeded',
    'urgencyLevel',
    'estimatedWaterMmMin',
    'estimatedWaterMmMax',
    'en',
    'hi',
  ],
};

function getGeminiClient() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function generateWithRetry<T>(fn: () => Promise<T>, maxRetries = 2): Promise<T> {
  let lastError: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await fn();
    } catch (error: unknown) {
      lastError = error;
      const status =
        typeof error === 'object' && error !== null && 'status' in error
          ? Number((error as { status?: number }).status)
          : 0;
      const isRetryable = status === 429 || status >= 500 || status === 0;
      if (!isRetryable || attempt === maxRetries) {
        throw error;
      }
      await new Promise((resolve) => setTimeout(resolve, 600 * Math.pow(2, attempt)));
    }
  }
  throw lastError;
}

app.get('/api/health', (_req, res) => {
  res.json({ status: 'ok' });
});

app.post('/api/analyze-irrigation', async (req, res) => {
  try {
    const body = req.body ?? {};
    const cropName = typeof body.cropName === 'string' ? body.cropName.trim() : '';
    const soilType = typeof body.soilType === 'string' ? body.soilType.toLowerCase().trim() : '';
    const temperatureC = Number(body.temperatureC);
    const soilMoisturePct = Number(body.soilMoisturePct);
    const farmerName = typeof body.farmerName === 'string' ? body.farmerName.trim().slice(0, 80) : '';
    const location = typeof body.location === 'string' ? body.location.trim().slice(0, 100) : '';

    if (!cropName || cropName.length > 80) {
      res.status(400).json({
        error: 'Please enter a valid crop name (1 to 80 characters).',
        errorHi: 'कृपया सही फसल का नाम दर्ज करें (1 से 80 अक्षर)।',
      });
      return;
    }

    if (!VALID_SOIL_TYPES.has(soilType)) {
      res.status(400).json({
        error: 'Soil type must be Sandy, Clay, or Loamy.',
        errorHi: 'मिट्टी का प्रकार रेतीली (Sandy), चिकनी (Clay), या दोमट (Loamy) होना चाहिए।',
      });
      return;
    }

    if (!Number.isFinite(temperatureC) || temperatureC < -10 || temperatureC > 60) {
      res.status(400).json({
        error: 'Temperature must be a valid number between -10°C and 60°C.',
        errorHi: 'तापमान -10°C से 60°C के बीच एक सही संख्या होना चाहिए।',
      });
      return;
    }

    if (!Number.isFinite(soilMoisturePct) || soilMoisturePct < 0 || soilMoisturePct > 100) {
      res.status(400).json({
        error: 'Soil moisture must be between 0% and 100%.',
        errorHi: 'मिट्टी की नमी 0% से 100% के बीच होनी चाहिए।',
      });
      return;
    }

    const ai = getGeminiClient();
    if (!ai) {
      res.status(500).json({
        error: 'Gemini API key is not configured on the server. Please check Settings > Secrets.',
        errorHi: 'सर्वर पर Gemini API कुंजी कॉन्फ़िगर नहीं है। कृपया Settings > Secrets जांचें।',
      });
      return;
    }

    const systemInstruction = `You are a senior Indian agricultural irrigation scientist and agronomist advising farmers across India.
Analyze the farmer's field readings accurately and responsibly.

CRITICAL AGRONOMY & SAFETY RULES:
1. NEVER give misleadingly exact or guaranteed water volumes. ALWAYS label water quantities clearly as indicative estimated ranges (in mm depth and approximate liters per acre, noting 1 mm over 1 acre ≈ 4,047 liters).
2. Always account for soil hydraulics:
   - Sandy soil (रेतीली): Low water-holding capacity, drains quickly. Needs smaller, more frequent applications; avoid heavy flooding.
   - Clay soil (चिकनी): High water-holding capacity, slow infiltration, waterlogging risk if moisture is already high. Needs careful drainage and moderate depths.
   - Loamy soil (दोमट): Balanced retention and aeration; ideal moisture management around field capacity.
3. Account for crop water sensitivity (e.g., paddy/rice tolerates/needs higher moisture than chickpea, mustard, cotton, or wheat; vegetables like tomato/onion need steady moderate moisture without waterlogging).
4. Account for Indian temperatures: above 34°C increases evapotranspiration significantly—strongly recommend early morning (5:00–8:00 AM) or late evening (after 5:30 PM) watering to cut evaporation loss and prevent leaf/root scald.
5. If soil moisture is already adequate or high for the crop (e.g., >65% for most upland crops, or >80% for paddy), clearly advise NO irrigation needed now and set estimatedWaterMmMin = 0 and estimatedWaterMmMax = 0 to prevent over-irrigation and root rot.
6. Provide natural, respectful, jargon-free English in "en" AND natural, idiomatic Indian Hindi (Devanagari script) in "hi" — not robotic word-for-word translation.
7. Clearly mention in both waterRequirementNote and disclaimer that actual water requirements depend on crop growth stage, local weather/rainfall, irrigation method (drip, sprinkler, or flood), and local field conditions.`;

    const prompt = `Analyze these field readings for an Indian farm and provide structured bilingual (English + Hindi) irrigation advice:
- Crop Name: ${cropName}
- Soil Type: ${soilType}
- Ambient Temperature: ${temperatureC}°C
- Soil Moisture: ${soilMoisturePct}%${location ? `\n- Region/Location: ${location}` : ''}${farmerName ? `\n- Farmer Profile: ${farmerName}` : ''}

Return strictly valid JSON matching the schema.`;

    const response = await generateWithRetry(() =>
      ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: prompt,
        config: {
          systemInstruction,
          responseMimeType: 'application/json',
          responseSchema: irrigationResponseSchema,
          thinkingConfig: {
            thinkingLevel: ThinkingLevel.LOW,
          },
        },
      })
    );

    const rawText = (response.text ?? '').trim();
    if (!rawText) {
      throw new Error('Empty response received from Gemini AI.');
    }

    const parsed = JSON.parse(rawText);

    const result = {
      id: `irr_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      analyzedAt: new Date().toISOString(),
      input: {
        cropName,
        soilType,
        temperatureC,
        soilMoisturePct,
        ...(farmerName ? { farmerName } : {}),
        ...(location ? { location } : {}),
      },
      irrigationNeeded: parsed.irrigationNeeded,
      urgencyLevel: parsed.urgencyLevel,
      estimatedWaterMmMin: Number(parsed.estimatedWaterMmMin) || 0,
      estimatedWaterMmMax: Number(parsed.estimatedWaterMmMax) || 0,
      en: parsed.en,
      hi: parsed.hi,
    };

    res.json(result);
  } catch (error: unknown) {
    console.error('Irrigation analysis error:', error);
    const errObj = error as { status?: number; message?: string };
    const status = typeof errObj?.status === 'number' ? errObj.status : 500;

    if (status === 400 || status === 403) {
      res.status(status).json({
        error:
          'Unable to authenticate with Gemini AI. Please verify your API key in Settings > Secrets.',
        errorHi:
          'Gemini AI से प्रमाणीकरण नहीं हो सका। कृपया Settings > Secrets में अपनी API कुंजी जांचें।',
      });
      return;
    }

    if (status === 429) {
      res.status(429).json({
        error:
          'Gemini AI request limit reached. Please wait a moment and try again, or check your quota in Settings > Secrets.',
        errorHi:
          'Gemini AI अनुरोध सीमा पूरी हो गई है। कृपया थोड़ा इंतज़ार करें और पुनः प्रयास करें।',
      });
      return;
    }

    res.status(500).json({
      error:
        errObj?.message ||
        'Could not complete irrigation analysis right now. Please try again.',
      errorHi:
        'इस समय सिंचाई विश्लेषण पूरा नहीं हो सका। कृपया थोड़ी देर बाद पुनः प्रयास करें।',
    });
  }
});

async function startServer() {
  const PORT = Number(process.env.PORT) || 3000;
  const distDir = path.resolve(__dirname, 'dist');
  const isProd = process.env.NODE_ENV === 'production' && fs.existsSync(distDir);

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Smart Irrigation AI server running at http://localhost:${PORT}`);
  });
}

startServer();
