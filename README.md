# Hybrid Trading Decision Service

FastAPI service that combines:
- Adaptive confluence scoring (SMC / EMA / OB-FVG / Fibonacci / Candles)
- Regime filter
- Optional OpenAI enhancement
- Returns final BUY / SELL / HOLD + confidence + lot multiplier

Designed to work with a MetaTrader 5 Expert Advisor via HTTP.

---

## Deploy on Render.com (Recommended)

### 1. Create a new Web Service on Render

1. Go to [https://dashboard.render.com](https://dashboard.render.com)
2. Click **New** → **Web Service**
3. Connect your GitHub / GitLab repository **or** use the "Deploy from existing image / manual" option.
4. If you prefer the simplest way:
   - Create a new GitHub repository
   - Upload all files from this folder (`main.py`, `requirements.txt`, `README.md`, `.env.example`)
   - In Render, select that repository

### 2. Render Settings

| Setting              | Value                                      |
|----------------------|--------------------------------------------|
| **Name**             | `hybrid-trading-service` (or any name)     |
| **Runtime**          | Python 3                                   |
| **Build Command**    | `pip install -r requirements.txt`          |
| **Start Command**    | `uvicorn main:app --host 0.0.0.0 --port $PORT` |
| **Instance Type**    | Free or Starter                            |

### 3. Environment Variables (very important)

In the Render dashboard go to **Environment** and add:

```
OPENAI_API_KEY          = sk-xxxxxxxxxxxxxxxxxxxxxxxx
OPENAI_MODEL            = gpt-4o-mini
SERVICE_API_KEY         = your-long-random-secret-key-here
MIN_ML_PROBABILITY      = 0.58
MIN_FINAL_CONFIDENCE    = 0.62
AI_ENHANCE_ONLY         = true
```

> **SERVICE_API_KEY** must be a long random string. The MetaTrader EA will send this key in the header `X-API-Key`.

### 4. Deploy

Click **Create Web Service**. Wait until the status becomes **Live**.

Your public URL will look like:
```
https://hybrid-trading-service-xxxx.onrender.com
```

### 5. Test the service

```bash
curl https://YOUR-SERVICE.onrender.com/health
```

You should receive:
```json
{"status":"ok","openai":true,"timestamp":...}
```

Test the decision endpoint (replace the key):

```bash
curl -X POST https://YOUR-SERVICE.onrender.com/decide \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-long-random-secret-key-here" \
  -d '{
    "symbol": "EURUSD",
    "timeframe": "PERIOD_M15",
    "direction_local": 1,
    "bull_score": 12,
    "bear_score": 3,
    "hybrid_score_local": 71,
    "rsi": 48.5,
    "ema_fast": 1.0850,
    "ema_slow": 1.0835,
    "atr": 0.0012,
    "htf1": 1,
    "htf2": 1,
    "close": 1.0848,
    "high": 1.0855,
    "low": 1.0839,
    "open": 1.0842,
    "spread_points": 12,
    "has_ema_cross": true,
    "has_smc": true,
    "has_zone": false,
    "has_ob_fvg": true,
    "has_candle": true,
    "has_fib": false,
    "regime_score": 0.72,
    "local_entry": 1.0849,
    "local_sl": 1.0831,
    "local_tp": 1.0875,
    "zone_context": "BullOB 1.0830-1.0840"
  }'
```

---

## Local Testing

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and put your keys

uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

---

## MetaTrader 5 Side

In your EA set these inputs:

```
InpUsePythonService     = true
InpPythonURL            = https://YOUR-SERVICE.onrender.com/decide
InpPythonTimeoutMs      = 4000
InpMinPythonConfidence  = 0.62
```

And in the `WebRequest` call add the header:

```
X-API-Key: your-long-random-secret-key-here
```

Example header string in MQL5:

```mq5
string headers = "Content-Type: application/json\r\nX-API-Key: your-long-random-secret-key-here\r\n";
```

Also add your Render URL to:
**Tools → Options → Expert Advisors → Allow WebRequest for listed URL**

---

## Security Notes

- Never commit your real `OPENAI_API_KEY` or `SERVICE_API_KEY` to GitHub.
- Always use the `X-API-Key` header.
- The free Render tier spins down after inactivity (first request may take 30-50 seconds). For live trading the Starter plan is recommended.

---

## Next Improvements

- Replace the heuristic `predict_ml_probability` with a real LightGBM / XGBoost model.
- Add endpoint to receive closed trade results for online learning.
- Add rate limiting.

---

**Version**: 1.1.0
