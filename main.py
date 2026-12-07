# main.py
# Hybrid Trading Decision Service – ready for Render.com
# Author: Hybrid SMC + ML system

import os
import time
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel, Field
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# -------------------- Configuration --------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
SERVICE_API_KEY = os.getenv("SERVICE_API_KEY", "change-me-to-a-long-secret-key")
MIN_ML_PROB = float(os.getenv("MIN_ML_PROBABILITY", "0.58"))
MIN_FINAL_CONF = float(os.getenv("MIN_FINAL_CONFIDENCE", "0.62"))
AI_ENHANCE_ONLY = os.getenv("AI_ENHANCE_ONLY", "true").lower() == "true"

# OpenAI client (lazy)
client = None
if OPENAI_API_KEY:
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
    except Exception as e:
        print(f"OpenAI init warning: {e}")

app = FastAPI(
    title="Hybrid Trading Decision Service",
    description="SMC + Adaptive ML + OpenAI hybrid decision engine for MetaTrader EAs",
    version="1.1.0"
)

# Simple adaptive weights (in-memory – resets on restart)
adaptive_weights = {
    "ema": 1.0,
    "smc": 1.15,
    "zone": 1.0,
    "ob": 1.20,
    "candle": 1.05,
    "fib": 1.10
}

# -------------------- Security --------------------
async def verify_api_key(x_api_key: str = Header(None)):
    if x_api_key is None or x_api_key != SERVICE_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
    return True

# -------------------- Models --------------------
class FeaturePayload(BaseModel):
    symbol: str
    timeframe: str
    direction_local: int = Field(..., description="-1 Sell, 0 None, 1 Buy")
    bull_score: float = 0
    bear_score: float = 0
    hybrid_score_local: float = 0
    rsi: float = 50
    ema_fast: float = 0
    ema_slow: float = 0
    atr: float = 0
    htf1: int = 0
    htf2: int = 0
    close: float = 0
    high: float = 0
    low: float = 0
    open: float = 0
    spread_points: float = 0
    has_ema_cross: bool = False
    has_smc: bool = False
    has_zone: bool = False
    has_ob_fvg: bool = False
    has_candle: bool = False
    has_fib: bool = False
    regime_score: float = 0.5
    local_entry: float = 0
    local_sl: float = 0
    local_tp: float = 0
    zone_context: str = ""
    timestamp: Optional[int] = None

class DecisionResponse(BaseModel):
    action: str
    confidence: float
    ml_probability: float
    ai_confidence: Optional[float] = None
    entry: float
    sl: float
    tp: float
    lot_multiplier: float = 1.0
    reason: str
    enhanced_by_ai: bool = False
    service_version: str = "1.1.0"

# -------------------- Feature Engineering --------------------
def build_feature_vector(p: FeaturePayload) -> np.ndarray:
    atr = max(p.atr, 1e-8)
    ema_diff = (p.ema_fast - p.ema_slow) / atr
    rsi_norm = (p.rsi - 50.0) / 50.0
    body = abs(p.close - p.open) / atr
    range_ = (p.high - p.low) / atr

    htf_align = 0.0
    if p.direction_local != 0:
        if p.htf1 == p.direction_local or p.htf2 == p.direction_local:
            htf_align = 1.0
        if p.htf1 == -p.direction_local and p.htf2 == -p.direction_local:
            htf_align = -1.0

    features = [
        float(p.direction_local),
        p.bull_score / 20.0,
        p.bear_score / 20.0,
        p.hybrid_score_local / 100.0,
        rsi_norm,
        ema_diff,
        p.atr,
        body,
        range_,
        float(p.has_ema_cross),
        float(p.has_smc),
        float(p.has_zone),
        float(p.has_ob_fvg),
        float(p.has_candle),
        float(p.has_fib),
        p.regime_score,
        htf_align,
        p.spread_points / 50.0,
    ]
    return np.array(features, dtype=np.float32).reshape(1, -1)

# -------------------- ML Probability (heuristic – replace later with real model) --------------------
def predict_ml_probability(features: np.ndarray, direction_local: int) -> float:
    f = features[0]
    score = 0.0
    score += f[9]  * adaptive_weights["ema"]
    score += f[10] * adaptive_weights["smc"]
    score += f[11] * adaptive_weights["zone"]
    score += f[12] * adaptive_weights["ob"]
    score += f[13] * adaptive_weights["candle"]
    score += f[14] * adaptive_weights["fib"]
    score += f[15] * 1.40          # regime
    score += f[16] * 1.10          # htf alignment

    # RSI filter
    rsi_n = f[4]
    if direction_local > 0 and rsi_n > 0.45:
        score *= 0.72
    if direction_local < 0 and rsi_n < -0.45:
        score *= 0.72

    # Logistic
    prob = 1.0 / (1.0 + np.exp(-(score - 2.75) * 1.15))
    return float(np.clip(prob, 0.05, 0.95))

# -------------------- OpenAI --------------------
def ask_openai(p: FeaturePayload, ml_prob: float) -> Dict[str, Any]:
    if client is None:
        return {"direction": "HOLD", "confidence": 0.0, "reason": "OpenAI not configured"}

    prompt = f"""You are a cautious institutional technical analyst.
Return ONLY valid JSON with these exact keys:
direction (BUY/SELL/HOLD), confidence (number 0-1), entry, sl, tp, reason.

Data:
Symbol: {p.symbol}
Timeframe: {p.timeframe}
Local direction: {p.direction_local}
Local hybrid score: {p.hybrid_score_local:.1f}
ML probability: {ml_prob:.3f}
RSI: {p.rsi:.1f}
EMA fast/slow: {p.ema_fast} / {p.ema_slow}
ATR: {p.atr}
Regime score: {p.regime_score:.2f}
HTF1 / HTF2: {p.htf1} / {p.htf2}
Local entry / SL / TP: {p.local_entry} / {p.local_sl} / {p.local_tp}
Factors present: EMA_cross={p.has_ema_cross}, SMC={p.has_smc}, Zone={p.has_zone}, OB/FVG={p.has_ob_fvg}, Candle={p.has_candle}, Fib={p.has_fib}
Zone context: {p.zone_context[:400]}

Rules:
- Prefer HOLD when the edge is unclear.
- Only return BUY or SELL when confidence >= 0.60 and risk/reward is sensible.
- Stop-loss and take-profit must be on the correct side of entry.
"""

    try:
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are a cautious technical analysis assistant. Return valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.15,
            max_tokens=280,
            response_format={"type": "json_object"}
        )
        import json
        return json.loads(resp.choices[0].message.content)
    except Exception as e:
        return {"direction": "HOLD", "confidence": 0.0, "reason": f"OpenAI error: {str(e)[:120]}"}

# -------------------- Endpoints --------------------
@app.get("/")
async def root():
    return {
        "service": "Hybrid Trading Decision Service",
        "version": "1.1.0",
        "status": "running",
        "openai_configured": client is not None
    }

@app.get("/health")
async def health():
    return {"status": "ok", "openai": client is not None, "timestamp": int(time.time())}

@app.post("/decide", response_model=DecisionResponse)
async def decide(payload: FeaturePayload, authorized: bool = Depends(verify_api_key)):
    features = build_feature_vector(payload)
    ml_prob = predict_ml_probability(features, payload.direction_local)

    # Early exit for very weak setups
    if ml_prob < MIN_ML_PROB and payload.hybrid_score_local < 55:
        return DecisionResponse(
            action="HOLD",
            confidence=round(ml_prob, 4),
            ml_probability=round(ml_prob, 4),
            entry=payload.local_entry,
            sl=payload.local_sl,
            tp=payload.local_tp,
            reason="Low ML probability + low local score",
            enhanced_by_ai=False
        )

    # Call OpenAI only on promising setups
    ai_result = {"direction": "HOLD", "confidence": 0.0}
    enhanced = False
    if client is not None and (ml_prob >= MIN_ML_PROB or payload.hybrid_score_local >= 60):
        ai_result = ask_openai(payload, ml_prob)
        enhanced = True

    ai_dir = str(ai_result.get("direction", "HOLD")).upper()
    ai_conf = float(ai_result.get("confidence", 0.0))

    final_action = "HOLD"
    final_conf = ml_prob
    entry = payload.local_entry
    sl = payload.local_sl
    tp = payload.local_tp
    reason = f"ML={ml_prob:.2f}"

    local_dir_str = "BUY" if payload.direction_local > 0 else ("SELL" if payload.direction_local < 0 else "HOLD")

    if AI_ENHANCE_ONLY:
        if payload.direction_local != 0 and ai_dir == local_dir_str and ai_conf >= 0.60:
            final_action = local_dir_str
            final_conf = max(ml_prob, ai_conf * 0.82 + ml_prob * 0.18)
            reason = f"ML={ml_prob:.2f} + AI confirm {ai_conf:.2f}"
            # Soft blend of levels
            try:
                if "sl" in ai_result and "tp" in ai_result:
                    sl = 0.70 * sl + 0.30 * float(ai_result["sl"])
                    tp = 0.65 * tp + 0.35 * float(ai_result["tp"])
            except Exception:
                pass
        elif ml_prob >= MIN_FINAL_CONF and payload.direction_local != 0:
            final_action = local_dir_str
            final_conf = ml_prob
            reason = f"Strong ML only ({ml_prob:.2f})"
        else:
            final_action = "HOLD"
            reason = f"No agreement / low confidence (ML={ml_prob:.2f}, AI={ai_conf:.2f})"
    else:
        # More aggressive mode
        if ai_dir in ("BUY", "SELL") and ai_conf >= MIN_FINAL_CONF:
            final_action = ai_dir
            final_conf = ai_conf
            reason = f"AI decision {ai_conf:.2f}"
            try:
                entry = float(ai_result.get("entry", entry))
                sl = float(ai_result.get("sl", sl))
                tp = float(ai_result.get("tp", tp))
            except Exception:
                pass
        elif ml_prob >= MIN_FINAL_CONF and payload.direction_local != 0:
            final_action = local_dir_str
            final_conf = ml_prob

    # Lot multiplier
    lot_mult = 1.0
    if final_conf >= 0.78:
        lot_mult = 1.30
    elif final_conf >= 0.70:
        lot_mult = 1.12
    elif final_conf < 0.60:
        lot_mult = 0.75

    return DecisionResponse(
        action=final_action,
        confidence=round(final_conf, 4),
        ml_probability=round(ml_prob, 4),
        ai_confidence=round(ai_conf, 4) if enhanced else None,
        entry=entry,
        sl=sl,
        tp=tp,
        lot_multiplier=round(lot_mult, 3),
        reason=reason,
        enhanced_by_ai=enhanced
    )

# For local testing
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
