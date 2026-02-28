from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import os
import sys
import pandas as pd
from typing import List, Optional, Union
import csv
from urllib.parse import urlparse

# WHOIS support
try:
    import whois
except ImportError:
    whois = None

try:
    import requests  # Used for automatic PhishTank feed download
except ImportError:
    requests = None

# Add src to path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.append(CURRENT_DIR)

from features import FeatureExtractor

# Ensure Windows console doesn't crash on unicode output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Initialize FastAPI
app = FastAPI(
    title="🛡️ AI Phishing URL Scanner",
    description="Detect phishing URLs using machine learning",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_dir = os.path.join(PROJECT_ROOT, 'static')
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Load model / external data
model_package = None
extractor = None
feature_cols = []

# PhishTank data (reported phishing URLs only)
phishtank_urls = set()
phishtank_domains = set()
phishtank_loaded = False

# Simple built-in blocklist for domains/URLs you already know are phishing.
# This works even if no PhishTank feed/CSV is configured.  You can extend the
# set manually here or by setting the environment variable
# ``EXTRA_BLOCKLIST`` (comma‑separated domains).
known_bad_domains = {
    "floridadcf.com",
    "8va95.costruzionivalsecchi.com",
}
# load extras from env
extra = os.getenv("EXTRA_BLOCKLIST", "").strip()
if extra:
    for d in extra.split(','):
        d = d.strip().lower()
        if d:
            known_bad_domains.add(d)

known_bad_urls = set()

# Whitelist of legitimate domains - these are safe regardless of suspicious words
legitimate_domains = {
    "google.com", "www.google.com", "mail.google.com", "gmail.com", "www.gmail.com",
    "microsoft.com", "www.microsoft.com", "outlook.com", "www.outlook.com",
    "amazon.com", "www.amazon.com",
    "apple.com", "www.apple.com", "icloud.com", "www.icloud.com",
    "facebook.com", "www.facebook.com",
    "twitter.com", "www.twitter.com",
    "github.com", "www.github.com",
    "paypal.com", "www.paypal.com",
    "linkedin.com", "www.linkedin.com",
    "instagram.com", "www.instagram.com",
    "youtube.com", "www.youtube.com",
}

def load_model():
    """Load the trained model package from disk."""
    global model_package, extractor, feature_cols
    try:
        model_path = os.path.join(PROJECT_ROOT, 'models', 'phishing_model.pkl')
        pkg = joblib.load(model_path)

        # Model itself
        model = pkg.get('model', pkg)

        # Feature columns may be stored as 'feature_cols' or 'features'
        cols = pkg.get('feature_cols') or pkg.get('features') or []

        model_package = {'model': model}
        extractor = FeatureExtractor()
        feature_cols = cols

        print(f"Model loaded with {len(feature_cols)} features from {model_path}")
        return True
    except Exception as e:
        print(f"Model loading error: {e}")
        model_package = None
        extractor = None
        feature_cols = []
        return False


def _normalize_url_for_match(url: str) -> str:
    """Normalize URL for matching with PhishTank data."""
    url = (url or "").strip()
    if not url:
        return ""
    # Ensure scheme so urlparse works consistently
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    parsed = urlparse(url)
    # Rebuild without query/fragment for more robust matching
    base = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    return base.lower().rstrip("/")


def load_phishtank():
    """
    Load PhishTank phishing URLs automatically.

    Priority:
    1) If PHISHTANK_FEED_URL is set and 'requests' is available, download CSV from that URL.
    2) Otherwise, try local CSV at data/phishtank.csv (if present).

    The CSV is expected to have a 'url' column.
    """
    global phishtank_urls, phishtank_domains, phishtank_loaded

    feed_url = os.getenv("PHISHTANK_FEED_URL", "").strip()
    local_path = os.path.join(PROJECT_ROOT, "data", "phishtank.csv")

    rows = None

    # Try remote feed first
    if feed_url and requests is not None:
        try:
            resp = requests.get(feed_url, timeout=15)
            resp.raise_for_status()
            text = resp.text.splitlines()
            rows = list(csv.DictReader(text))
        except Exception as e:
            pass

    # Fallback to local CSV
    if rows is None and os.path.exists(local_path):
        try:
            with open(local_path, "r", encoding="utf-8", errors="ignore") as f:
                rows = list(csv.DictReader(f))
        except Exception as e:
            pass

    if not rows:
        phishtank_loaded = False
        return

    url_set = set()
    domain_set = set()

    for row in rows:
        u = row.get("url") or row.get("phish_url") or ""
        u = u.strip()
        if not u:
            continue

        norm_u = _normalize_url_for_match(u)
        if not norm_u:
            continue
        url_set.add(norm_u)

        parsed = urlparse(norm_u)
        host = (parsed.netloc or "").lower()
        if host:
            domain_set.add(host)

    phishtank_urls = url_set
    phishtank_domains = domain_set
    phishtank_loaded = True

# Try to load model and PhishTank data on startup
load_model()
load_phishtank()

def heuristic_phishing_probability(features: dict) -> float:
    """
    Lightweight fallback when the ML model can't discriminate (e.g., trained on one class).
    Returns probability in [0, 1].
    """
    score = 0.0

    if features.get("has_ip", 0) == 1:
        score += 0.4
    if features.get("at_count", 0) > 0:
        score += 0.25
    if features.get("is_https", 0) == 0:
        score += 0.2
    if features.get("is_shortener", 0) == 1:
        score += 0.3
    if features.get("has_suspicious_tld", 0) == 1:
        score += 0.3
    if features.get("uses_free_hosting", 0) == 1:
        score += 0.4
    if features.get("vote_pattern", 0) == 1:
        score += 0.3
    if features.get("brand_outside_registered", 0) == 1:
        score += 0.5

    sw = float(features.get("has_suspicious_word", 0) or 0)
    if sw > 0:
        score += min(0.4, 0.12 * sw)

    url_len = float(features.get("url_length", 0) or 0)
    if url_len > 80:
        score += 0.18
    elif url_len > 60:
        score += 0.10
    if float(features.get("hyphen_count", 0) or 0) > 3:
        score += 0.15
    if float(features.get("domain_entropy", 0) or 0) > 3.5:
        score += 0.18

    # New signals: many subdomains, query params, many digits in host
    subdomains = float(features.get("subdomain_count", 0) or 0)
    if subdomains >= 3:
        score += 0.2
    elif subdomains == 2:
        score += 0.1

    qp = float(features.get("query_param_count", 0) or 0)
    if qp >= 3:
        score += 0.18
    elif qp >= 2:
        score += 0.12
    if float(features.get("digit_ratio", 0) or 0) >= 0.25:
        score += 0.15

    # Clamp to [0, 1]
    score = max(0.0, min(1.0, score))

    return score

# Pydantic models
class URLRequest(BaseModel):
    url: str

class URLResponse(BaseModel):
    url: str
    is_phishing: bool
    confidence: float
    risk_score: int
    risk_level: str
    risk_factors: List[str]
    # additional diagnostic info
    domain_age: Optional[int] = None
    ssl_issuer: Optional[str] = None
    brand_similarity: Optional[float] = None


class WhoisRequest(BaseModel):
    url: Optional[str] = None   # either a URL or a plain domain
    domain: Optional[str] = None


class WhoisResponse(BaseModel):
    lookup_target: str
    registrar: Optional[Union[str, List[str]]] = None
    creation_date: Optional[Union[str, List[str]]] = None
    expiration_date: Optional[Union[str, List[str]]] = None
    updated_date: Optional[Union[str, List[str]]] = None
    name_servers: Optional[List[str]] = None
    status: Optional[List[str]] = None
    emails: Optional[List[str]] = None
    raw: Optional[str] = None

# API Endpoints
@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the frontend UI"""
    index_path = os.path.join(static_dir, 'index.html')
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return HTMLResponse(content="<h1>🛡️ Phishing URL Scanner API</h1><p>Visit <code>/docs</code> for API documentation.</p>")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "ok",
        "model_loaded": model_package is not None,
        "features_count": len(feature_cols)
    }

@app.post("/scan", response_model=URLResponse)
async def scan_url(request: URLRequest):
    """Scan a URL for phishing detection"""
    
    if model_package is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run: python src/train.py first"
        )
    
    url = request.url.strip()
    
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")
    
    try:
        # Normalize and check against PhishTank / built-in blocklist first (hard blocklist)
        norm_url = _normalize_url_for_match(url)
        parsed = urlparse(norm_url)
        host = (parsed.netloc or "").lower()

        in_phishtank = phishtank_loaded and (norm_url in phishtank_urls or host in phishtank_domains)
        in_builtin = (host in known_bad_domains) or (norm_url in known_bad_urls)
        is_whitelisted = host in legitimate_domains

        # If whitelisted, return safe immediately
        if is_whitelisted:
            return URLResponse(
                url=url,
                is_phishing=False,
                confidence=0.01,
                risk_score=1,
                risk_level="LOW",
                risk_factors=[],
            )

        if in_phishtank or in_builtin:
            # Direct hit in PhishTank or built-in blocklist: treat as critical phishing regardless of model.
            features = extractor.extract(url)
            if in_phishtank:
                risk_factors = ["Reported phishing URL (PhishTank)"]
            else:
                risk_factors = ["Reported phishing URL (local blocklist)"]

            phishing_prob = 0.99
            risk_level = "CRITICAL"

            # Add usual risk factors on top if present
            if features.get('has_ip', 0) == 1:
                risk_factors.append("IP address in URL")
            if features.get('is_https', 0) == 0:
                risk_factors.append("Not using HTTPS")
            if features.get('has_suspicious_tld', 0) == 1:
                risk_factors.append("Suspicious TLD detected")

            return URLResponse(
                url=url,
                is_phishing=True,
                confidence=phishing_prob,
                risk_score=int(phishing_prob * 100),
                risk_level=risk_level,
                risk_factors=risk_factors,
                domain_age=features.get('domain_age'),
                ssl_issuer=features.get('ssl_issuer'),
                brand_similarity=features.get('brand_similarity'),
            )

        # Extract features
        features = extractor.extract(url)

        # Heuristic scoring using only technical red flags (no suspicious words)
        phishing_prob = 0.0
        if features.get("has_ip", 0) == 1:
            phishing_prob += 0.4
        if features.get("is_https", 0) == 0:
            phishing_prob += 0.2
        if features.get("has_suspicious_tld", 0) == 1:
            phishing_prob += 0.3
        if features.get("is_shortener", 0) == 1:
            phishing_prob += 0.3
        if features.get("at_count", 0) > 0:
            phishing_prob += 0.25
        if float(features.get("hyphen_count", 0) or 0) > 3:
            phishing_prob += 0.15
        if float(features.get("domain_entropy", 0) or 0) > 3.5:
            phishing_prob += 0.18
        # new heuristic signals
        if features.get("uses_free_hosting", 0) == 1:
            phishing_prob += 0.4
        if features.get("vote_pattern", 0) == 1:
            phishing_prob += 0.3
        if features.get("brand_outside_registered", 0) == 1:
            phishing_prob += 0.5
        if features.get("is_similar_brand", 0) == 1:
            phishing_prob += 0.4

        # safety reductions
        if features.get("domain_age", 0) > 365:
            phishing_prob -= 0.2
        if features.get("ssl_brand_match", 0) == 1:
            phishing_prob -= 0.3

        # Clamp prob and derive is_phishing label
        phishing_prob = max(0.0, min(1.0, phishing_prob))
        is_phishing = phishing_prob >= 0.4

        # Determine risk level based on final probability
        if phishing_prob >= 0.8:
            risk_level = "CRITICAL"
        elif phishing_prob >= 0.6:
            risk_level = "HIGH"
        elif phishing_prob >= 0.4:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        # Generate risk factors
        risk_factors = []
        # positive risk factors
        if features.get('has_ip', 0) == 1:
            risk_factors.append("IP address in URL")
        if features.get('is_https', 0) == 0:
            risk_factors.append("Not using HTTPS")
        if features.get('has_suspicious_tld', 0) == 1:
            risk_factors.append("Suspicious TLD detected")
        if features.get('uses_free_hosting', 0) == 1:
            risk_factors.append("Hosted on free platform (GitHub, Webflow, S3)")
        if features.get('vote_pattern', 0) == 1:
            risk_factors.append("Voting scam pattern (#/vote)")
        if features.get('brand_outside_registered', 0) == 1:
            risk_factors.append("Brand name outside registered domain")
        if features.get('is_similar_brand', 0) == 1:
            risk_factors.append("Domain resembles known brand")
        if features.get('is_shortener', 0) == 1:
            risk_factors.append("URL shortener service")
        if features.get('at_count', 0) > 0:
            risk_factors.append("@ symbol in URL")
        if features.get('hyphen_count', 0) > 3:
            risk_factors.append("Multiple hyphens in domain")
        if features.get('url_length', 0) > 80:
            risk_factors.append("Very long URL")
        if features.get('domain_entropy', 0) > 4.0:
            risk_factors.append("High domain entropy (random-looking)")
        # safe/negative risk factors
        if features.get('domain_age', 0) > 365:
            risk_factors.append("Domain age > 1 year (less likely phishing)")
        if features.get('ssl_brand_match', 0) == 1:
            risk_factors.append("SSL issuer matches known brand (safer)")

        return URLResponse(
            url=url,
            is_phishing=is_phishing,
            confidence=phishing_prob,
            risk_score=int(phishing_prob * 100),
            risk_level=risk_level,
            risk_factors=risk_factors,
            domain_age=features.get('domain_age'),
            ssl_issuer=features.get('ssl_issuer'),
            brand_similarity=features.get('brand_similarity'),
        )
        
    except Exception as e:
        print(f"Scan error: {e}")
        raise HTTPException(status_code=500, detail=f"Scan failed: {str(e)}")

@app.get("/scan/batch")
async def scan_batch(urls: str):
    """Scan multiple URLs (comma-separated)"""
    
    if model_package is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    url_list = [u.strip() for u in urls.split(',') if u.strip()]
    
    if not url_list:
        raise HTTPException(status_code=400, detail="No URLs provided")
    
    if len(url_list) > 50:
        raise HTTPException(status_code=400, detail="Maximum 50 URLs per batch")
    
    results = []
    for url in url_list:
        try:
            features = extractor.extract(url)
            input_features = {k: features.get(k, 0) for k in feature_cols}
            input_data = pd.DataFrame([input_features])[feature_cols]
            
            prediction = model_package['model'].predict(input_data)[0]
            proba = model_package['model'].predict_proba(input_data)[0]
            phishing_prob = float(proba[1]) if len(proba) == 2 else float(prediction)
            
            results.append({
                "url": url,
                "is_phishing": bool(prediction),
                "confidence": phishing_prob,
                "risk_score": int(phishing_prob * 100)
            })
        except Exception as e:
            results.append({
                "url": url,
                "error": str(e)
            })
    
    return {"results": results, "total": len(results)}


@app.post("/whois", response_model=WhoisResponse)
async def whois_lookup(request: WhoisRequest):
    """Perform a WHOIS lookup for a domain or URL.

    You may provide either ``url`` (a full URL or plain domain) or
    ``domain`` explicitly.  The lookup will be run with the
    ``python-whois`` library; if that package is not installed the
    endpoint returns a 503.
    """
    if whois is None:
        raise HTTPException(status_code=503, detail="WHOIS support not available; install python-whois")

    target = request.domain or request.url
    if not target:
        raise HTTPException(status_code=400, detail="Either 'domain' or 'url' must be provided")

    # if it looks like a URL extract the host
    if not target.startswith(("http://", "https://")):
        check = "http://" + target
    else:
        check = target
    parsed = urlparse(check)
    domain = parsed.hostname or target

    try:
        rec = whois.whois(domain)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"WHOIS lookup failed: {e}")

    def _fmt(v):
        if v is None:
            return None
        # normalize lists: if single element, unwrap it, otherwise convert each entry
        if isinstance(v, list):
            if len(v) == 0:
                return None
            if len(v) == 1:
                return _fmt(v[0])
            # multiple elements; return list of strings/iso-dates
            return [_fmt(x) for x in v]
        if hasattr(v, 'isoformat'):
            return v.isoformat()
        return str(v)

    return WhoisResponse(
        lookup_target=domain,
        registrar=_fmt(rec.registrar) if hasattr(rec, 'registrar') else None,
        creation_date=_fmt(rec.creation_date) if hasattr(rec, 'creation_date') else None,
        expiration_date=_fmt(rec.expiration_date) if hasattr(rec, 'expiration_date') else None,
        updated_date=_fmt(rec.updated_date) if hasattr(rec, 'updated_date') else None,
        name_servers=_fmt(rec.name_servers) if hasattr(rec, 'name_servers') else None,
        status=_fmt(rec.status) if hasattr(rec, 'status') else None,
        emails=_fmt(rec.emails) if hasattr(rec, 'emails') else None,
        raw=_fmt(rec.text) if hasattr(rec, 'text') else None,
    )


# Optional API for refreshing PhishTank data at runtime.  You can also
# trigger this by restarting the service; the feed (or local CSV) is
# loaded automatically when the module is imported.
@app.post("/phishtank/refresh")
async def refresh_phishtank():
    """Reload the PhishTank dataset from the configured source.

    This endpoint simply calls :func:`load_phishtank` again.  It can be
    useful if you have the server running continuously and periodically
    update the CSV in ``data/phishtank.csv`` or if you want to manually
    drive a re‑fetch from a remote feed URL.
    """
    load_phishtank()
    return {
        "loaded": phishtank_loaded,
        "url_count": len(phishtank_urls),
        "domain_count": len(phishtank_domains),
    }


# Run server
if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*60)
    print("PHISHING URL SCANNER - STARTING")
    print("="*60)
    print(f"📁 Project: {PROJECT_ROOT}")
    print(f"Model loaded: {model_package is not None}")
    print(f"Features: {len(feature_cols)}")
    print("="*60)
    print("\n🌐 Access URLs:")
    print("   Frontend: http://localhost:8888")
    print("   API Docs: http://localhost:8888/docs")
    print("   Health:   http://localhost:8888/health")
    print("="*60 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8888, reload=False)