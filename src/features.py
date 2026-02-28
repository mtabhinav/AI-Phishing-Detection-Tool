import math
import re
from urllib.parse import urlparse
from typing import Dict, Any

# these libraries are optional but useful for the new checks
# install with: pip install tldextract python-whois
import tldextract
import whois
import ssl
import socket
from datetime import datetime

class FeatureExtractor:
    def __init__(self):
        self.tiny_services = ['tinyurl.com', 'bit.ly', 'goo.gl', 'ow.ly', 'tr.im']
        # TLDs that are frequently abused by phishers.  Many of these are very
        # cheap and used for throwaway or brand‑impersonation URLs.
        self.suspicious_tlds = {
            "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "click", "zip", "mov",
            # Often abused; include for stronger phishing signals
            "info", "online", "store",
            # additional high‑risk TLDs suggested by analyst notes
            "fun", "live", "cyou", "sbs", "cfd",
        }
        # Common phishing-related tokens and brands
        self.suspicious_words = [
            'login', 'secure', 'verify', 'account', 'password', 'bank', 'update', 'signin',
            'confirm', 'validate', 'security', 'support', 'webscr', 'paypal', 'appleid',
            'office365', 'outlook', 'onedrive', 'amazon', 'microsoft', 'google', 'gmail',
            # Extra words to better catch URLs like sbi-online.com.verify-session.info
            'online', 'session'
        ]
        # Known brands to check for brand-in-subdomain / typosquatting and
        # generic impersonation.  You can extend this list with more names.
        self.brand_keywords = [
            'hdfcbank', 'sbi', 'canarabank', 'icici', 'axisbank',
            'amazon', 'google', 'gmail', 'paypal', 'att', 'sbcglobal',
            'allegro', 'facebook', 'instagram', 'twitter'
        ]
        # Crypto / finance related keywords
        self.crypto_keywords = [
            'btc', 'bitcoin', 'eth', 'ethereum', 'xrp', 'sol', 'usdt',
            'crypto', 'wallet', 'swap', 'dex', 'airdrop', 'token'
        ]
        # Gambling / casino keywords
        self.gambling_keywords = [
            'casino', 'bet', 'bets', 'betting', 'poker', 'slots', 'slot', 'jackpot'
        ]

    def _shannon_entropy(self, s: str) -> float:
        if not s:
            return 0.0
        counts = {}
        for ch in s:
            counts[ch] = counts.get(ch, 0) + 1
        n = len(s)
        ent = 0.0
        for c in counts.values():
            p = c / n
            ent -= p * math.log2(p)
        return ent

    def _looks_like_ip_host(self, host: str) -> int:
        # IPv4
        if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host or ""):
            parts = host.split(".")
            if all(0 <= int(p) <= 255 for p in parts):
                return 1
        return 0

    # ---------- new helper methods ----------
    def get_registered_domain(self, url: str) -> str:
        """Return the registrable domain (aka "effective top-level domain+1")."""
        # tldextract handles complicated public suffix lists.
        ext = tldextract.extract(url if url.startswith(("http://","https://")) else "http://" + url)
        if ext.suffix:
            return ext.domain + "." + ext.suffix
        return ext.domain

    def get_domain_age(self, url: str) -> int | None:
        """Return approximate age of the registered domain in days or None if unknown."""
        rd = self.get_registered_domain(url)
        try:
            record = whois.whois(rd)
            created = record.creation_date
            if isinstance(created, list):
                created = created[0]
            if isinstance(created, datetime):
                return (datetime.utcnow() - created).days
        except Exception:
            pass
        return None

    def get_ssl_issuer(self, url: str) -> str | None:
        """Attempt to fetch the TLS certificate and return issuer CN/Org."""
        parsed = urlparse(url if url.startswith(("http://","https://")) else "https://" + url)
        host = parsed.hostname
        port = parsed.port or 443
        try:
            ctx = ssl.create_default_context()
            with ctx.wrap_socket(socket.socket(), server_hostname=host) as s:
                s.settimeout(5)
                s.connect((host, port))
                cert = s.getpeercert()
            issuer = dict(x[0] for x in cert.get("issuer", []))
            return issuer.get("organizationName") or issuer.get("commonName")
        except Exception:
            return None

    def brand_domain_mismatch(self, url: str) -> int:
        """Return 1 when a known brand appears in the registered domain but not in
        the hostname (indicating the phisher put the brand in the domain instead of
        the hostname)."""
        rd = self.get_registered_domain(url).lower()
        parsed = urlparse(url if url.startswith(("http://","https://")) else "http://" + url)
        host = (parsed.hostname or "").lower()
        for brand in self.brand_keywords:
            if brand in rd and brand not in host:
                return 1
        return 0

    def analyze(self, url: str, model=None, feature_cols=None) -> Dict[str, Any]:
        """Run all checks and optionally feed features into an ML classifier.

        Returns a dictionary with:
          - extracted features (same keys as ``extract`` plus extras)
          - ``registered_domain``
          - ``domain_age`` (days)
          - ``ssl_issuer``
          - ``brand_domain_mismatch``
          - ``ml_prob`` probability output from model (if provided)
        """
        features = self.extract(url)
        features['registered_domain'] = self.get_registered_domain(url)
        features['domain_age'] = self.get_domain_age(url) or 0
        features['ssl_issuer'] = self.get_ssl_issuer(url)
        features['brand_domain_mismatch'] = self.brand_domain_mismatch(url)
        # suspicious_tld is already part of extract
        if model is not None and feature_cols is not None:
            import pandas as pd
            input_dict = {k: features.get(k, 0) for k in feature_cols}
            X = pd.DataFrame([input_dict])[feature_cols]
            if hasattr(model, 'predict_proba'):
                features['ml_prob'] = float(model.predict_proba(X)[0][1])
            else:
                features['ml_prob'] = float(model.predict(X)[0])
        return features

    def extract(self, url: str) -> Dict[str, Any]:
        if not url:
            url = ""
        if not url.startswith(("http://", "https://")):
            url = "http://" + url

        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        path = parsed.path or ""
        query = parsed.query or ""
        full = url.lower()

        # registered domain (eTLD+1) using public suffix list
        registered = self.get_registered_domain(url)
        is_root_domain = 1 if host == registered else 0

        # WHOIS age (days) and SSL issuer
        age = self.get_domain_age(url) or 0
        ssl_iss = self.get_ssl_issuer(url) or ""

        # SSL issuer-brand match
        ssl_brand_match = 0
        if ssl_iss:
            low = ssl_iss.lower()
            for brand in self.brand_keywords:
                if brand in low:
                    ssl_brand_match = 1
                    break

        # AI-style similarity: measure how close the registrable domain is to known brands
        import difflib
        max_sim = 0.0
        for brand in self.brand_keywords:
            sim = difflib.SequenceMatcher(None, registered.lower(), brand).ratio()
            if sim > max_sim:
                max_sim = sim
        is_similar_brand = 1 if max_sim >= 0.8 and all(b not in registered.lower() for b in self.brand_keywords) else 0

        at_count = full.count("@")
        has_ip = self._looks_like_ip_host(host)
        is_https = 1 if parsed.scheme.lower() == "https" else 0
        hyphen_count = host.count("-")

        # subdomain count: number of labels before registrable domain (approx)
        labels = [p for p in host.split(".") if p]
        subdomain_count = max(0, len(labels) - 2) if len(labels) >= 2 else 0
        too_many_dots = 1 if len(labels) >= 4 else 0

        # TLD and entropy
        tld = labels[-1] if labels else ""
        has_suspicious_tld = 1 if tld in self.suspicious_tlds else 0
        domain_entropy = self._shannon_entropy(host.replace(".", ""))

        # Digit ratio in host (many digits often indicate generated domains)
        digits = sum(1 for ch in host if ch.isdigit())
        digit_ratio = digits / len(host) if host else 0.0

        # Determine main domain (brand.com / brand.co.in etc.) vs subdomain part
        if len(labels) >= 2:
            main_domain = ".".join(labels[-2:])  # e.g. verify-user.com
            subdomain_part = ".".join(labels[:-2])  # e.g. secure-login-hdfcbank.co.in
        else:
            main_domain = host
            subdomain_part = ""

        # free hosting indicators (github pages, webflow, raw s3 buckets)
        uses_free_hosting = 0
        # common free/cheap hosting patterns
        if host.endswith("github.io") or host.endswith("webflow.io") \
           or "s3.amazonaws.com" in host or ".s3." in host:
            uses_free_hosting = 1

        # vote pattern often seen in Instagram votes (#/vote/xxxxx)
        vote_pattern = 1 if "#/vote" in full or "/vote/" in path and path.count("/") > 2 else 0

        # brand appears in URL but not in the *registered* domain
        # (main_domain is just last two labels and may omit a legitimate
        # second‑level component like "icici" in icici.bank.in).  Using the
        # registered domain helps reduce false positives.
        brand_outside_registered = 0
        for brand in self.brand_keywords:
            if brand in full and brand not in registered.lower():
                brand_outside_registered = 1
                break

        brand_in_subdomain_only = 0
        typosquat_flag = 0
        numeric_subdomain = 0
        random_hash_suffix = 0

        low_host = host.lower()
        for brand in self.brand_keywords:
            if brand in subdomain_part and brand not in main_domain:
                brand_in_subdomain_only = 1
            # Very simple typosquatting check: common homoglyphs for a few brands
            # Example: arnazon vs amazon (m -> rn)
            if brand == "amazon" and "arnazon" in low_host:
                typosquat_flag = 1

        # Numeric-only or mostly-numeric subdomain labels (e.g. 27365.click)
        for lab in labels[:-2]:
            if lab.isdigit() or (sum(ch.isdigit() for ch in lab) / max(len(lab), 1) > 0.5):
                numeric_subdomain = 1

        # Very simple "random hash" detector in path segments (hex-like strings)
        for seg in path.split("/"):
            if len(seg) >= 6 and re.fullmatch(r"[0-9a-fA-F]{6,}", seg):
                random_hash_suffix = 1
                break

        suspicious_word_count = sum(1 for w in self.suspicious_words if w in full)
        is_shortener = 1 if host in self.tiny_services else 0

        # Crypto / gambling keyword presence
        crypto_keyword = 1 if any(k in full for k in self.crypto_keywords) else 0
        gambling_keyword = 1 if any(k in full for k in self.gambling_keywords) else 0

        # Approximate query parameter count
        query_param_count = 0
        if query:
            # Split on '&' and '=' to count roughly
            parts = [p for p in re.split(r"[&]", query) if p]
            query_param_count = len(parts)

        # Keep backward-compatible keys used elsewhere + keys used by api risk_factors
        return {
            "url_length": len(url),
            "valid_url": 1 if len(url) > 0 else 0,
            "at_symbol": 1 if at_count > 0 else 0,
            "at_count": at_count,
            "sensitive_words_count": suspicious_word_count,
            "has_suspicious_word": suspicious_word_count,
            "path_length": len(path),
            "isHttps": is_https,   # legacy key
            "is_https": is_https,  # api key
            "has_ip": has_ip,
            "nb_dots": full.count("."),
            "nb_hyphens": full.count("-"),
            "hyphen_count": hyphen_count,
            "nb_and": full.count("&"),
            "nb_or": full.count("|"),
            "nb_www": 1 if "www." in full else 0,
            "nb_com": full.count(".com"),
            "nb_underscore": full.count("_"),
            "subdomain_count": subdomain_count,
            "too_many_dots": too_many_dots,
            "domain_entropy": domain_entropy,
            "digit_ratio": digit_ratio,
            "query_param_count": query_param_count,
            "has_suspicious_tld": has_suspicious_tld,
            "is_shortener": is_shortener,
            "brand_in_subdomain": brand_in_subdomain_only,
            "typosquat_flag": typosquat_flag,
            "numeric_subdomain": numeric_subdomain,
            "random_hash_suffix": random_hash_suffix,
            "crypto_keyword": crypto_keyword,
            "gambling_keyword": gambling_keyword,
            # additional signals
            "uses_free_hosting": uses_free_hosting,
            "vote_pattern": vote_pattern,
            "brand_outside_registered": brand_outside_registered,
            # additional verification/enrichment fields
            "registered_domain": registered,
            "is_root_domain": is_root_domain,
            "domain_age": age,
            "ssl_issuer": ssl_iss,
            "ssl_brand_match": ssl_brand_match,
            "brand_similarity": max_sim,
            "is_similar_brand": is_similar_brand,
            # Not available without external lookups; keep for api compatibility
            "is_new_domain": 0,
        }