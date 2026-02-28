# AI Phishing URL Detector

## 🚀 Quick Start

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 📡 WHOIS Lookup

The API now provides a WHOIS lookup endpoint using the `python-whois` package.

**Endpoint**: `POST /whois`

**Payload** (JSON):

```json
{
  "url": "http://example.com"      # or use "domain": "example.com"
}
```

---

## 🧠 Enhanced phishing signals & verification

The feature extractor and heuristics have been extended with a number of new
safety checks and anti‑phishing signals, plus some “negative” indicators that
help reduce false positives:

- **Public suffix verification** – computes the registrable domain (eTLD+1)
  using the public suffix list and checks that the host isn’t simply a
  misleading subdomain or hyphen trick.
- **WHOIS age scoring** – the domain’s registration age (in days) is fetched
  via WHOIS; older domains subtract from the phishing score and add a safe
  risk factor.
- **SSL organisation validation** – the TLS certificate issuer is inspected;
  if it contains a known brand name the URL is considered safer.
- **AI‑style domain similarity** – uses a simple sequence matcher to compare
  the registered domain against known brands; near‑matches are flagged as a
  potential typosquat.
- **Extended suspicious TLD list** (`.fun`, `.live`, `.cyou`, `.sbs`, `.cfd`,
  etc.).
- **Free hosting detection** – flags `github.io`, `webflow.io` and `s3.*`
  domains.
- **Vote‑pattern scanner** – detects `#/vote/…` and similar Instagram voting
  scams.
- **Brand‑outside‑registered** – as before: brand token in the URL but not in
  the registrable domain.

By combining positive and negative signals the service now avoids many of the
false positives that previously occurred on legitimate sites with branded
subdomains or long paths. In particular:

- brand checks now operate against the actual registered domain (using the
  public-suffix list) so `icici.bank.in` is no longer flagged incorrectly.
- older domains and those with an SSL certificate issued to a known brand
  subtract from the heuristic score.
- similarity detection alerts on typo/brand‑lookalikes rather than simply
  flagging any appearance of a brand token.

The `/scan` result includes two new diagnostic fields (`domain_age` and
`ssl_issuer`) and will emit additional risk factors such as “Domain age > 1
year (less likely phishing)” or “SSL issuer matches known brand (safer)”.
This combination forms the project’s **false positive reduction strategy**.

### 📦 Updating the training dataset

Training data is sourced from `data/phishtank.csv`. To add custom examples
(including the sample URLs mentioned earlier), you have two options:

1. Put them in `data/phishtank.csv` under the `url` column.
2. Set the environment variable `EXTRA_PHISH` to a comma‑separated list of
   URLs before running `python src/train.py`.

```bash
export EXTRA_PHISH="https://shubhamyadav8081.github.io/,https://btc-qrcode-generator.com/"
python src/train.py
```

A retrained model will learn from the new examples and start assigning higher
probabilities to similar URLs.

### 🚫 Blocking specific domains

For immediate enforcement you can also add entries to the built-in blocklist
without retraining:

```bash
export EXTRA_BLOCKLIST="ms-vote.fun,shubhamyadav8081.github.io"
uvicorn src.api:app --host 0.0.0.0 --port 8888
```

The service checks this list first and marks matching domains as critical
phishing even if the model scores them low.

---

Response returns registration details such as registrar, creation/expiration dates, name servers, etc.

If the `python-whois` library is missing the endpoint will return a 503 error; it is already
listed in `requirements.txt` so installing dependencies should make it available.
