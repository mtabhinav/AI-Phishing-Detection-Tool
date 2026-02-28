import os
import joblib
import pandas as pd
import sys

# ensure src path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.append(CURRENT_DIR)

from features import FeatureExtractor

pkg = joblib.load(os.path.join(PROJECT_ROOT, 'models', 'phishing_model.pkl'))
model = pkg.get('model', pkg)
feature_cols = pkg.get('feature_cols') or pkg.get('features') or []

extractor = FeatureExtractor()

urls = [
    "https://storage.googleapis.com/whilewait/comessuccess.html#5qVwDo15752...",
    "https://storage.googleapis.com/lithesome/goodahead.html#5WqcMV157609Zt...",
    "https://storage.googleapis.com/whilewait/comessuccess.html#5yRYuv15763...",
    "https://storage.googleapis.com/whilewait/comessuccess.html#6rZgqJ15749...",
    "http://allegrolokalnie.pl-oferta095152120.cfd/oferta/gitara-elektryczn...",
    "https://storage.googleapis.com/whilewait/comessuccess.html#6rIVAx15768...",
    "https://storage.googleapis.com/whilewait/comessuccess.html#4ZUBPe15743...",
    "https://storage.googleapis.com/whilewait/comessuccess.html#4NZXcP15746...",
    "https://w6xj0n1m.r.us-east-1.awstrack.me/L0/https:%2F%2Fevt.to%2Frz2hx...",
    "https://hotel-guides.net/hotel?sub_id_24=17",
    "https://w6xj0n1m.r.us-east-1.awstrack.me/L0/https:%2F%2Fevt.to%2Frz2hx...",
    "https://tbcofficials.com/search?options%5Bunavailable_products%5D=last...",
    "https://w6xj0n1m.r.us-east-1.awstrack.me/L0/https:%2F%2Fevt.to%2Frz2hx...",
    "https://w6xj0n1m.r.us-east-1.awstrack.me/L0/https:%2F%2Fus06web.zoom.u...",
    "https://us06web.zoom.us/j/7993399780?pwd=lGTgx1btF4vvzcROMugEsPtfTy05n...",
    "https://w6xj0n1m.r.us-east-1.awstrack.me/L0/https:%2F%2Fus06web.zoom.u...",
    "https://emptys.net/nullpage?sub_id_23=12",
    "https://masi.diligentnorthvale.com/nuyi/tepo/juxe/index.php?rpclk=eWy6...",
    "https://mphasis.pages.dev/",
    "https://allegrosupply.vip"
]

print("url,is_phish,prob,registered_domain,domain_age,ssl_issuer,brand_mismatch")

for u in urls:
    feats = extractor.analyze(u, model=model, feature_cols=feature_cols)
    print(
        u,
        feats.get('ml_prob'),
        feats.get('registered_domain'),
        feats.get('domain_age'),
        feats.get('ssl_issuer'),
        feats.get('brand_domain_mismatch'),
        sep=','
    )
