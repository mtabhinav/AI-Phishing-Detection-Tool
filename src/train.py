import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import os
import sys

# Ensure Windows console doesn't crash on unicode output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from features import FeatureExtractor

def train_model():
    print("Starting training...")
    
    # Build a 2-class dataset from:
    # - data/phishtank.csv (phishing URLs) => label 1
    # - built-in safe URL set (legitimate) => label 0
    phish_path = os.path.join("data", "phishtank.csv")
    if not os.path.exists(phish_path):
        print(f"Error: {phish_path} not found! Add URLs to it first.")
        return

    phish_df = pd.read_csv(phish_path)
    if "url" not in phish_df.columns:
        print("Error: data/phishtank.csv must have a 'url' column.")
        return

    phish_urls = (
        phish_df["url"]
        .dropna()
        .astype(str)
        .map(str.strip)
        .loc[lambda s: s != ""]
        .tolist()
    )

    # built-in examples of suspicious URLs (free hosting, weird TLDs, etc.)
    builtin_extra = [
        "http://shubhamyadav8081.github.io",
        "https://ms-vote.fun/#/vote/AX9D7Nqtu3enaeL4ELxoagsNV7AyEQEhK2ziwiyJpum",
        "https://sbcglobal-att-signing-7ebc02.webflow.io",
        "https://allegrolokalnie.pl-oferta-id-133457.cfd",
        "https://allegro-lokalnie.y349y439y3490.cyou",
        "https://allegrolokalnie.pl-397526.sbs",
        "https://group-transfer.s3.us-west-2.amazonaws.com/4L5djpcG",
        "http://allegrolokalnie.pl-oferta-89233452.cyou",
    ]
    phish_urls.extend(builtin_extra)
    print(f"Added {len(builtin_extra)} built-in phishing examples")

    # allow additional manual phishing examples via environment variable
    extra = os.getenv("EXTRA_PHISH", "").strip()
    if extra:
        added = [u.strip() for u in extra.split(',') if u.strip()]
        phish_urls.extend(added)
        print(f"Added {len(added)} extra phishing URLs from EXTRA_PHISH")

    safe_urls = [
        "https://www.google.com",
        "https://accounts.google.com",
        "https://www.microsoft.com",
        "https://login.microsoftonline.com",
        "https://www.apple.com",
        "https://www.paypal.com",
        "https://www.amazon.com",
        "https://www.amazon.in",
        "https://www.facebook.com",
        "https://www.netflix.com",
        "https://www.zoom.us",
        "https://www.cloudflare.com",
        "https://pages.cloudflare.com",
        "https://github.com",
        "https://firebase.google.com",
        "https://webflow.com",
        "https://online.canarabank.bank.in",
        "https://www.onlinesbi.sbi",
        "https://www.hdfcbank.com",
        "https://www.icicibank.com",
        "https://www.axisbank.com",
    ]

    df_urls = pd.DataFrame(
        {"url": phish_urls + safe_urls, "label": [1] * len(phish_urls) + [0] * len(safe_urls)}
    ).drop_duplicates(subset=["url"])

    print(f"Loaded phishing URLs: {len(phish_urls)}")
    print(f"Loaded safe URLs: {len(safe_urls)}")
    print("Note: new feature extraction includes suspicious TLDs, free-hosting \
          flags and vote/brand patterns. Ensure your phishing list contains \
          representative examples.")
    print(f"Training samples: {len(df_urls)}")
    print(f"Label distribution: {df_urls['label'].value_counts().to_dict()}")

    urls = df_urls["url"].tolist()
    y = df_urls["label"]

    extractor = FeatureExtractor()
    features_df = pd.DataFrame([extractor.extract(u) for u in urls]).fillna(0)

    # Use all numeric extracted features
    X = features_df.select_dtypes(include=["number"]).fillna(0)
    available_features = X.columns.tolist()

    print(f"Using {len(available_features)} extracted features: {available_features}")
    if len(available_features) == 0:
        print("Error: No valid extracted feature columns found!")
        return

    if y.nunique() < 2:
        print(f"Error: Need both classes (0 and 1) to train a real model. Values: {y.unique()}")
        return

    print(f"Class 0: {(y==0).sum()}, Class 1: {(y==1).sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # Train a real 2-class model (LogReg tends to work well on these features)
    print("Training Logistic Regression...")
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    print("\nModel performance:")
    # Let sklearn infer class names from the data so this works for
    # both single-class (DummyClassifier) and multi-class cases.
    print(classification_report(y_test, y_pred))
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Confusion matrix:\n{confusion_matrix(y_test, y_pred)}")
    
    # Save model in a format the API expects
    os.makedirs('models', exist_ok=True)
    joblib.dump({
        'model': model,
        'feature_cols': available_features,
    }, os.path.join('models', 'phishing_model.pkl'))
    
    print("\nModel saved to models/phishing_model.pkl")

if __name__ == "__main__":
    train_model()