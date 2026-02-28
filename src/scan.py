import sys
import os
import joblib
import pandas as pd

sys.path.append(os.path.dirname(__file__))
from features import FeatureExtractor

def scan_cli():
    try:
        model = joblib.load('models/model.pkl')
        extractor = FeatureExtractor()
    except:
        print("❌ Error: Model not found. Please run 'python src/train.py' first.")
        return
    print("🛡️  Phishing URL Scanner (CLI)")
    print("Type 'quit' to exit\n")

    while True:
        url = input("Enter URL to scan: ").strip()
        if url.lower() == 'quit':
            break
        if not url:
            continue

        try:
            features = extractor.extract(url)
            input_data = pd.DataFrame([features])

            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]

            status = "🚨 PHISHING DETECTED" if prediction == 1 else "✅ Safe"
            confidence = f"{probability * 100:.2f}%"

            print(f"\nResult: {status}")
            print(f"Confidence: {confidence}")
            print("-" * 30)

        except Exception as e:
            print(f"❌ Error scanning URL: {e}")

if __name__ == "__main__":
    scan_cli()

