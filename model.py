import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

MIN_CONFIDENCE = 0.50
HUMAN = "Human review"
# Words that clearly point to one team, used to spot mixed requests
KEYWORDS = {
    "Billing": r"\b(pay|paid|payment|refund|charged?|bill|billed|invoice|money|deducted)\b",
    "Technical": r"\b(crash\w*|error|bug|slow|loading|freez\w*)\b",
    "Account": r"\b(log ?in|sign ?in|password|otp|account)\b",
}


def train_model(path="data/tickets.csv"):
    data = pd.read_csv(path)
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), stop_words="english"),
                          MultinomialNB(alpha=0.3))
    return model.fit(data["text"], data["team"])


def categorise(model, text):
    probs = model.predict_proba([text])[0]
    scores = dict(zip(model.classes_, probs))
    best = max(scores, key=scores.get)
    hits = [team for team, pattern in KEYWORDS.items() if re.search(pattern, text.lower())]
    if len(hits) > 1:
        return HUMAN, f"Mixed request: {' + '.join(hits)}", scores
    if model[0].transform([text]).nnz == 0:
        return HUMAN, "No known words in this ticket", scores
    if scores[best] < MIN_CONFIDENCE:
        return HUMAN, f"Low confidence ({scores[best]:.0%})", scores
    return best, f"Confidence {scores[best]:.0%}", scores
