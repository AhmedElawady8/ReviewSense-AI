import numpy as np
import pandas as pd
from src.core import clean
from src.language import normalize, clues


def predict(bundle, texts, ratings=None):
    normalized = [clean(t) for t in texts]
    if bundle.get("language_version")==3:
        normalized = [normalize(t) for t in normalized]
    X = bundle["vectorizer"].transform(normalized)
    valid = X.getnnz(axis=1) > 0
    scores = bundle["classifier"].predict(X)
    stars = bundle["regressor"].predict(X).clip(1, 5)
    out = pd.DataFrame({"Review": texts, "Sentiment": scores, "Predicted stars": stars.round(2)})
    out["Rating check"] = "No rating"
    if ratings is not None:
        actual = pd.to_numeric(pd.Series(list(ratings)), errors="coerce")
        ok = actual.isin(range(1, 6))
        out["Reader stars"] = actual.where(ok)
        out.loc[ok, "Rating check"] = np.where(abs(actual[ok]-stars[ok]) >= 2, "Check rating", "Aligned")
    out.loc[~valid, ["Sentiment","Predicted stars","Rating check"]] = ["Unknown", np.nan, "Insufficient text"]
    hints = [clues(t) for t in texts]
    out["Negation cue"] = [n for n,_ in hints]
    out["Irony cue"] = [i for _,i in hints]
    if "sarcasm" in bundle:
        vec,model,threshold = bundle["sarcasm"]
        tweet_x = vec.transform([clean(t) for t in texts])
        out["Sarcasm SVM"] = (model.decision_function(tweet_x)>=threshold) & (tweet_x.getnnz(axis=1)>0)
    return out


