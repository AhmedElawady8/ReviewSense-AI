"""Train on an independent subset of BRAD using the LABR training vocabulary."""
import csv
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.svm import LinearSVC, LinearSVR
from src.core import DATA, ROOT, LABELS, clean
from tune import scores


def extra_reviews(source, folder):
    ids = set(pd.read_csv(ROOT/"data/raw/reviews.tsv",sep="\t",quoting=csv.QUOTE_NONE,
                          header=None,usecols=[1])[1])
    labr = pd.read_csv(DATA,usecols=["normalized"])
    seen = set(labr.normalized)
    prefixes = {t[:90] for t in seen}
    d = pd.read_parquet(source,columns=["review id","rating","review"])
    print(d.rating.value_counts(),flush=True)
    d = d[~d["review id"].isin(ids)].drop_duplicates("review id").sample(frac=1,random_state=42).head(112000).copy()
    d["normalized"] = d.review.fillna("").map(clean)
    d = d[d.normalized.str.len()>=5].drop_duplicates("normalized")
    d = d[~d.normalized.str[:90].isin(prefixes)].head(90000).copy()
    d["label"] = np.select([d.rating<3,d.rating>3],["Negative","Positive"],"Neutral")
    print(d.label.value_counts(),flush=True)
    d[["review id"]].to_csv(folder/"selected.csv",index=False)
    return d[["normalized","label","rating"]]


def run(folder):
    extra = extra_reviews(folder/"all.parquet",folder)
    data = pd.read_csv(DATA,usecols=["normalized","rating","split","label"])
    tr = pd.concat([data[data.split=="train"],extra],ignore_index=True)
    va = data[data.split=="validation"]
    truth = np.searchsorted(LABELS,va.label.to_numpy(dtype=str))
    rows = []
    for kind,c in [("words",.12),("combined",.10)]:
        vec = joblib.load(folder/(kind+".joblib"))
        X = vec.transform(tr.normalized)
        V = vec.transform(va.normalized)
        print(kind,X.shape,flush=True)
        clf = LinearSVC(C=c,dual=True,class_weight="balanced",random_state=42,max_iter=3000).fit(X,tr.label)
        joblib.dump(clf,folder/(kind+"extra.joblib"))
        raw = clf.decision_function(V)
        for neg in np.arange(-.16,.17,.04):
            for mid in np.arange(0,.281,.02):
                pred = (raw+[neg,mid,0]).argmax(1)
                rows.append(dict(kind=kind,C=c,neg=round(neg,3),mid=round(mid,3),**scores(truth,pred)))
        pd.DataFrame(rows).to_csv(folder/"extra.csv",index=False)
        reg = LinearSVR(C=.15,dual=True,random_state=42,max_iter=3000).fit(X,tr.rating)
        print(kind,"MAE",abs(reg.predict(V).clip(1,5)-va.rating).mean(),flush=True)
        joblib.dump(reg,folder/(kind+"rating.joblib"))
        del X,V


if __name__=="__main__":
    run(Path("work"))
