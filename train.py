"""Prepare LABR and optionally reproduce the original baseline."""
import csv
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC, LinearSVR
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, root_mean_squared_error, r2_score)
from src.core import ROOT, DATA, MODEL, REPORT, LABELS, clean


def prepare():
    data = pd.read_csv(ROOT/"data/raw/reviews.tsv", sep="\t", header=None,
                       names=["rating","id","user","book","review"], quoting=csv.QUOTE_NONE)
    raw = len(data)
    data["normalized"] = data.review.map(clean)
    data = data[data.normalized.str.len() >= 3].drop_duplicates("normalized").copy()
    data["label"] = np.select([data.rating < 3, data.rating > 3], ["Negative","Positive"], "Neutral")
    train, rest = train_test_split(data.index, test_size=.30, random_state=42, stratify=data.rating)
    val, test = train_test_split(rest, test_size=.5, random_state=42, stratify=data.loc[rest,"rating"])
    for part, idx in zip(["train","validation","test"], [train,val,test]):
        data.loc[idx, "split"] = part
    data.drop(columns=["user","id"]).to_csv(DATA,index=False)
    print(raw, data.split.value_counts(), flush=True)
    return raw, [data[data.split == part] for part in ("train","validation","test")]


def train_models():
    raw, (tr, va, te) = prepare()
    vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=3, max_features=85000, sublinear_tf=True)
    X = vectorizer.fit_transform(tr.normalized)
    V, T = [vectorizer.transform(d.normalized) for d in [va, te]]
    best, models, log = [-1, -np.inf], [None,None], []
    for c in (.25, 1, 3):
        clf = LinearSVC(C=c, class_weight="balanced", dual=True, random_state=42, max_iter=3000)
        clf.fit(X, tr.label)
        reg = LinearSVR(C=c, dual=True, random_state=42, max_iter=3000, intercept_scaling=1)
        reg.fit(X, tr.rating)
        f = f1_score(va.label, clf.predict(V), average="macro")
        error = mean_absolute_error(va.rating, reg.predict(V).clip(1,5))
        log.append({"C":c, "Macro F1":f, "MAE":error})
        print(log[-1], flush=True)
        for j, (metric, model) in enumerate([(f,clf),(-error,reg)]):
            if metric > best[j]:
                best[j], models[j] = metric, model
    clf, reg = models
    pred, y = clf.predict(T), reg.predict(T).clip(1,5)
    report = dict(raw=raw, features=X.shape[1], validation=log, classifier_C=clf.C, regressor_C=reg.C,
                  classification=classification_report(te.label,pred,output_dict=True),
                  confusion=confusion_matrix(te.label,pred,labels=LABELS).tolist(),
                  MAE=mean_absolute_error(te.rating,y), RMSE=root_mean_squared_error(te.rating,y),
                  R2=r2_score(te.rating,y), baseline_MAE=mean_absolute_error(te.rating,np.full(len(te),tr.rating.median())),
                  zero_vectors=int((T.getnnz(axis=1)==0).sum()))
    (REPORT/"baseline.json").write_text(json.dumps(report,indent=2))
    joblib.dump(dict(vectorizer=vectorizer,classifier=clf,regressor=reg),MODEL.with_name("baseline.joblib"),compress=3)
    print(report)


if __name__ == "__main__":
    train_models()
