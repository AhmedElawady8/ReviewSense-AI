"""Select the decision offsets on validation only. No test labels are used here."""
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC, LinearSVR
from sklearn.feature_extraction.text import TfidfVectorizer
from src.core import DATA, LABELS


def scores(actual, pred):
    cm = np.bincount(3*actual+pred,minlength=9).reshape(3,3)
    f = 2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
    return dict(Accuracy=cm.trace()/cm.sum(), MacroF1=f.mean(), NeutralF1=f[1],
                NeutralRecall=cm[1,1]/cm[1].sum(), NegativeF1=f[0])


def candidates(tr, va, folder):
    truth = np.searchsorted(LABELS, va.label.to_numpy(dtype=str))
    records = []
    for kind in ["words","combined"]:
        word = TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=85000,sublinear_tf=True,dtype=np.float32)
        parts = [("words",word)]
        if kind=="combined":
            parts.append(("chars",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,4),min_df=8,
                         max_features=65000,sublinear_tf=True,dtype=np.float32)))
        vec = FeatureUnion(parts,transformer_weights={"chars":.85} if kind=="combined" else None)
        print(kind,flush=True)
        X = vec.fit_transform(tr.normalized)
        V = vec.transform(va.normalized)
        print(X.shape,X.nnz,flush=True)
        joblib.dump(vec,folder/(kind+".joblib"),compress=2)
        for c in ([.25,.08] if kind=="words" else [.12,.35]):
            clf = LinearSVC(C=c,dual=True,class_weight="balanced",random_state=42,max_iter=3000).fit(X,tr.label)
            raw = clf.decision_function(V)
            joblib.dump(clf,folder/f"{kind}{c}.joblib")
            for neg in np.arange(-.16,.17,.04):
                for mid in np.arange(0,.241,.02):
                    pred = (raw+[neg,mid,0]).argmax(1)
                    records.append(dict(kind=kind,C=c,neg=round(neg,3),mid=round(mid,3),**scores(truth,pred)))
            print(records[-117],flush=True)
            pd.DataFrame(records).to_csv(folder/"options.csv",index=False)
        if kind=="combined":
            reg = LinearSVR(C=.18,dual=True,random_state=42,max_iter=3000).fit(X,tr.rating)
            print("MAE",abs(reg.predict(V).clip(1,5)-va.rating).mean(),flush=True)
            joblib.dump(reg,folder/"reg.joblib")


if __name__=="__main__":
    from pathlib import Path
    data = pd.read_csv(DATA,usecols=["normalized","rating","label","split"])
    candidates(data[data.split=="train"],data[data.split=="validation"],Path("work"))
