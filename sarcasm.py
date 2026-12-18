"""Auxiliary sarcasm classifier. Never modifies book ratings or labels."""
from pathlib import Path
import json
from urllib.request import urlretrieve
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support
from sklearn.svm import LinearSVC
from src.core import ROOT, REPORT, clean

URL="https://raw.githubusercontent.com/iabufarha/ArSarcasm/62a114b6082e8ef652203605078de4bb16630380/dataset/"


def get_data(folder,part):
    name=f"ArSarcasm_{part}.csv"
    if not (folder/name).exists():
        urlretrieve(URL+name,folder/name)
    d=pd.read_csv(folder/name)
    d["text"]=d.tweet.map(clean)
    return d[d.text.str.len()>4].drop_duplicates("text")


def fit(folder):
    tr=get_data(folder,"train")
    te=get_data(folder,"test")
    te=te[~te.text.isin(tr.text)]
    a,v=train_test_split(tr,random_state=42,stratify=tr.sarcasm,test_size=.20)
    vec=FeatureUnion([("w",TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=2)),
                      ("c",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True,min_df=3))])
    X=vec.fit_transform(a.text)
    V=vec.transform(v.text)
    candidates=[]
    for c in [.1,.5,1]:
        svm=LinearSVC(C=c,class_weight="balanced",random_state=42).fit(X,a.sarcasm)
        raw=svm.decision_function(V)
        for threshold in np.arange(-.4,.5,.05):
            p,r,f,_=precision_recall_fscore_support(v.sarcasm,raw>=threshold,average="binary",zero_division=0)
            candidates.append((f,p,threshold,svm))
    f,p,threshold,model=max(candidates,key=lambda t:t[:2])
    stats={"train":len(a),"validation":len(v),"validation_F1":f,"threshold":threshold,"C":model.C}
    print(te.dialect.value_counts())
    for key,df in [("test",te),("egypt",te[te.dialect.str.lower()=="egypt"])]:
        if df.empty:
            continue
        score=model.decision_function(vec.transform(df.text))
        p,r,f,_=precision_recall_fscore_support(df.sarcasm,score>=threshold,average="binary",zero_division=0)
        stats[key]=dict(n=len(df),positive=int(df.sarcasm.sum()),precision=p,recall=r,F1=f)
    print(stats)
    joblib.dump((vec,model,threshold),ROOT/"models/sarcasm.joblib",compress=3)
    (REPORT/"sarcasm.json").write_text(json.dumps(stats,indent=2))


if __name__=="__main__":
    fit(Path("work"))
