"""Extra independent word SVM and SVR fitted on a larger BRAD sample."""
from pathlib import Path
import csv
import numpy as np
import pandas as pd
import joblib
from sklearn.svm import LinearSVC, LinearSVR
from src.core import DATA,ROOT,clean
from src.language import normalize


def fit(folder):
    ids=set(pd.read_csv(ROOT/"data/raw/reviews.tsv",sep="\t",quoting=csv.QUOTE_NONE,header=None,usecols=[1])[1])
    labr=pd.read_csv(DATA,usecols=["normalized","rating","split","label"])
    prefixes=set(labr.normalized.str[:90])
    d=pd.read_parquet(folder/"all.parquet",columns=["review id","rating","review"])
    d=d[~d["review id"].isin(ids)].drop_duplicates("review id").sample(frac=1,random_state=42).head(300000).copy()
    print("cleaning",len(d),flush=True)
    d["normalized"]=d.review.fillna("").map(clean)
    d=d[d.normalized.str.len()>=5].drop_duplicates("normalized")
    d=d[~d.normalized.str[:90].isin(prefixes)].head(250000).copy()
    d["label"]=np.select([d.rating<3,d.rating>3],["Negative","Positive"],"Neutral")
    print(d.label.value_counts(),flush=True)
    tr=pd.concat([labr[labr.split=="train"],d[["normalized","label","rating"]]],ignore_index=True)
    del d
    vec=joblib.load(folder/"words.joblib")
    X=vec.transform(tr.normalized)
    print(X.shape,flush=True)
    for name,model,y in [
        ("wide",LinearSVC(C=.18,dual=True,class_weight="balanced",random_state=42,max_iter=3000),tr.label),
        ("wide_reg",LinearSVR(C=.15,dual=True,random_state=42,max_iter=3000),tr.rating)]:
        model.fit(X,y)
        joblib.dump(model,folder/(name+".joblib"))
        print(name,flush=True)


if __name__=="__main__":
    fit(Path("work"))
