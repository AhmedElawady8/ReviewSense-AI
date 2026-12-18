"""Validation-only selection of a weighted linear ensemble, followed by frozen evaluation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, mean_absolute_error, root_mean_squared_error, r2_score
from src.core import MODEL, REPORT, DATA, LABELS
from src.language import normalize
from tune import scores


def select(folder,mode="balanced"):
    bundle=joblib.load(folder/"v2.joblib")
    clf, reg, vec=(bundle[k] for k in ["classifier","regressor","vectorizer"])
    wide=joblib.load(folder/"wide.joblib")
    wide_reg=joblib.load(folder/"wide_reg.joblib")
    n=wide.n_features_in_
    assert np.array_equal(clf.classes_,wide.classes_) and n==len(vec.transformer_list[0][1].vocabulary_)
    dt=pd.read_csv(DATA,usecols=["normalized","rating","split","label"])
    va,te=[dt[dt.split==part] for part in ("validation","test")]
    truth=np.searchsorted(LABELS,va.label.to_numpy(dtype=str))
    V=vec.transform(va.normalized.map(normalize))
    a,b=clf.decision_function(V),wide.decision_function(V[:,:n])
    r,s=reg.predict(V),wide_reg.predict(V[:,:n])
    rows=[]
    for w in [0,.25,.4,.55,.7,.85,1]:
        raw=(1-w)*a+w*b
        mae=mean_absolute_error(va.rating,((1-w)*r+w*s).clip(1,5))
        for neg in np.arange(-.12,.101,.02):
            for mid in np.arange(-.04,.201,.01):
                pred=(raw+[neg,mid,0]).argmax(1)
                rows.append(dict(weight=w,neg=round(neg,3),mid=round(mid,3),MAE=mae,**scores(truth,pred)))
    df=pd.DataFrame(rows)
    df["objective"]=df.MacroF1+.45*df.NeutralF1
    if mode=="balanced":
        best=df.query("MacroF1>=.610 and NegativeF1>=.57 and NeutralF1>=.40").nlargest(1,"Accuracy").iloc[0]
    else:
        best=df.query("Accuracy>=.730 and NegativeF1>=.56 and NeutralRecall>=.42").nlargest(1,"objective").iloc[0]
    print("validation",best,flush=True)
    w=best.weight
    clf.coef_*=1-w
    clf.coef_[:,:n]+=w*wide.coef_
    clf.intercept_=(1-w)*clf.intercept_+w*wide.intercept_+[best.neg,best.mid,0]
    rw=df.loc[df.MAE.idxmin(),"weight"]
    reg.coef_*=1-rw
    reg.coef_[:n]+=rw*wide_reg.coef_
    reg.intercept_=(1-rw)*reg.intercept_+rw*wide_reg.intercept_
    assert np.allclose(clf.decision_function(V),(1-w)*a+w*b+[best.neg,best.mid,0])
    assert np.allclose(reg.predict(V),(1-rw)*r+rw*s)
    T=vec.transform(te.normalized.map(normalize))
    pred,y=clf.predict(T),reg.predict(T).clip(1,5)
    out=dict(raw=63257,features=T.shape[1],selected=best.to_dict(),reg_weight=rw,
             validation=df.sort_values("objective",ascending=False).drop_duplicates("weight").to_dict("records"),
             classification=classification_report(te.label,pred,output_dict=True),
             confusion=confusion_matrix(te.label,pred,labels=LABELS).tolist(),
             MAE=mean_absolute_error(te.rating,y),RMSE=root_mean_squared_error(te.rating,y),
             R2=r2_score(te.rating,y),baseline_MAE=mean_absolute_error(te.rating,np.full(len(te),4)),
             zero_vectors=int((T.getnnz(axis=1)==0).sum()))
    print(out["classification"],out["MAE"],rw,flush=True)
    bundle["language_version"]=3
    joblib.dump(bundle,folder/(mode+".joblib"),compress=3)
    (folder/(mode+".json")).write_text(json.dumps(out,indent=2))
    df.to_csv(folder/"validation_v3.csv",index=False)


if __name__=="__main__":
    select(Path("work"))
    select(Path("work"),"neutral")
