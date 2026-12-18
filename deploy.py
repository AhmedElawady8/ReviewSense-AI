"""Select on validation and evaluate the selected pair on the LABR test partition."""
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, mean_absolute_error, root_mean_squared_error, r2_score
from src.core import MODEL, DATA, REPORT, LABELS


def publish(folder):
    options = pd.read_csv(folder/"extra.csv")
    options["objective"] = options.MacroF1 + .35*options.NeutralF1
    best = options.query("Accuracy >= .723 and NegativeF1 >= .54").nlargest(1,"objective").iloc[0]
    assert best.kind=="combined"
    vec, clf, reg = [joblib.load(folder/f"combined{s}.joblib") for s in ("","extra","rating")]
    clf.intercept_ += [best.neg,best.mid,0]
    te = pd.read_csv(DATA).query("split=='test'")
    T = vec.transform(te.normalized)
    pred, y = clf.predict(T), reg.predict(T).clip(1,5)
    report = dict(raw=63257,features=T.shape[1],classifier_C=clf.C,regressor_C=reg.C,
                  validation=options.sort_values("MacroF1",ascending=False).groupby("kind").head(4).to_dict("records"),
                  selected=best.to_dict(),classification=classification_report(te.label,pred,output_dict=True),
                  confusion=confusion_matrix(te.label,pred,labels=LABELS).tolist(),
                  MAE=mean_absolute_error(te.rating,y), RMSE=root_mean_squared_error(te.rating,y),
                  R2=r2_score(te.rating,y), baseline_MAE=mean_absolute_error(te.rating,np.full(len(te),4)),
                  zero_vectors=int((T.getnnz(axis=1)==0).sum()))
    print(report["classification"],report["MAE"],report["RMSE"],report["zero_vectors"])
    joblib.dump(dict(vectorizer=vec,classifier=clf,regressor=reg),MODEL.with_suffix(".tmp"),compress=3)
    MODEL.with_suffix(".tmp").replace(MODEL)
    (REPORT/"metrics.json").write_text(json.dumps(report,indent=2))
    options.to_csv(REPORT/"validation_brad.csv",index=False)
    pd.read_csv(folder/"options.csv").to_csv(REPORT/"validation_labr.csv",index=False)


if __name__=="__main__":
    publish(Path("work"))
