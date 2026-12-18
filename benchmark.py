"""Compare course algorithms on identical subsets of the training and validation splits."""
from time import perf_counter
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC, LinearSVC, SVR
from sklearn.calibration import CalibratedClassifierCV
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, BaggingClassifier,
                              AdaBoostClassifier, GradientBoostingClassifier, VotingClassifier,
                              RandomForestRegressor, GradientBoostingRegressor)
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             mean_absolute_error, root_mean_squared_error, r2_score)
from src.core import DATA, REPORT


def sample_data(n=4000, m=1000):
    data = pd.read_csv(DATA, usecols=["normalized", "rating", "split", "label"])
    tr = data[data.split=="train"].sample(n,random_state=42)
    va = data[data.split=="validation"].sample(m,random_state=42)
    vec = TfidfVectorizer(max_features=1500, sublinear_tf=True)
    return tr, va, vec, vec.fit_transform(tr.normalized), vec.transform(va.normalized)


def run():
    tr, va, vec, X, V = sample_data()
    tree = DecisionTreeClassifier(max_depth=20,random_state=42)
    forest = RandomForestClassifier(n_estimators=60,random_state=42)
    svc = LinearSVC(class_weight="balanced",random_state=42)
    base = [("svm", CalibratedClassifierCV(svc,cv=3)), ("tree",tree), ("forest",forest)]
    classifiers = {
        "Linear SVM":svc, "RBF SVM":SVC(), "Polynomial SVM":SVC(kernel="poly",degree=2),
        "Tree · Gini":tree, "Tree · Entropy":DecisionTreeClassifier(criterion="entropy",max_depth=20,random_state=42),
        "Random Forest":forest, "Extra Trees":ExtraTreesClassifier(n_estimators=60, random_state=42),
        "Bagging":BaggingClassifier(tree,n_estimators=30,max_samples=.75,oob_score=True,random_state=42),
        "Pasting":BaggingClassifier(tree,n_estimators=30,max_samples=.75,bootstrap=False,random_state=42),
        "AdaBoost":AdaBoostClassifier(n_estimators=30,random_state=42),
        "Gradient Boosting":GradientBoostingClassifier(n_estimators=25,random_state=42),
        "Hard Voting":VotingClassifier(base,voting="hard"),
        "Soft Voting":VotingClassifier(base,voting="soft")}
    regressors = {"SVR":SVR(),"Decision Tree":DecisionTreeRegressor(max_depth=15,random_state=42),
                  "Random Forest":RandomForestRegressor(n_estimators=30,max_depth=15,random_state=42),
                  "Gradient Boosting":GradientBoostingRegressor(n_estimators=40,random_state=42)}
    for target, models in [("label",classifiers),("rating",regressors)]:
        results = []
        for name, model in models.items():
            start = perf_counter()
            model.fit(X,tr[target])
            row = {"Model":name,"Fit seconds":perf_counter()-start}
            y = model.predict(V)
            if target=="label":
                p,r,f,_ = precision_recall_fscore_support(va.label,y,average="macro",zero_division=0)
                row.update({"Accuracy":accuracy_score(va.label,y),"Macro F1":f,"Precision":p,"Recall":r,
                            "OOB accuracy":getattr(model,"oob_score_",None)})
            else:
                row.update(MAE=mean_absolute_error(va.rating,y),RMSE=root_mean_squared_error(va.rating,y),
                           R2=r2_score(va.rating,y))
            print(row,flush=True)
            results.append(row)
        pd.DataFrame(results).to_csv(REPORT/f"{target}.csv",index=False)


if __name__ == "__main__":
    run()
