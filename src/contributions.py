import pandas as pd
from src.core import clean
from src.language import normalize


def explain(bundle, text):
    x = bundle["vectorizer"].transform([normalize(clean(text)) if bundle.get("language_version")==3 else clean(text)])
    if not x.nnz:
        return pd.DataFrame(columns=["Term","Contribution"])
    model = bundle["classifier"]
    top, second = model.decision_function(x)[0].argsort()[-2:][::-1]
    weights = model.coef_[top] - model.coef_[second]
    names = bundle["vectorizer"].get_feature_names_out()[x.indices]
    result = pd.DataFrame({"Term":names, "Contribution": x.data * weights[x.indices]})
    result = result[~result.Term.str.startswith("chars__")].copy()
    result["Term"] = result.Term.str.removeprefix("words__")
    result = result.sort_values("Contribution", key=abs, ascending=False).head(10)
    result.attrs["classes"] = model.classes_[[top, second]]
    return result
