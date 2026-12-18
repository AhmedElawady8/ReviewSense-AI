import pandas as pd
import streamlit as st
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from benchmark import sample_data


@st.cache_resource
def lab_data():
    return sample_data(2000,500)


def playground():
    st.write("Change one setting at a time and track the gap between training and validation.")
    name = st.selectbox("Classifier",["Decision Tree","Random Forest","Linear SVM"])
    if name=="Linear SVM":
        c = st.select_slider("C",[.01,.1,.5,1.,3.,10.],value=1.)
        model = LinearSVC(C=c,class_weight="balanced",random_state=42)
        settings = f"C={c}"
    else:
        depth = st.slider("Max depth",2,40,10)
        criterion = st.radio("Criterion",["gini","entropy"],horizontal=True)
        params = dict(max_depth=depth,criterion=criterion,random_state=42)
        settings = f"{criterion}, depth={depth}"
        if name=="Random Forest":
            n = st.slider("Trees",10,100,40,10)
            model = RandomForestClassifier(n_estimators=n,**params)
            settings += f", trees={n}"
        else:
            model = DecisionTreeClassifier(**params)
    st.caption("2,000 train · 500 validation · 1,500 features. Experiments do not overwrite the deployed models.")
    if st.button("Train model",type="primary"):
        tr,va,vec,X,V = lab_data()
        model.fit(X,tr.label)
        a,b = [f1_score(y,model.predict(x),average="macro") for x,y in [(X,tr.label),(V,va.label)]]
        record = {"Model":name,"Settings":settings,"Train F1":a,"Validation F1":b,"Gap":a-b}
        st.session_state.history = [record]+st.session_state.get("history",[])[:9]
        if name=="Decision Tree":
            st.code(export_text(model,feature_names=list(vec.get_feature_names_out()),max_depth=2),language=None)
        if hasattr(model,"feature_importances_"):
            st.write("Top feature importances")
            st.bar_chart(pd.Series(model.feature_importances_,index=vec.get_feature_names_out()).nlargest(8))
    if st.session_state.get("history"):
        st.dataframe(pd.DataFrame(st.session_state.history).round(3),hide_index=True,width="stretch")
