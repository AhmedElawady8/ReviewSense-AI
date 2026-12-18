from src.contributions import explain
from src.inference import predict
from src.language import normalize
import csv
import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from src.core import DATA, MODEL, ROOT, REPORT, LABELS, clean, export_csv
from src.lab import playground

logo = ROOT/"assets/ReviewSense.png"
st.set_page_config(page_title="ReviewSense AI", page_icon=str(logo), layout="wide")
PAGES = ["Overview", "Review Analyzer", "Bulk Analysis", "Model Comparison",
         "Explainable AI", "ML Playground", "Dataset Explorer", "About Project"]
THEMES = {"Navy & Teal": ("#10283D","#08766D","#63E1C5"),
          "Indigo & Violet": ("#221E44","#6045C7","#C8BDFF")}
SAMPLES = {"Positive": ("كتاب رائع جدا استمتعت بقراءته وأسلوب الكاتب ممتع أنصح الجميع بقراءته",5),
           "Egyptian Arabic": ("الكتاب ده جامد أوي، عجبني من أول صفحة",5),
           "Negation": ("الكتاب ده مش حلو خالص ومعجبنيش",1),
           "Possible sarcasm": ("يا سلام على الكتاب الرائع، أخيرا لقيت علاج للأرق، نمت من أول صفحة 🙃",1),
           "Mixed": ("أعجبتني الفكرة لكن الأحداث مملة والنهاية عادية",3),
           "Neutral": ("رواية متوسطة الفكرة جميلة لكن الاسلوب عادي",3),
           "Check rating": ("كتاب سيء جدا ممل وسخيف مضيعة للوقت لا أنصح بقراءته",5)}
with st.sidebar:
    icon, name = st.columns([1,3],vertical_alignment="center",gap=None)
    icon.image(str(logo),width=48)
    name.markdown('<div class="brand">ReviewSense <span>AI</span></div>',unsafe_allow_html=True)
    page = st.radio("Workspace",PAGES,index=1,label_visibility="collapsed")
    st.divider()
    palette = st.selectbox("Color palette",list(THEMES))
    mode = st.selectbox("Sentiment mode",["Balanced","Neutral focus"],index=1,
                        help="Neutral focus catches more three-star reviews but can misclassify other ratings.")
    st.caption("LABR + BRAD · Arabic book reviews")
nav, brand, shine = THEMES[palette]
css = (ROOT/"assets/style.css").read_text(encoding="utf8")
st.markdown(f"<style>:root{{--nav:{nav};--brand:{brand};--shine:{shine}}}{css}</style>",unsafe_allow_html=True)
st.markdown('<div class="eyebrow">REVIEWSENSE　 /　 ARABIC NLP</div>',unsafe_allow_html=True)
st.title(page)


@st.cache_resource
def load_models(path,stamp):
    result=joblib.load(path)
    result["sarcasm"]=joblib.load(ROOT/"models/sarcasm.joblib")
    return result


@st.cache_data
def dataset(stamp):
    return pd.read_csv(DATA)


def metrics(*pairs):
    for col,(label,value) in zip(st.columns(len(pairs)),pairs):
        col.metric(label,value)


def chart(fig):
    fig.update_layout(margin=dict(t=48,l=18,r=18,b=20),height=330,
                      font_color="#19334A",paper_bgcolor="white",plot_bgcolor="white")
    st.plotly_chart(fig,width="stretch",config={"displaylogo":False})


def show_terms(text, detailed=False):
    terms = explain(bundle,text)
    if terms.empty:
        st.warning("No word-level explanation available. The model may be relying on character fragments.")
        return
    first, second = terms.attrs["classes"]
    st.markdown(f"**What influenced the decision?**  ·  {first} vs {second}")
    chips = "".join(f'<span class="term {"" if v>0 else "other"}">{t}</span>'
                    for t,v in terms.itertuples(index=False))
    st.markdown('<div dir="rtl">'+chips+'</div>',unsafe_allow_html=True)
    st.caption(f"Green supports {first}. Rose supports {second}. Only word features are shown. Character fragments and class offsets also affect the score.")
    if detailed:
        terms = terms.sort_values("Contribution")
        chart(px.bar(terms,x="Contribution",y="Term",orientation="h",color=terms.Contribution>0,
                     color_discrete_map={True:"#08766D",False:"#B53854"}).update_layout(showlegend=False))
        st.caption("Contribution = TF-IDF × difference in class weights. The intercept and lower-ranked terms also affect the result.")


def analyzer():
    st.write("Estimate a star rating and explore the sentiment of an Arabic book review.")
    def fill():
        st.session_state.text, st.session_state.stars = SAMPLES[st.session_state.example]
    with st.container(border=True):
        st.selectbox("Try a sample",list(SAMPLES),key="example",on_change=fill)
        if "text" not in st.session_state:
            fill()
        text = st.text_area("Arabic review",height=135,key="text",max_chars=20000)
        a,b = st.columns([2,1],vertical_alignment="bottom")
        stars = a.selectbox("Reader rating · optional",[0,1,2,3,4,5],key="stars",
                            format_func=lambda n: "No rating" if not n else "★"*n+f"   {n}/5")
        submit = b.button("Analyze review",type="primary",icon=":material/auto_awesome:",width="stretch")
    if submit or "last" not in st.session_state:
        st.session_state.last = (text,stars)
    if st.session_state.last != (text,stars):
        st.info("Select Analyze review to update the results.")
        return
    row = predict(bundle,[text],[stars]).iloc[0]
    if row.Sentiment=="Unknown":
        st.warning("Enter a longer Arabic review with recognizable words.")
        return
    metrics(("Literal sentiment" if row["Irony cue"] else "Sentiment",row.Sentiment),("Predicted stars",f"{row['Predicted stars']:.2f} / 5"),
            ("Rating check",row["Rating check"]))
    if row["Rating check"]=="Check rating":
        st.warning("The estimate differs by at least two stars. Check the original review before drawing conclusions.")
    if row["Irony cue"]:
        reason = "Wording and SVM" if row["Sarcasm SVM"] else "Wording or emoji"
        st.warning(f"Possible sarcasm · {reason}. Check the context. The literal sentiment and stars may miss the intended meaning.")
    with st.expander("Sarcasm check · experimental"):
        st.write("Tweet-trained SVM signal", "Detected" if row["Sarcasm SVM"] else "None")
        st.write("Wording or emoji cue", "Detected" if row["Irony cue"] else "None")
        st.caption("The SVM can flag ordinary Egyptian speech. Only wording cues trigger the main warning. Neither signal changes the rating.")
    if row["Negation cue"] or normalize(clean(text))!=clean(text):
        st.caption("Negation cue detected" if row["Negation cue"] else "Arabic phrase normalized")
        with st.expander("Text used for sentiment scoring"):
            st.text(normalize(clean(text)))
    show_terms(text)
    st.caption("Linear SVM · Linear SVR   |   Three stars are treated as neutral during training.")


def bulk():
    st.write("Import a UTF-8 file with one review per row. Ratings are optional.")
    st.download_button("Download example CSV",pd.DataFrame(SAMPLES.values(),columns=["review","rating"]).to_csv(index=False).encode("utf-8-sig"),"sample.csv")
    file = st.file_uploader("CSV or TSV",type=["csv","tsv"])
    if not file:
        return
    try:
        file.seek(0)
        first = file.readline().decode("utf-8-sig").split("\t")
        file.seek(0)
        detected = len(first)==5 and all(v.strip().isdigit() for v in first[:4])
        raw = st.checkbox("Original LABR format (five columns, no header)",value=detected,key="raw_"+file.file_id)
        df = pd.read_csv(file,sep="\t" if raw or file.name.lower().endswith(".tsv") else ",",
                         header=None if raw else 0,quoting=csv.QUOTE_NONE if raw else csv.QUOTE_MINIMAL,
                         dtype=str,keep_default_na=False,encoding="utf-8-sig")
        if raw and df.shape[1]!=5:
            raise ValueError("LABR requires five tab-separated columns.")
        if raw:
            df.columns=["rating","id","user","book","review"]
        if df.empty:
            raise ValueError("No reviews found.")
    except (ValueError,UnicodeError,pd.errors.ParserError) as err:
        st.error(f"Check the encoding, header and delimiter. {err}")
        return
    cols = list(df.columns)
    col = st.selectbox("Review column",cols,index=cols.index("review") if "review" in cols else 0)
    opts = [None]+[c for c in cols if c!=col]
    rating = st.selectbox("Rating column",opts,index=opts.index("rating") if "rating" in opts else 0)
    st.caption(f"{len(df):,} rows · Only the selected review and rating columns are included in the results.")
    key = (file.file_id,col,rating,raw,mode,active_model.stat().st_mtime_ns)
    if st.button("Analyze file",type="primary"):
        bar = st.progress(0)
        results = []
        for start in range(0,len(df),500):
            block = df.iloc[start:start+500]
            results.append(predict(bundle,block[col].tolist(),block[rating] if rating else None))
            bar.progress(min(1.,(start+500)/len(df)))
        bar.empty()
        st.session_state.batch = key,pd.concat(results,ignore_index=True)
    if st.session_state.get("batch",(None,))[0]==key:
        out = st.session_state.batch[1]
        st.success(f"Analyzed {len(out):,} rows · {sum(out['Rating check']=='Check rating'):,} flagged · {sum(out.Sentiment=='Unknown'):,} insufficient text")
        choice = st.multiselect("Filter results",out.Sentiment.unique(),key="filter_"+file.file_id)
        view = out[out.Sentiment.isin(choice)] if choice else out
        st.dataframe(view.head(500),hide_index=True,width="stretch")
        st.caption(f"Preview up to 500 rows · {len(view):,} selected")
        st.download_button("Export selected rows",export_csv(view),"predictions.csv","text/csv")


def comparison():
    st.write("Deployed models · 8,939 held-out LABR reviews")
    c = report["classification"]
    metrics(("Macro F1",f"{c['macro avg']['f1-score']:.3f}"),("Accuracy",f"{c['accuracy']:.1%}"),
            ("MAE in stars",f"{report['MAE']:.3f}"),("RMSE",f"{report['RMSE']:.3f}"))
    st.subheader("Neutral reviews · before and after")
    old = json.loads((REPORT/"v2.json").read_text())
    def summarize(r):
        cl = r["classification"]
        return [cl["accuracy"], cl["macro avg"]["f1-score"],cl["Neutral"]["recall"],
                cl["Neutral"]["precision"],cl["Neutral"]["f1-score"]]
    frame = pd.DataFrame({"Metric":["Accuracy","Macro F1","Neutral recall","Neutral precision","Neutral F1"],
                          "Version 2":summarize(old),"Balanced":summarize(json.loads((REPORT/"metrics.json").read_text())),
                          "Neutral focus":summarize(json.loads((REPORT/"neutral.json").read_text()))})
    st.dataframe(frame.style.format({k:"{:.2%}" for k in frame.columns[1:]}),hide_index=True,width="stretch")
    st.caption(f"Active mode · {mode}. Same LABR test split. Three stars are a proxy for neutral sentiment.")
    with st.expander("Sarcasm SVM · tweet test results"):
        sar=json.loads((REPORT/"sarcasm.json").read_text())
        st.dataframe(pd.DataFrame({"All tweets":sar["test"],"Egypt / Sudan":sar["egypt"]}).T)
        st.caption("Metrics cover the SVM alone on deduplicated ArSarcasm tweets. Book-review performance and wording cues have not been independently scored.")
    with st.expander("Test diagnostics and validation tuning"):
        st.dataframe(pd.DataFrame({l:c[l] for l in LABELS}).T)
        chart(px.imshow(report["confusion"],x=LABELS,y=LABELS,text_auto=True,
                        color_continuous_scale=["#F2F6FA",brand],labels={"x":"Predicted","y":"Actual"}))
        st.write(f"Regression R² {report['R2']:.3f} · Median baseline MAE {report['baseline_MAE']:.3f}")
        st.dataframe(pd.DataFrame(report["validation"]),hide_index=True)
    st.subheader("Course experiments")
    st.caption("Same 4,000 training and 1,000 validation reviews for every model · 1,500 unigram features. Separate from test results above.")
    clf = st.radio("Task",["Classification","Regression"],horizontal=True)=="Classification"
    metric = "Macro F1" if clf else "MAE"
    df = pd.read_csv(REPORT/("label.csv" if clf else "rating.csv")).sort_values(metric,ascending=not clf)
    st.caption("Higher Macro F1 is better. Precision and recall are macro averages." if clf else "Lower MAE is better.")
    st.dataframe(df.round(4),hide_index=True,width="stretch",height=38+35*len(df))


if not MODEL.exists():
    st.error("Restore the supplied models or follow the rebuild instructions in README.md.")
    st.stop()
if not DATA.exists() and page in ["Overview","Dataset Explorer","ML Playground"]:
    st.info("Run python prepare_data.py in the project folder, then refresh this page. The review analyzer and file uploads work without the LABR download.")
    st.stop()
active_model = MODEL if mode=="Balanced" else MODEL.with_name("neutral.joblib")
bundle = load_models(active_model,active_model.stat().st_mtime_ns)
report = json.loads((REPORT/("metrics.json" if mode=="Balanced" else "neutral.json")).read_text())
if page=="Review Analyzer":
    analyzer()
elif page=="Bulk Analysis":
    bulk()
elif page=="Model Comparison":
    comparison()
elif page=="Explainable AI":
    text = st.session_state.get("last",SAMPLES["Positive"])[0]
    st.write("Last submitted review")
    st.text(text)
    show_terms(text,True)
    st.write("Normalized text")
    st.text(normalize(clean(text)))
elif page=="ML Playground":
    playground()
elif page in ["Overview","Dataset Explorer"]:
    data = dataset(DATA.stat().st_mtime_ns)
    if page=="Overview":
        metrics(("Clean reviews",f"{len(data):,}"),("Average rating",f"{data.rating.mean():.2f} / 5"),
                ("Positive share",f"{(data.rating>3).mean():.1%}"))
        st.caption("LABR after cleaning · observed ratings. The larger SVM uses 41,712 LABR + 250,000 BRAD reviews.")
        a,b = st.columns(2)
        with a:
            counts = data.label.value_counts()
            chart(px.pie(names=counts.index,values=counts.values,hole=.64,title="Sentiment by rating",
                         color=counts.index,color_discrete_map={"Negative":"#C34E69","Neutral":"#E9AF49","Positive":"#178676"}))
        with b:
            values = data.rating.value_counts().sort_index()
            chart(px.bar(x=values.index,y=values.values,title="Rating distribution",labels={"x":"Stars","y":"Reviews"},color_discrete_sequence=[brand]))
        st.write("**Most frequent words** · first 2,000 sampled reviews")
        words = data.normalized.sample(2000,random_state=42).str.split().explode().value_counts()
        st.write("　·　".join(words[words.index.str.len()>3].head(15).index))
    else:
        metrics(("Raw rows",f"{report['raw']:,}"),("Removed",f"{report['raw']-len(data):,}"),("Vocabulary",f"{report['features']:,}"))
        st.write("LABR · Normalized duplicates and texts shorter than three characters were removed.")
        st.caption("BRAD training supplement · 38,857 negative / 53,131 neutral / 158,012 positive. Excluded from the LABR table below.")
        st.dataframe(pd.crosstab(data.split,data.rating).rename(columns=str),width="stretch")
        split = st.selectbox("Explore split",["train","validation","test"])
        term = st.text_input("Find Arabic words")
        view = data[data.split==split]
        if term:
            view = view[view.normalized.str.contains(clean(term),regex=False)]
        st.caption(f"{len(view):,} matches · showing up to 100")
        st.dataframe(view[["review","normalized","rating","label"]].head(100),hide_index=True,width="stretch")
else:
    st.write("ReviewSense estimates reader sentiment and ratings from Arabic book reviews.")
    st.markdown("**Arabic normalization → TF-IDF → Linear SVM / Linear SVR → rating check**")
    st.write("Stars 1–2 indicate negative sentiment, 3 is a neutral proxy and 4–5 indicate positive sentiment. Sarcasm, dialect and mixed opinions can mislead both models.")
    st.write("The estimates are for book reviews. A rating discrepancy is a prompt for human review.")
    st.markdown("[LABR dataset](https://github.com/mohamedadaly/LABR) · Mohamed Aly and Amir Atiya, ACL 2013.")
    st.markdown("[BRAD dataset](https://github.com/elnagara/BRAD-Arabic-Dataset) · [Parquet source](https://huggingface.co/datasets/asas-ai/BRAD) · training only.")
    st.markdown("[ArSarcasm](https://github.com/iabufarha/ArSarcasm) · Ibrahim Abu Farha and Walid Magdy · separate sarcasm warning only.")


