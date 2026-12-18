from src.contributions import explain
from src.inference import predict
import unittest
import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest
from src.core import ROOT, DATA, MODEL, clean, export_csv


class Project(unittest.TestCase):
    def test_language(self):
        from src.language import clues
        self.assertTrue(clues("يا سلام على الكتاب الرائع، نمت من أول صفحة 🙃")[1])
        self.assertFalse(clues("كتاب رائع")[1])
        b=joblib.load(MODEL.with_name("neutral.joblib"))
        texts=["القصة دي مش حلوة خالص","الكتاب ده عجبني","ما حبيتش أسلوب الكاتب"]
        before=predict(b,texts)
        b["sarcasm"]=joblib.load(MODEL.with_name("sarcasm.joblib"))
        after=predict(b,texts)
        self.assertTrue(after["Negation cue"].iloc[0])
        self.assertEqual(after.Sentiment.tolist(),["Negative","Positive","Negative"])
        self.assertEqual(before.Sentiment.tolist(),after.Sentiment.tolist())
        self.assertIn("Sarcasm SVM",after.columns)

    def test_splits(self):
        data = pd.read_csv(DATA)
        self.assertFalse(data.normalized.duplicated().any())
        self.assertEqual(set(data.split),{"train","validation","test"})
        self.assertEqual(clean("مُش جميــل!!"),"مش جميل")

    def test_predictions(self):
        model = joblib.load(MODEL)
        rows = ["كتاب جميل جدا","!!!","=1+3","كتاب ممل سيء"]
        out = predict(model,rows,[1,2,3,5])
        self.assertEqual(out.Sentiment[1],"Unknown")
        self.assertTrue(out["Predicted stars"].dropna().between(1,5).all())
        self.assertIn("'=1+3",export_csv(out).decode("utf-8-sig"))
        self.assertFalse(explain(model,rows[0]).empty)

    def test_navigation(self):
        app = AppTest.from_file(str(ROOT/"app.py"),default_timeout=90).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric),3)
        app.sidebar.selectbox[0].select("Indigo & Violet").run()
        app.selectbox(key="example").select("Check rating").run()
        app.button[0].click().run()
        print([m.value for m in app.metric])
        self.assertEqual(app.metric[-1].value,"Check rating")
        for page in app.sidebar.radio[0].options:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception,page)
            self.assertEqual(app.title[0].value,page)
            if page=="ML Playground":
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertTrue(app.dataframe)
