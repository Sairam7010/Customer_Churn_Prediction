import unittest
from pathlib import Path
import pandas as pd
from engine import validate, batch, export_csv
from training import synthetic, train
from reports import summary
from streamlit.testing.v1 import AppTest


class TestStudio(unittest.TestCase):
    def test_batch(self):
        model = train(synthetic(500))
        raw = synthetic(10, 9)
        data = batch(model, raw)
        assert data.WeightedCharges.is_monotonic_decreasing and len(data) == 10
        assert data.Risk.between(0, 100).all()
        assert b"'=bad" in export_csv(data.assign(customerID="=bad"))
        for invalid in [
            raw.assign(tenure=-1),
            raw.assign(customerID="same"),
            raw.drop(columns="Contract"),
            raw.assign(InternetService="No", TechSupport="Yes"),
        ]:
            with self.assertRaises(ValueError):
                batch(model, invalid)
        assert validate(raw.assign(tenure=0, TotalCharges=" ")).TotalCharges.sum() == 0
        pdf = summary(
            pd.DataFrame(
                dict(
                    created_at=[pd.Timestamp.now()],
                    contract=["Two year"],
                    prediction=["Stay"],
                    churn_probability=[21],
                )
            ),
            "Demo",
        )
        assert pdf.startswith(b"%PDF")

    def test_real_data(self):
        import joblib
        from engine import scores

        root = Path(__file__).parent
        raw = pd.read_csv(root / "dataset/customer_churn.csv")
        self.assertEqual(len(raw), 7043)
        self.assertEqual(raw.Churn.eq("Yes").sum(), 1869)
        for filename in ["customer_churn_model.pkl", "candidate.pkl"]:
            bundle = joblib.load(root / "models" / filename)
            p = scores(bundle, validate(raw))
            self.assertEqual(len(p), 7043)
            self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_pages(self):
        import storage, tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            storage, "LOCAL", Path(tmp) / "test.db"
        ):
            app = AppTest.from_file(
                str(Path(__file__).with_name("app.py")), default_timeout=40
            ).run()
            self.assertFalse(app.exception)
            for name in ["XGBoost", "Logistic regression"]:
                app.sidebar.selectbox[0].set_value(name).run()
                app.radio[0].set_value("Predict Churn").run()
                app.button[0].click().run()
                self.assertFalse(app.exception or app.error)
                self.assertTrue(any("Saved to Local" in c.value for c in app.caption))
                for page in [
                    "Prediction History",
                    "Analytics",
                    "Batch scoring",
                    "Model review",
                    "Data audit",
                    "Home",
                ]:
                    app.radio[0].set_value(page).run()
                    self.assertFalse(app.exception or app.error, page)
            self.assertEqual(len(storage.local()), 2)


if __name__ == "__main__":
    unittest.main()
