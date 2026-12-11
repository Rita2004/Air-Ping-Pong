"""Stroke classifier: window features, training tool, live recognizer. Uses synthetic sessions.
Skipped when numpy or scikit-learn is missing."""
import tempfile
import unittest
from pathlib import Path

try:
    import numpy  # noqa: F401
    import sklearn  # noqa: F401
    HAVE_ML = True
except ImportError:
    HAVE_ML = False


@unittest.skipUnless(HAVE_ML, "numpy / scikit-learn not installed")
class TestGestures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.synth_raw import main as synth
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        for seed in (11, 12):
            synth(["--out", str(cls.root / f"syn_{seed}"), "--duration", "45", "--seed", str(seed)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_window_features_shape(self):
        import numpy as np
        from perception.gesture_features import N_FEATURES
        from perception.gestures import N_WINDOW_FEATURES, WINDOW, window_features
        f = window_features(np.zeros((WINDOW, N_FEATURES)))
        self.assertEqual(len(f), N_WINDOW_FEATURES)
        self.assertTrue(all(np.isfinite(f)))

    def test_train_then_recognize_live(self):
        from perception.gestures import evaluate_events, load_model
        from tools.gesture_data import load_session
        from tools.train_gestures import main as train
        model_path = self.root / "m.joblib"
        rc = train([str(self.root / "syn_11"), "--model", "logreg", "--out", str(model_path),
                    "--report-dir", str(self.root / "rep")])
        self.assertEqual(rc, 0)
        self.assertTrue((self.root / "rep" / "gestures.md").exists())
        model = load_model(model_path)
        s = load_session(self.root / "syn_12")          # a session the model never saw
        ev = evaluate_events(model, s.frames, s.strokes, s.left_handed)
        self.assertGreater(ev["strokes"], 5)
        self.assertGreaterEqual(ev["recall"], 0.8)
        self.assertGreaterEqual(ev["label_accuracy"], 0.7)
        self.assertLess(ev["false_alarms_per_min"], 3.0)
        self.assertLess(ev["median_latency_s"], 0.3)

    def test_recognizer_is_quiet_when_still(self):
        from perception.gestures import GestureRecognizer, WINDOW
        from perception.synth import still_frames

        class Never:                     # a model that would always say "forehand"
            classes_ = [0, 1, 2, 3]

            def predict_proba(self, X):
                return [[0.0, 1.0, 0.0, 0.0]]
        rec = GestureRecognizer({"model": Never(), "window": WINDOW})
        for fr in still_frames(3.0):
            g, conf, gid = rec.update(fr)
        self.assertEqual(gid, 0)          # the motion gate never let it run

    def test_old_model_version_refused(self):
        import joblib
        from perception.gestures import load_model
        p = self.root / "old.joblib"
        joblib.dump({"model": None, "feature_version": -1}, p)
        with self.assertRaises(ValueError):
            load_model(p)


if __name__ == "__main__":
    unittest.main()
