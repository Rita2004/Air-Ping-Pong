"""Train and evaluate the stroke classifier on the recorded gesture sessions.

    python -m tools.train_gestures                       # all sessions in data/gestures
    python -m tools.train_gestures --model forest        # or logreg; default: pick the best
    python -m tools.train_gestures --include-synthetic   # also use tools.synth_raw sessions (testing only)

What it does:
  1. builds training windows from every session: for each good stroke, windows
     ending 2 to 6 frames after its start (what the live recognizer sees when it
     must fire); "none" windows from idle frames (2x as many) and hard negatives
     from just before and just after each stroke (preparation, follow-through);
  2. evaluates two classifiers with LEAVE-ONE-SESSION-OUT cross-validation (every
     session is tested by a model that never saw it: the honest number when the
     sessions are different people or days). With a single session it falls back
     to a 5-fold split and says so;
  3. replays each held-out session through the live recognizer and scores the
     events: recall, label accuracy, false alarms per minute, latency;
  4. trains the chosen model on everything and saves models/gesture_model.joblib,
     plus reports/gestures.md and reports/gesture_confusion.png for the report.
perception.hand_sender loads the model automatically.
"""
import argparse
import random
import sys
import time
from pathlib import Path

from perception.gestures import (DEFAULT_MODEL, LABELS, WINDOW, evaluate_events, save_model,
                                 window_features)
from tools.gesture_data import DEFAULT_ROOT, find_sessions, load_session

AFTERS = (2, 3, 4, 5, 6)
NONE_RATIO = 2   # none windows per stroke window


def session_windows(s, W: int, rng: random.Random):
    """(X, y) window features of one session."""
    from perception.gesture_features import frame_features
    feats = [frame_features(fr, s.left_handed) for fr in s.frames]
    times = [fr.t for fr in s.frames]
    X, y = [], []
    n_stroke = 0
    for st in s.strokes:
        if not st.get("ok"):
            continue
        start = next((i for i, t in enumerate(times) if t >= st["t_start"]), None)
        if start is None:
            continue
        for after in AFTERS:
            end = start + after
            if W - 1 <= end < len(feats):
                X.append(window_features(feats[end - W + 1:end + 1]))
                y.append(LABELS.index(st["label"]))
                n_stroke += 1
    none_ends = [i for i in range(W - 1, len(feats)) if all(s.labels[j] == "none" for j in range(i - W + 1, i + 1))]
    for i in rng.sample(none_ends, min(len(none_ends), max(1, n_stroke) * NONE_RATIO)):
        X.append(window_features(feats[i - W + 1:i + 1]))
        y.append(0)
    # hard negatives: just before the stroke (getting ready) and the recovery after it.
    # Without them the recognizer fires on the follow-through.
    for st in s.strokes:
        if not st.get("ok"):
            continue
        for i, t in enumerate(times):
            if i >= W - 1 and (st["t_start"] - 0.5 <= t <= st["t_start"] - 0.15
                               or st["t_end"] + 0.15 <= t <= st["t_end"] + 0.7):
                if i % 2 == 0:
                    X.append(window_features(feats[i - W + 1:i + 1]))
                    y.append(0)
    return X, y


def make_model(kind: str):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "forest":
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight="balanced",
                                      n_jobs=1, random_state=0)
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    raise ValueError(kind)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=DEFAULT_ROOT)
    ap.add_argument("--include-synthetic", action="store_true")
    ap.add_argument("--model", choices=("auto", "forest", "logreg"), default="auto")
    ap.add_argument("--out", default=DEFAULT_MODEL)
    ap.add_argument("--report-dir", default="reports")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    try:
        import numpy as np
        from sklearn.metrics import classification_report, confusion_matrix, f1_score
        from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
    except ImportError:
        print("needs scikit-learn:  python -m pip install -r requirements.txt")
        return 1

    paths = find_sessions(a.root, a.include_synthetic)
    if not paths:
        print(f"no sessions in {a.root}. Record some:  python -m tools.record_gestures --player NAME")
        return 1
    rng = random.Random(a.seed)
    sessions, X, y, g = [], [], [], []
    for k, p in enumerate(paths):
        s = load_session(p)
        sx, sy = session_windows(s, WINDOW, rng)
        sessions.append(s)
        X += sx
        y += sy
        g += [k] * len(sy)
        counts = {LABELS[c]: sy.count(c) for c in range(len(LABELS))}
        print(f"  {s.name}: {counts}")
    X, y, g = np.asarray(X), np.asarray(y), np.asarray(g)
    present = sorted(set(y.tolist()))
    if len(present) < 2:
        print("need at least two classes (strokes and none) to train")
        return 1

    if len(paths) >= 2:
        splitter, split_name = LeaveOneGroupOut(), f"leave-one-session-out ({len(paths)} sessions)"
        splits = list(splitter.split(X, y, g))
    else:
        k = max(2, min(5, min(np.bincount(y)[present])))
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=a.seed)
        split_name = f"{k}-fold within ONE session (optimistic: record more sessions)"
        splits = list(splitter.split(X, y))
    print(f"\n{len(y)} windows, evaluation: {split_name}")

    kinds = ["forest", "logreg"] if a.model == "auto" else [a.model]
    results = {}
    for kind in kinds:
        pred = np.zeros_like(y)
        t0 = time.perf_counter()
        for tr, te in splits:
            m = make_model(kind).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        f1 = f1_score(y, pred, average="macro", labels=present)
        results[kind] = (f1, pred)
        print(f"  {kind:7s} macro F1 {f1:.3f}   ({time.perf_counter() - t0:.1f} s)")
    best = max(results, key=lambda k: results[k][0])
    f1, pred = results[best]
    names = [LABELS[c] for c in present]
    report = classification_report(y, pred, labels=present, target_names=names, digits=3, zero_division=0)
    cm = confusion_matrix(y, pred, labels=present)
    print(f"\nwindow classification, {best}:\n{report}")

    # event-level: the live recognizer on held-out sessions
    ev_rows = []
    if len(paths) >= 2:
        for k, s in enumerate(sessions):
            m = make_model(best).fit(X[g != k], y[g != k])
            ev = evaluate_events({"model": m, "window": WINDOW}, s.frames, s.strokes, s.left_handed)
            ev_rows.append((s.name, ev))
        tot = {key: sum(r[key] for _, r in ev_rows) for key in ("strokes", "detected", "correct_label",
                                                              "false_alarms", "minutes")}
        lat = sorted(r["median_latency_s"] for _, r in ev_rows if r["median_latency_s"] == r["median_latency_s"])
        print("live recognizer on held-out sessions:")
        print(f"  detected {tot['detected']}/{tot['strokes']} strokes, right label {tot['correct_label']}, "
              f"{tot['false_alarms']} false alarms in {tot['minutes']:.1f} min, "
              f"median latency {1000 * lat[len(lat) // 2]:.0f} ms" if lat else "  no events")

    final = make_model(best).fit(X, y)
    metrics = {"split": split_name, "macro_f1": float(f1), "per_kind": {k: float(v[0]) for k, v in results.items()},
               "windows": int(len(y)), "sessions": [p.name for p in paths]}
    save_model(a.out, final, best, metrics)
    print(f"\nsaved {a.out} ({best})")

    rep = Path(a.report_dir)
    rep.mkdir(parents=True, exist_ok=True)
    lines = ["# Gesture classifier", "", f"Sessions: {', '.join(p.name for p in paths)}", "",
             f"Windows: {len(y)} of {WINDOW} frames. Evaluation: {split_name}.", "",
             "| model | macro F1 |", "|---|---|"] + [f"| {k} | {v[0]:.3f} |" for k, v in results.items()]
    lines += ["", f"Chosen: **{best}**", "", "```", report, "```", "", "Confusion matrix (rows = true, cols = predicted):",
              "", "| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    lines += [f"| {names[i]} | " + " | ".join(str(int(v)) for v in row) + " |" for i, row in enumerate(cm)]
    if ev_rows:
        lines += ["", "Live recognizer on held-out sessions:", "",
                  "| session | strokes | detected | right label | false alarms/min | median latency ms |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {n} | {r['strokes']} | {r['detected']} | {r['correct_label']} | "
                  f"{r['false_alarms_per_min']:.1f} | {1000 * r['median_latency_s']:.0f} |" for n, r in ev_rows]
    (rep / "gestures.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.5, 4))
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=30)
        ax.set_yticks(range(len(names)), names)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{best}, macro F1 {f1:.2f}")
        fig.tight_layout()
        fig.savefig(rep / "gesture_confusion.png", dpi=150)
    except ImportError:
        pass
    print(f"report: {rep / 'gestures.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
