"""Streamlit dashboard: predicted risers (batch + live) and per-track drill-down.

    streamlit run ui/app.py
"""

from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

API = os.environ.get("LB_API_URL", "http://localhost:8000")
MLFLOW_UI = os.environ.get("LB_MLFLOW_PUBLIC_URL", "http://localhost:5001")

st.set_page_config(page_title="Viral Track Forecast", layout="wide")


def api(path: str, **params):
    try:
        r = requests.get(f"{API}{path}", params=params, timeout=10)
        if r.status_code == 404 and path.startswith("/track/"):
            st.info("No current score for this track (it may have dropped off the board).")
            return None
        r.raise_for_status()
        return r.json()
    except requests.RequestException as exc:
        st.error(f"API error on {path}: {exc}")
        return None


SCORE = "viral score"  # uncalibrated model score x 100, for ranking only


def board_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.insert(0, "rank", range(1, len(df) + 1))
    df["track"] = df["artist_name"].fillna("?") + " - " + df["recording_name"].fillna("?")
    df[SCORE] = (df["score"] * 100).round(1)
    df["growth 1w"] = df["growth_1w"].round(2)
    cols = ["rank", "track", SCORE, "listeners", "growth 1w", "week"]
    if df.get("week_progress") is not None and df["week_progress"].notna().any():
        df["week seen %"] = (df["week_progress"] * 100).round(0)
        cols.append("week seen %")
    return df[[*cols, "track_key"]]


st.title("ListenBrainz Viral Track Forecast")
st.caption("Ranks tracks by how likely their weekly listeners are to at least triple (to 30 or more) within "
           "the next two weeks. The viral score (0-100) is the model's raw output: use it to compare tracks, "
           "not as a probability, because the model is trained with class weights and is not calibrated.")

health = api("/health") or {}
meta = api("/model") or {}
c1, c2, c3 = st.columns(3)
c1.metric("Model version", meta.get("version") or health.get("model_version") or "-")
c2.metric("Test AUC-PR", meta.get("test_auc_pr", "-"))
c3.metric("Baseline AUC-PR", meta.get("baseline_test_auc_pr", "-"))
st.markdown(f"[Open MLflow]({MLFLOW_UI}) - best model: `{meta.get('best_model', '-')}` - "
            f"scored week: `{meta.get('scored_week', '-')}`")

tab_live, tab_batch, tab_track = st.tabs(["Live (streaming)", "Weekly batch", "Track lookup"])

with tab_live:
    k = st.slider("How many tracks", 10, 100, 25, key="k_live")
    auto = st.toggle("Auto-refresh every 5 s", value=False)

    # A fragment re-runs only this board on its timer. A full-page sleep + st.rerun() here would
    # restart the script before the other tabs' code runs, leaving them empty while auto-refresh is on.
    @st.fragment(run_every=5 if auto else None)
    def live_board(k: int) -> None:
        rows = api("/leaderboard", source="live", k=k) or []
        stream = (api("/model") or {}).get("stream") or {}
        if stream:
            st.metric("Live micro-batch", stream.get("batch_id", "-"))
        if rows:
            st.caption("Partial weeks are projected to a full week; 'week seen %' shows how much of the week "
                       "the stream has observed.")
            st.dataframe(board_frame(rows), hide_index=True, use_container_width=True)
        else:
            st.info("No live scores yet - start the stream replay (`make stream`).")

    live_board(k)

with tab_batch:
    k = st.slider("How many tracks", 10, 200, 50, key="k_batch")
    rows = api("/leaderboard", source="batch", k=k) or []
    df = board_frame(rows)
    st.dataframe(df, hide_index=True, use_container_width=True)
    if not df.empty:
        st.bar_chart(df.head(20).set_index("track")[SCORE])

with tab_track:
    q = st.text_input("Search artist or title")
    key = None
    if len(q) >= 2:
        hits = api("/search", q=q) or []
        if hits:
            choice = st.selectbox("Matches", hits, format_func=lambda h: h["label"])
            key = choice["track_key"]
        else:
            st.warning("No match among published tracks.")
    if key:
        t = api(f"/track/{key}")
        if t:
            st.subheader(f"{t.get('artist_name', '')} - {t.get('recording_name', '')}")
            a, b, c = st.columns(3)
            a.metric("Viral score (0-100)", f"{float(t.get('score', 0)) * 100:.1f}",
                     help="Uncalibrated model score for ranking, not a probability.")
            b.metric("Listeners this week", t.get("listeners", "-"))
            g = t.get("growth_1w")
            c.metric("Growth vs last week", f"{float(g):.2f}" if g not in (None, "") else "-")
            live = t.get("live")
            if live:
                st.caption(f"Live stream: score {float(live.get('score', 0)) * 100:.1f} for week "
                           f"{live.get('week', '?')} ({float(live.get('week_progress') or 0) * 100:.0f}% observed)")
            if t.get("history"):
                hist = pd.DataFrame(t["history"]).set_index("week")
                st.line_chart(hist["listeners"])
            with st.expander("All features"):
                st.json({k: v for k, v in t.items() if k not in ("history", "live")})
