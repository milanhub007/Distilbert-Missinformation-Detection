"""
dashboard.py
============
Streamlit dashboard that calls the FastAPI service LIVE and displays
whatever it returns -- it does NOT read the BigQuery predictions table.

This means:
    - Your FastAPI app.py MUST be running first (in another terminal):
          uvicorn app:app --reload --port 8000
    - Then run this dashboard:
          streamlit run dashboard.py
    - Opens at http://localhost:8501


Flow:  you click "Score latest articles"  ->  Streamlit calls the API
       ->  the API pulls articles from BigQuery, scores them, returns JSON
       ->  this page displays that JSON as metrics, charts, and a table.
"""

import requests
import pandas as pd
import altair as alt
import streamlit as st

# -----------------------------------------------
# CONFIG
# -----------------------------------------------
API_URL = "http://localhost:8000"   # where app.py is running

st.set_page_config(page_title="Misinformation Detector", layout="wide")
st.title("Misinformation Detector")
st.caption("Live predictions from the FastAPI service")

# -----------------------------------------------
# SIDEBAR CONTROLS
# -----------------------------------------------
st.sidebar.header("Run a scoring request")
limit = st.sidebar.slider("How many articles to score", 1, 200, 20)
write_back = st.sidebar.checkbox("Also save to BigQuery", value=False)
go = st.sidebar.button("Score latest articles", type="primary")

# -----------------------------------------------
# CALL THE API WHEN THE BUTTON IS PRESSED
# Results are kept in session_state so they survive Streamlit's reruns.
# -----------------------------------------------
if go:
    try:
        resp = requests.get(
            f"{API_URL}/predict/latest",
            params={"limit": limit, "write_back": str(write_back).lower()},
            timeout=120,   # scoring can take a little while
        )
        resp.raise_for_status()
        st.session_state["result"] = resp.json()
    except requests.exceptions.ConnectionError:
        st.error(
            "Could not reach the API. Is app.py running?\n\n"
            "Start it in another terminal with:\n"
            "    uvicorn app:app --reload --port 8000"
        )
        st.stop()
    except Exception as e:
        st.error(f"Request failed: {e}")
        st.stop()

# -----------------------------------------------
# NOTHING SCORED YET -> prompt and stop
# -----------------------------------------------
if "result" not in st.session_state:
    st.info("Set the options in the sidebar and click **Score latest articles** to begin.")
    st.stop()

result = st.session_state["result"]
df = pd.DataFrame(result["predictions"])

if len(df) == 0:
    st.warning("The API returned no articles. Check that news_clean has rows.")
    st.stop()

# -----------------------------------------------
# HEADLINE METRICS  (straight from the API's summary fields)
# -----------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Scored", result["scored"])
c2.metric("Predicted fake", result["predicted_fake"])
c3.metric("Predicted real", result["predicted_real"])
c4.metric("Saved to BigQuery", "Yes" if result["written_to_bigquery"] else "No")

st.divider()

# -----------------------------------------------
# CHARTS
# -----------------------------------------------
left, right = st.columns(2)

with left:
    st.subheader("Fake vs Real")
    counts = (
        df["predicted_label"].value_counts().rename_axis("label").reset_index(name="count")
    )
    st.altair_chart(
        alt.Chart(counts).mark_bar().encode(x="label", y="count", color="label")
        .properties(height=300),
        use_container_width=True,
    )

with right:
    st.subheader("Confidence distribution")
    st.caption("Lots of mass near 0.5 means the model is unsure on live data.")
    st.altair_chart(
        alt.Chart(df).mark_bar().encode(
            alt.X("fake_probability", bin=alt.Bin(maxbins=20), title="fake probability"),
            alt.Y("count()", title="articles"),
        ).properties(height=300),
        use_container_width=True,
    )

st.divider()

# -----------------------------------------------
# HIGHEST-CONFIDENCE FAKE
# -----------------------------------------------
st.subheader("Highest-confidence 'fake' predictions")
top_fake = (
    df[df["predicted_label"] == "fake"]
    .sort_values("fake_probability", ascending=False)
    .head(10)[["title", "fake_probability", "url"]]
)
st.dataframe(top_fake, use_container_width=True, hide_index=True)

# -----------------------------------------------
# FULL TABLE
# -----------------------------------------------
st.subheader("All scored articles")
st.dataframe(
    df[["title", "predicted_label", "fake_probability", "confidence", "url"]]
    .sort_values("confidence", ascending=False),
    use_container_width=True,
    hide_index=True,
)