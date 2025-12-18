# src/dashboard/streamlit_dashboard.py

import time
import pandas as pd
import streamlit as st

from utils.config import DATA_LOG_CSV
from utils.helpers import ensure_log_files_exist


def load_data():
    ensure_log_files_exist()
    try:
        df = pd.read_csv(DATA_LOG_CSV)
    except Exception:
        df = pd.DataFrame(columns=[
            "timestamp",
            "eye_status",
            "blink_rate",
            "face_present",
            "distance_status",
            "voice_rms",
            "voice_stress",
        ])
    return df


def main():
    st.title("Human Awareness Monitoring – Web Dashboard")
    st.write("Live metrics from eye, face and voice monitoring.")

    refresh_sec = st.sidebar.slider("Auto-refresh (seconds)", 2, 20, 5)

    placeholder = st.empty()

    while True:
        with placeholder.container():
            df = load_data()
            if df.empty:
                st.warning("No data logged yet. Run the main dashboard first.")
            else:
                st.subheader("Latest Status")

                latest = df.iloc[-1]

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Eye Status", latest["eye_status"])
                    st.metric("Blinks/min", f"{latest['blink_rate']:.0f}")
                with col2:
                    st.metric("Face Present", str(latest["face_present"]))
                    st.metric("Distance", latest["distance_status"])
                with col3:
                    st.metric("Voice Stress", latest["voice_stress"])
                    st.metric("Voice RMS", f"{latest['voice_rms']:.3f}")

                st.subheader("Trend – Blink Rate")
                st.line_chart(df.set_index("timestamp")["blink_rate"])

                st.subheader("Trend – Voice RMS")
                st.line_chart(df.set_index("timestamp")["voice_rms"])

        time.sleep(refresh_sec)


if __name__ == "__main__":
    main()
