"""Streamlit dashboard. Run with: python -m streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

from detect import BASE_DIR, ROAD_CLASSES, load_model, process_image, process_video

st.set_page_config(page_title="Road Object Detection", layout="wide")
st.title("Road Object Detection Using YOLOv8")
st.write("Upload a road image or MP4 video to find vehicles and people.")
st.caption("Student prototype only. Do not use it for real driving decisions.")


@st.cache_resource  # load the model only once
def get_model():
    return load_model()


confidence = st.slider("Confidence threshold", 0.10, 0.90, 0.40, 0.05)
uploaded = st.file_uploader("Choose a file", type=["jpg", "jpeg", "png", "mp4"])

if uploaded:
    is_video = uploaded.name.lower().endswith(".mp4")

    st.subheader("Input")
    st.video(uploaded) if is_video else st.image(uploaded)

    # If the file or slider changes, the old result no longer applies
    current_key = (uploaded.file_id, confidence)

    if st.button("Run Detection", type="primary"):
        # Save the upload into the input folder
        folder = BASE_DIR / "input" / ("videos" if is_video else "images")
        folder.mkdir(parents=True, exist_ok=True)
        input_path = folder / Path(uploaded.name).name
        input_path.write_bytes(uploaded.getvalue())

        try:
            if is_video:
                bar = st.progress(0.0, text="Processing video...")
                output_path, counts = process_video(
                    get_model(), input_path, confidence,
                    on_progress=lambda p: bar.progress(p, text="Processing video..."),
                )
                bar.empty()
            else:
                with st.spinner("Detecting objects..."):
                    output_path, counts = process_image(get_model(), input_path, confidence)
            # Remember the result so it stays after clicking Download
            st.session_state["result"] = (current_key, output_path, counts)
        except Exception as error:
            st.error(f"Detection failed: {error}")

    result = st.session_state.get("result")
    if result and result[0] == current_key:
        _, output_path, counts = result

        st.subheader("Result")
        st.video(str(output_path)) if is_video else st.image(str(output_path))

        st.subheader("Highest count in one frame" if is_video else "Detected objects")
        table = pd.DataFrame(
            {"Category": list(ROAD_CLASSES.values()),
             "Count": [counts.get(name, 0) for name in ROAD_CLASSES.values()]}
        )
        st.dataframe(table, hide_index=True)

        st.download_button(
            "Download result",
            data=output_path.read_bytes(),
            file_name=output_path.name,
            mime="video/mp4" if is_video else "image/jpeg",
        )
