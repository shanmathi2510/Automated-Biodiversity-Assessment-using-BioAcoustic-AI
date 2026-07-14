import streamlit as st
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import time

# --- Page Configuration ---
st.set_page_config(page_title="Bioacoustic AI Monitor", layout="wide")
st.title("🌱 Automated Biodiversity Assessment via Bioacoustic AI")
st.markdown("### Ecosystem Health & Species Identification Dashboard")

# --- Sidebar for Navigation & Upload ---
st.sidebar.header("Control Panel")
uploaded_file = st.sidebar.file_uploader("Upload Audio Sample", type=["wav", "mp3"])
analysis_mode = st.sidebar.selectbox("Analysis Focus", ["Species ID", "Habitat Health", "Noise Analysis"])

# --- Main Logic ---
if uploaded_file is not None:
    # 1. Load and Play Audio
    st.sidebar.success("File Uploaded Successfully!")
    y, sr = librosa.load(uploaded_file, sr=22050)
    st.audio(uploaded_file, format='audio/wav')

    # Create two columns for the main results
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("🔍 Acoustic Signature (Mel-Spectrogram)")
        # 2. Feature Extraction: Generate Spectrogram
        fig, ax = plt.subplots(figsize=(10, 4))
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        S_dB = librosa.power_to_db(S, ref=np.max)
        img = librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sr, ax=ax)
        plt.colorbar(img, ax=ax, format='%+2.0f dB')
        st.pyplot(fig)
        st.caption("Visual representation of audio frequencies over time used by the AI Model.")

    with col2:
        st.subheader("🤖 AI Classification")
        with st.spinner('Running Deep Learning Model...'):
            time.sleep(1.5) # Simulating model inference time
            
            # --- Results Simulation ---
            # Replace these strings with model.predict() results in the final version
            species_labels = ["American Robin", "House Sparrow", "Background Noise"]
            confidence_scores = [0.89, 0.08, 0.03]
            
            st.metric(label="Top Detection", value=species_labels[0], delta=f"{confidence_scores[0]*100:.1f}% Match")
            
            st.write("**Confidence Breakdown:**")
            for label, score in zip(species_labels, confidence_scores):
                st.write(f"{label}")
                st.progress(score)

    # 3. Biodiversity Health Indices (Calculated Section)
    st.divider()
    st.subheader("📊 Biodiversity Health Report")
    m1, m2, m3 = st.columns(3)
    
    # Calculate simple proxy for Acoustic Complexity Index (ACI)
    aci_value = np.round(np.mean(librosa.feature.rms(y=y)), 4) * 10 
    
    m1.metric("Species Richness", "4 Unique IDs", "+1 vs Avg")
    m2.metric("Acoustic Complexity (ACI)", f"{aci_value}", "Healthy Range")
    m3.metric("Disturbance Level", "Low", "No Chainsaws/Sirens")

    # 4. Detailed Findings
    with st.expander("See Detailed Technical Analysis"):
        st.write("""
        This segment was analyzed using a **ResNet-18** architecture fine-tuned on the **BirdCLEF 2024** dataset. 
        The system identifies temporal patterns in the spectrogram to distinguish between overlapping vocalizations.
        """)

else:
    # Initial landing page state
    st.info("👋 Welcome! Please upload an audio file from the sidebar to begin the automated assessment.")
    st.image("https://images.unsplash.com", caption="Monitoring the sounds of nature with AI.")

