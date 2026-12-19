
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import json

from config.settings import (
    DEFAULT_VAD_THRESHOLD_DB,
    DEFAULT_FRAME_DURATION_MS
)
from src.audio_processing.audio_loader import load_audio
from src.audio_processing.features import (
    extract_mfcc,
    create_spectrogram
)
from src.vad.energy_vad import detect_speech
from src.transcription.whisper_engine import WhisperEngine
from src.diarization.engine import DiarizationEngine


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MeetingAI",
    page_icon="🎙️",
    layout="wide"
)

st.title("🎙️ MeetingAI")
st.caption("Intelligent Meeting Assistant")


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def detect_display_language(text):
    """
    Identify whether the recognized text is Arabic or English.
    Whisper itself performs automatic audio-language detection.
    """
    if not text or not text.strip():
        return "Unknown"

    arabic_chars = sum(
        1 for char in text
        if "\u0600" <= char <= "\u06FF"
    )

    english_chars = sum(
        1 for char in text
        if ("a" <= char.lower() <= "z")
    )

    if arabic_chars > english_chars:
        return "Arabic"

    if english_chars > 0:
        return "English"

    return "Unknown"


def make_waveform(audio, sr):
    times = np.arange(len(audio)) / sr

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(times, audio, linewidth=0.4)
    ax.set_title("Audio Waveform")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.2)
    fig.tight_layout()

    return fig


def make_spectrogram(audio, sr):
    mel_db = create_spectrogram(audio, sample_rate=sr)

    fig, ax = plt.subplots(figsize=(12, 4))

    librosa.display.specshow(
        mel_db,
        sr=sr,
        x_axis="time",
        y_axis="mel",
        ax=ax
    )

    ax.set_title("Mel Spectrogram")
    fig.colorbar(
        ax.collections[0],
        ax=ax,
        format="%+2.0f dB"
    )

    fig.tight_layout()
    return fig


def make_mfcc(audio, sr):
    mfcc = extract_mfcc(
        audio,
        sample_rate=sr,
        n_mfcc=13
    )

    fig, ax = plt.subplots(figsize=(12, 4))

    image = librosa.display.specshow(
        mfcc,
        sr=sr,
        x_axis="time",
        ax=ax
    )

    ax.set_title("MFCC Features")
    ax.set_ylabel("MFCC Coefficients")
    fig.colorbar(image, ax=ax)

    fig.tight_layout()
    return fig


def format_time(seconds):
    minutes = int(seconds // 60)
    remaining_seconds = seconds % 60
    return f"{minutes:02d}:{remaining_seconds:05.2f}"


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

st.sidebar.header("Processing Settings")

speaker_count = st.sidebar.selectbox(
    "Expected number of speakers",
    [2, 3, 4],
    index=1
)

model_choice = st.sidebar.selectbox(
    "Speech recognition model",
    ["Fine-tuned Whisper", "Baseline Whisper"]
)

vad_threshold = st.sidebar.slider(
    "VAD energy threshold (dB)",
    min_value=-70,
    max_value=-10,
    value=DEFAULT_VAD_THRESHOLD_DB
)


# --------------------------------------------------
# AUDIO UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a WAV or MP3 meeting recording",
    type=["wav", "mp3"]
)

if uploaded_file is not None:

    try:
        audio, sr = load_audio(uploaded_file)

        if audio is None or len(audio) == 0:
            st.error("The uploaded audio is empty.")
            st.stop()

        duration = len(audio) / sr

        # Clear previous results when a new recording is uploaded.
        upload_signature = (
            uploaded_file.name,
            uploaded_file.size
        )

        if st.session_state.get("upload_signature") != upload_signature:
            st.session_state.pop("meeting_results", None)
            st.session_state.pop("model_used", None)
            st.session_state["upload_signature"] = upload_signature

        # --------------------------------------------------
        # AUDIO INFORMATION
        # --------------------------------------------------

        st.subheader("Audio Information")

        col1, col2, col3 = st.columns(3)

        col1.metric("Duration", format_time(duration))
        col2.metric("Sample Rate", f"{sr} Hz")
        col3.metric("Expected Speakers", speaker_count)

        st.subheader("Audio Playback")
        st.audio(audio, sample_rate=sr)

        # --------------------------------------------------
        # AUDIO VISUALIZATIONS
        # --------------------------------------------------

        st.divider()
        st.subheader("Audio Analysis")

        with st.expander("View Waveform", expanded=True):
            fig = make_waveform(audio, sr)
            st.pyplot(fig)
            plt.close(fig)

        with st.expander("View Mel Spectrogram"):
            fig = make_spectrogram(audio, sr)
            st.pyplot(fig)
            plt.close(fig)

        with st.expander("View MFCC Features"):
            fig = make_mfcc(audio, sr)
            st.pyplot(fig)
            plt.close(fig)

        # --------------------------------------------------
        # PROCESS MEETING
        # --------------------------------------------------

        if st.button("Process Meeting", type="primary"):

            try:
                # VAD
                with st.spinner("Detecting speech..."):

                    speech_chunks = detect_speech(
                        audio,
                        sample_rate=sr,
                        threshold_db=vad_threshold,
                        frame_duration_ms=DEFAULT_FRAME_DURATION_MS
                    )

                if not speech_chunks:
                    st.warning(
                        "No speech was detected. "
                        "Try adjusting the VAD threshold."
                    )
                    st.stop()

                st.success(
                    f"Detected {len(speech_chunks)} speech segments."
                )

                # Whisper
                with st.spinner("Loading Whisper model..."):
                    whisper = WhisperEngine(model_choice)

                st.info(f"Using: {whisper.model_name}")

                # Speaker diarization
                with st.spinner("Identifying speakers..."):

                    diarizer = DiarizationEngine()

                    speaker_segments = diarizer.identify_speakers(
                        audio,
                        speech_chunks,
                        speaker_count
                    )

                if not speaker_segments:
                    st.warning(
                        "Speech was detected, but no segments were "
                        "long enough for speaker identification."
                    )
                    st.stop()

                # Transcription
                results = []

                progress = st.progress(0)
                status = st.empty()

                for index, segment in enumerate(speaker_segments):

                    start = int(segment["start"] * sr)
                    end = int(segment["end"] * sr)

                    audio_segment = audio[start:end]

                    if len(audio_segment) == 0:
                        continue

                    status.write(
                        f"Transcribing segment {index + 1} "
                        f"of {len(speaker_segments)}..."
                    )

                    # No language parameter:
                    # Whisper automatically detects each segment's language.
                    text = whisper.transcribe(audio_segment)

                    detected_language = detect_display_language(text)

                    results.append({
                        "Start": round(segment["start"], 2),
                        "End": round(segment["end"], 2),
                        "Speaker": segment["speaker"],
                        "Language": detected_language,
                        "Transcript": text
                    })

                    progress.progress(
                        (index + 1) / len(speaker_segments)
                    )

                status.empty()

                if not results:
                    st.warning("No transcription results were produced.")
                    st.stop()

                df = pd.DataFrame(results)

                df = df.sort_values(
                    by="Start"
                ).reset_index(drop=True)

                st.session_state["meeting_results"] = df
                st.session_state["model_used"] = whisper.model_name

                st.success("Meeting processing completed!")

            except Exception as error:
                st.error(f"Processing failed: {error}")

        # --------------------------------------------------
        # SEARCHABLE TRANSCRIPT
        # --------------------------------------------------

        if "meeting_results" in st.session_state:

            df = st.session_state["meeting_results"]

            st.divider()
            st.subheader("Meeting Transcript")

            st.caption(
                f"Speech recognition model: "
                f"{st.session_state['model_used']}"
            )

            # Search and filters
            search_col, speaker_col, language_col = st.columns(3)

            search_text = search_col.text_input(
                "Search transcript",
                placeholder="Search for a word or phrase..."
            )

            speakers = ["All"] + sorted(
                df["Speaker"].dropna().unique().tolist()
            )

            selected_speaker = speaker_col.selectbox(
                "Filter by speaker",
                speakers
            )

            languages = ["All"] + sorted(
                df["Language"].dropna().unique().tolist()
            )

            selected_language = language_col.selectbox(
                "Filter by language",
                languages
            )

            filtered_df = df.copy()

            if search_text:
                filtered_df = filtered_df[
                    filtered_df["Transcript"].str.contains(
                        search_text,
                        case=False,
                        na=False
                    )
                ]

            if selected_speaker != "All":
                filtered_df = filtered_df[
                    filtered_df["Speaker"] == selected_speaker
                ]

            if selected_language != "All":
                filtered_df = filtered_df[
                    filtered_df["Language"] == selected_language
                ]

            st.caption(
                f"Showing {len(filtered_df)} of {len(df)} transcript segments."
            )

            st.dataframe(
                filtered_df,
                use_container_width=True,
                hide_index=True
            )

            # Speaker transcript
            st.subheader("Speaker Transcript")

            for _, row in filtered_df.iterrows():

                st.markdown(
                    f"**{row['Speaker']}** | "
                    f"{row['Language']} | "
                    f"{format_time(row['Start'])} - "
                    f"{format_time(row['End'])}"
                )

                st.write(row["Transcript"])
                st.divider()

            # --------------------------------------------------
            # EXPORT
            # --------------------------------------------------

            st.subheader("Export Transcript")

            transcript_text = "\n\n".join(
                f"[{format_time(row['Start'])} - "
                f"{format_time(row['End'])}] "
                f"{row['Speaker']} ({row['Language']}): "
                f"{row['Transcript']}"
                for _, row in df.iterrows()
            )

            json_data = df.to_json(
                orient="records",
                indent=4,
                force_ascii=False
            )

            export_col1, export_col2, export_col3 = st.columns(3)

            export_col1.download_button(
                "Download TXT",
                data=transcript_text,
                file_name="meeting_transcript.txt",
                mime="text/plain"
            )

            export_col2.download_button(
                "Download JSON",
                data=json_data.encode("utf-8"),
                file_name="meeting_transcript.json",
                mime="application/json"
            )

            export_col3.download_button(
                "Download CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="meeting_transcript.csv",
                mime="text/csv"
            )

    except Exception as error:
        st.error(
            f"Could not load this audio file. "
            f"Please check that it is a valid WAV or MP3 recording. "
            f"Details: {error}"
        )
