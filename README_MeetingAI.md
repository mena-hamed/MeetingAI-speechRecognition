# MeetingAI — Intelligent Meeting Assistant

MeetingAI is a speech-recognition and speaker-diarization project developed for the Speech Recognition Final Project at Alexandria National University. It processes meeting recordings, detects speech segments, transcribes speech with Whisper, groups speech windows by speaker, and presents a timestamped transcript.

The project uses the **AMI Meeting Corpus** for English meeting-domain training and evaluation. It uses the multilingual `openai/whisper-small` checkpoint so that automatic language detection and multilingual inference can also be demonstrated. The AMI corpus itself is English; Arabic performance is not claimed to have been fine-tuned or evaluated with Arabic reference transcripts.

> **Implementation status:** The Kaggle notebook contains implementations for dataset preparation, Whisper LoRA fine-tuning, VAD, ECAPA-TDNN diarization, transcript alignment, evaluation, and a Gradio demonstration interface. Some later-added notebook cells are marked as requiring execution and testing in Kaggle. The repository's Streamlit `app.py` is a separate application entry point; its available implementation should not be described as having complete Whisper and diarization integration unless that integration is verified in the current source. Code being present in a notebook does not by itself prove that the complete pipeline has run successfully.

## Team members and responsibilities

The responsibilities below are assigned according to the modules present in the project notebook and the agreed team division. They identify module ownership, not a claim that every module has passed final end-to-end testing.

| # | Team member | Student ID | Assigned module |
|---|---|---:|---|
| 1 | Menna Hamed Makram | 205236 | Whisper LoRA fine-tuning, checkpoint selection, and ASR evaluation |
| 2 | Duha Aly Elsayed | 2305237 | GUI development and application integration |
| 3 | Jessica Sobhy | 2305018 | Whisper transcription, timestamp handling, and transcript alignment |
| 4 | Moataz Mahmoud Shabaan | 2305219 | ECAPA-TDNN speaker embeddings, K-means diarization, and speaker evaluation |
| 5 | Moamen Mahmoud Shabaan | 2305520 | Energy-based voice activity detection (VAD) |
| 6 | Malak Walid Abdelaal | 205235 | AMI dataset preparation, XML annotation parsing, and audio preprocessing |

## Main features implemented in the notebook

- **AMI data preparation:** download/locate the 60 Edinburgh Scenario mixed-headset recordings and the official manual annotations; parse XML annotations and prepare timestamped clips.
- **Fixed dataset split:** keep complete meeting sessions together across training, validation, and test sets.
- **Audio preprocessing:** load meeting audio, convert to mono 16 kHz, and prepare audio features for inspection.
- **Voice activity detection:** energy-based detection with configurable threshold, interval merging, and bounded speech chunks.
- **Speech recognition:** baseline and LoRA fine-tuned Whisper transcription.
- **Multilingual inference:** automatic language detection per speech chunk using multilingual Whisper. The AMI fine-tuning data is English; Arabic inference uses the pretrained multilingual capability.
- **Speaker diarization:** frozen SpeechBrain ECAPA-TDNN embeddings, normalized embeddings, K-means clustering, and merging of adjacent speaker windows.
- **Transcript alignment:** associate recognized text with diarized speaker turns using timestamps. The notebook uses approximate proportional word timing rather than forced alignment.
- **Evaluation:** compare baseline and fine-tuned Whisper with WER and processing time; evaluate speaker-turn agreement with a documented label-matching metric.
- **GUI demonstration:** Gradio interface for audio upload, speaker-count selection, model mode, visualizations, transcript search, and TXT/JSON export.

## Dataset

The project specification requires the AMI Meeting Corpus Edinburgh Scenario Meetings, sessions ES2002–ES2016, parts a–d (60 mixed-headset WAV files).

Official sources:

- [AMI mixed-headset WAV directory](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/HeadsetAudio/)
- [AMI download page](https://groups.inf.ed.ac.uk/ami/download/)
- [AMI manual annotations v1.6.2 ZIP](https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip)

The fixed meeting-level split is:

| Split | Sessions | Recordings |
|---|---|---:|
| Training | ES2002, ES2005–ES2010, ES2012–ES2013, ES2015–ES2016 | 44 |
| Validation | ES2003, ES2011 | 8 |
| Test | ES2004, ES2014 | 8 |

Test annotations must only be used for evaluation, not as model input during training or inference.

The original audio and annotation archive are not intended to be committed to GitHub because of their size and dataset distribution constraints.

## Models and methods

| Component | Model / method |
|---|---|
| Speech recognition | Hugging Face `openai/whisper-small` (multilingual) |
| Fine-tuning | Parameter-efficient fine-tuning with LoRA |
| Speaker embeddings | SpeechBrain `speechbrain/spkrec-ecapa-voxceleb` |
| Speaker clustering | Scikit-learn K-means |
| VAD | Short-frame energy-based VAD |
| Audio features | Librosa waveform, mel spectrogram, and MFCC features |
| GUI notebook demo | Gradio |
| Repository application entry point | Streamlit (`app.py`) |

## Kaggle notebook

The end-to-end notebook is designed to run in a Kaggle GPU session. It includes data preparation, model fine-tuning, inference, diarization, evaluation, and a Gradio demo.

Before running:

1. Open the notebook in Kaggle.
2. Enable GPU and Internet access in notebook settings.
3. Attach the required AMI dataset if the notebook is configured to read it from Kaggle Inputs; otherwise use the notebook's download cell.
4. Run the notebook from top to bottom.
5. Review the output of the training, test evaluation, diarization evaluation, and GUI cells. Do not report a cell as tested unless it completed successfully.

Notebook filename in the project materials: `MeetingAI_Complete_Kaggle.ipynb`.

## Run the repository application

Clone the repository:

```bash
git clone https://github.com/mena-hamed/MeetingAI-speechRecognition.git
cd MeetingAI-speechRecognition
```

Install Git LFS and retrieve the model weights:

```bash
git lfs install
git lfs pull
```

Create and activate a virtual environment.

**Windows PowerShell:**

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies and launch the Streamlit application:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The repository application and the notebook's Gradio demonstration are separate entry points. Check the current `app.py` integration before treating every notebook capability as available in the Streamlit interface.

## Evaluation artifacts

The repository materials include evaluation outputs such as:

- `verified_whisper_evaluation.json`
- `verified_whisper_predictions.csv`
- `speaker_diarization_evaluation.csv`
- `whisper_manifest.csv`
- `ami_segments_clean.csv`

Use the JSON and CSV outputs as the source of recorded results. Before publishing a single headline WER comparison, verify that baseline and fine-tuned predictions were evaluated with identical segmentation, decoding, and text normalization. The project materials contain more than one baseline WER value, so this README intentionally does not select one as the definitive result.



## Project information

- **Project:** MeetingAI — Intelligent Meeting Assistant
- **Institution:** Alexandria National University
- **Course:** Speech Recognition Final Project
- **GitHub repository:** [mena-hamed/MeetingAI-speechRecognition](https://github.com/mena-hamed/MeetingAI-speechRecognition)
