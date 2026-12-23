from __future__ import annotations

import streamlit as st

from music_generator import (
    create_midi,
    extract_note_sequence,
    generate_notes,
    synthesize_wav,
    train_model,
)


st.set_page_config(
    page_title="Muse — AI Music Studio",
    page_icon="🎼",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
    :root { --ink: #e8e4dc; --muted: #9c9b95; --panel: #151a1b; --line: #2b3333; --lime: #c7f36b; }
    .stApp { background: #0e1213; color: var(--ink); }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    h1, h2, h3 { color: var(--ink) !important; }
    .hero { padding: 2rem 0 1.3rem; border-bottom: 1px solid var(--line); margin-bottom: 1.8rem; }
    .eyebrow { color: var(--lime); font-family: 'DM Mono', monospace; font-size: .75rem; letter-spacing: .14em; text-transform: uppercase; }
    .hero h1 { font-family: 'Playfair Display', serif; font-size: 3.5rem; letter-spacing: -.04em; margin: .25rem 0; }
    .hero p, .subtle { color: var(--muted); }
    .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 1.25rem 1.4rem; }
    .metric-label { color: var(--muted); text-transform: uppercase; letter-spacing: .1em; font: 11px 'DM Mono', monospace; }
    .metric-value { color: var(--lime); font: 600 1.65rem 'DM Mono', monospace; margin-top: .35rem; }
    div.stButton > button[kind="primary"] { background: var(--lime); color: #141914; border: 0; font-weight: 700; border-radius: 8px; }
    div.stButton > button { border-radius: 8px; }
    [data-testid="stFileUploader"] { background: var(--panel); border: 1px dashed #485351; border-radius: 12px; padding: .5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Generative music lab · LSTM</div>
      <h1>Muse<span style="color:#c7f36b">.</span></h1>
      <p>Teach a small recurrent neural network your musical language, then let it write the next phrase.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### 01 / Build your MIDI library")
st.markdown(
    '<p class="subtle">Upload MIDI tracks from any style. Muse extracts the melodic pitches and learns from their sequences; your uploads stay in this session.</p>',
    unsafe_allow_html=True,
)
uploaded_files = st.file_uploader(
    "Choose MIDI files",
    type=["mid", "midi"],
    accept_multiple_files=True,
    help="Upload one or more .mid or .midi files. Tracks need enough notes for the selected sequence length.",
)

uploaded_data = tuple((uploaded.name, uploaded.getvalue()) for uploaded in uploaded_files)


@st.cache_data(show_spinner="Reading MIDI tracks...")
def preprocess_corpus(files: tuple[tuple[str, bytes], ...]) -> tuple[dict[str, list[int]], dict[str, str]]:
    sequences: dict[str, list[int]] = {}
    errors: dict[str, str] = {}
    for filename, midi_data in files:
        try:
            pitches = extract_note_sequence(midi_data)
            if pitches:
                sequences[filename] = pitches
            else:
                errors[filename] = "No note events were found."
        except (OSError, ValueError, EOFError) as error:
            errors[filename] = str(error) or "The file could not be parsed as MIDI."
    return sequences, errors


corpus, file_errors = preprocess_corpus(uploaded_data) if uploaded_data else ({}, {})
total_notes = sum(len(sequence) for sequence in corpus.values())
metric_columns = st.columns(3)
metrics = (
    ("MIDI TRACKS", len(corpus)),
    ("NOTES LEARNED", total_notes),
    ("STYLE", "Yours"),
)
for column, (label, value) in zip(metric_columns, metrics):
    with column:
        st.markdown(
            f'<div class="panel"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>',
            unsafe_allow_html=True,
        )

if file_errors:
    with st.expander(f"Could not use {len(file_errors)} file(s)", expanded=True):
        for filename, message in file_errors.items():
            st.warning(f"{filename}: {message}")

st.divider()
st.markdown("### 02 / Train your model")
settings, training = st.columns([1, 1.35], gap="large")
with settings:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    sequence_length = st.slider("Context window (notes)", min_value=8, max_value=64, value=24)
    epochs = st.slider("Training epochs", min_value=1, max_value=100, value=20)
    st.caption("A longer context helps the model capture more of each phrase. Training runs locally on your CPU.")
    st.markdown("</div>", unsafe_allow_html=True)
with training:
    st.markdown(
        '<div class="panel"><strong>Next-note prediction</strong><p class="subtle">An embedding layer and LSTM learn pitch transitions from your MIDI corpus. No pretrained model or network connection is required.</p></div>',
        unsafe_allow_html=True,
    )
    train_clicked = st.button(
        "Train on this library",
        type="primary",
        disabled=not corpus,
        use_container_width=True,
    )

if train_clicked:
    progress = st.progress(0)
    training_status = st.empty()

    def report_progress(epoch: int, epoch_count: int, loss: float) -> None:
        progress.progress(epoch / epoch_count)
        training_status.caption(f"Epoch {epoch}/{epoch_count} · loss {loss:.3f}")

    try:
        model, vocabulary = train_model(
            list(corpus.values()),
            sequence_length=sequence_length,
            epochs=epochs,
            on_epoch=report_progress,
        )
        st.session_state["trained_model"] = {
            "model": model,
            "vocabulary": vocabulary,
            "sequences": corpus,
            "sequence_length": sequence_length,
        }
        st.success(f"Model trained on {len(corpus)} track(s) and {total_notes:,} notes.")
    except ValueError as error:
        st.error(str(error))

trained = st.session_state.get("trained_model")
if trained:
    st.divider()
    st.markdown("### 03 / Compose and export")
    track_names = list(trained["sequences"])
    generation_settings, generate_panel = st.columns([1, 1.35], gap="large")
    with generation_settings:
        seed_name = st.selectbox("Continue from", track_names)
        note_count = st.slider("New notes", min_value=16, max_value=128, value=64, step=8)
        temperature = st.slider(
            "Creativity",
            min_value=0.2,
            max_value=1.5,
            value=0.85,
            step=0.05,
            help="Lower values favor likely next notes; higher values encourage more variation.",
        )
        bpm = st.slider("Tempo (BPM)", min_value=50, max_value=180, value=110)
    with generate_panel:
        st.markdown(
            '<div class="panel"><strong>Make it yours</strong><p class="subtle">Generate a continuation, listen to a lightweight synthesized preview, and download the result as MIDI or WAV.</p></div>',
            unsafe_allow_html=True,
        )
        generate_clicked = st.button("Generate composition", type="primary", use_container_width=True)

    if generate_clicked:
        with st.spinner("Composing a new phrase..."):
            new_pitches = generate_notes(
                trained["model"],
                trained["vocabulary"],
                trained["sequences"][seed_name],
                note_count=note_count,
                sequence_length=trained["sequence_length"],
                temperature=temperature,
            )
            st.session_state["generated_pitches"] = new_pitches
            st.session_state["generated_bpm"] = bpm

    generated_pitches = st.session_state.get("generated_pitches")
    if generated_pitches:
        midi_data = create_midi(generated_pitches, bpm=st.session_state["generated_bpm"])
        wav_data = synthesize_wav(generated_pitches, bpm=st.session_state["generated_bpm"])
        st.audio(wav_data, format="audio/wav")
        download_columns = st.columns(2)
        with download_columns[0]:
            st.download_button(
                "Download MIDI",
                data=midi_data,
                file_name="muse-composition.mid",
                mime="audio/midi",
                use_container_width=True,
            )
        with download_columns[1]:
            st.download_button(
                "Download WAV preview",
                data=wav_data,
                file_name="muse-preview.wav",
                mime="audio/wav",
                use_container_width=True,
            )
        st.caption(
            f"Generated {len(generated_pitches)} notes · {st.session_state['generated_bpm']} BPM · "
            "WAV preview uses a simple synthesized tone; MIDI preserves the note events for use in a DAW."
        )
else:
    st.info("Upload MIDI tracks and train a model to unlock the composition studio.")
