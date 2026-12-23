"""MIDI preprocessing, LSTM training, and music export helpers."""

from __future__ import annotations

import io
import math
import wave
from typing import Callable

import mido
import numpy as np


class NoteLSTM:
    """A compact NumPy LSTM that predicts the next MIDI pitch."""

    def __init__(self, vocabulary_size: int, hidden_size: int = 48):
        self.vocabulary_size = vocabulary_size
        self.hidden_size = hidden_size
        rng = np.random.default_rng()
        scale = 0.08
        self.input_weights = rng.normal(
            0, scale, (vocabulary_size, hidden_size * 4)
        ).astype(np.float32)
        self.recurrent_weights = rng.normal(
            0, scale, (hidden_size, hidden_size * 4)
        ).astype(np.float32)
        self.gate_bias = np.zeros(hidden_size * 4, dtype=np.float32)
        self.gate_bias[hidden_size : hidden_size * 2] = 1.0
        self.output_weights = rng.normal(
            0, scale, (hidden_size, vocabulary_size)
        ).astype(np.float32)
        self.output_bias = np.zeros(vocabulary_size, dtype=np.float32)

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))

    def _forward(
        self, sequences: np.ndarray
    ) -> tuple[np.ndarray, list[tuple[np.ndarray, ...]]]:
        batch_size = sequences.shape[0]
        hidden = np.zeros((batch_size, self.hidden_size), dtype=np.float32)
        cell = np.zeros_like(hidden)
        caches = []
        one_hot = np.eye(self.vocabulary_size, dtype=np.float32)[sequences]

        for step in range(sequences.shape[1]):
            input_vector = one_hot[:, step, :]
            previous_hidden = hidden
            previous_cell = cell
            gates = (
                input_vector @ self.input_weights
                + previous_hidden @ self.recurrent_weights
                + self.gate_bias
            )
            input_gate, forget_gate, candidate, output_gate = np.split(
                gates, 4, axis=1
            )
            input_gate = self._sigmoid(input_gate)
            forget_gate = self._sigmoid(forget_gate)
            candidate = np.tanh(candidate)
            output_gate = self._sigmoid(output_gate)
            cell = forget_gate * previous_cell + input_gate * candidate
            hidden = output_gate * np.tanh(cell)
            caches.append(
                (
                    input_vector,
                    previous_hidden,
                    previous_cell,
                    input_gate,
                    forget_gate,
                    candidate,
                    output_gate,
                    cell,
                )
            )

        logits = hidden @ self.output_weights + self.output_bias
        return logits, caches

    def train_batch(
        self,
        sequences: np.ndarray,
        targets: np.ndarray,
        learning_rate: float,
    ) -> float:
        logits, caches = self._forward(sequences)
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        batch_size = len(targets)
        loss = -np.log(probabilities[np.arange(batch_size), targets] + 1e-9).mean()
        probabilities[np.arange(batch_size), targets] -= 1.0
        probabilities /= batch_size

        gradients = {
            "input_weights": np.zeros_like(self.input_weights),
            "recurrent_weights": np.zeros_like(self.recurrent_weights),
            "gate_bias": np.zeros_like(self.gate_bias),
            "output_weights": np.zeros_like(self.output_weights),
            "output_bias": probabilities.sum(axis=0),
        }
        final_hidden = caches[-1][6] * np.tanh(caches[-1][7])
        gradients["output_weights"] = final_hidden.T @ probabilities
        hidden_gradient = probabilities @ self.output_weights.T
        cell_gradient = np.zeros_like(hidden_gradient)

        for cache in reversed(caches):
            (
                input_vector,
                previous_hidden,
                previous_cell,
                input_gate,
                forget_gate,
                candidate,
                output_gate,
                cell,
            ) = cache
            tanh_cell = np.tanh(cell)
            output_gradient = hidden_gradient * tanh_cell
            cell_gradient += hidden_gradient * output_gate * (1.0 - tanh_cell**2)
            forget_gradient = cell_gradient * previous_cell
            input_gradient = cell_gradient * candidate
            candidate_gradient = cell_gradient * input_gate
            cell_gradient = cell_gradient * forget_gate

            gate_gradient = np.concatenate(
                (
                    input_gradient * input_gate * (1.0 - input_gate),
                    forget_gradient * forget_gate * (1.0 - forget_gate),
                    candidate_gradient * (1.0 - candidate**2),
                    output_gradient * output_gate * (1.0 - output_gate),
                ),
                axis=1,
            )
            gradients["input_weights"] += input_vector.T @ gate_gradient
            gradients["recurrent_weights"] += previous_hidden.T @ gate_gradient
            gradients["gate_bias"] += gate_gradient.sum(axis=0)
            hidden_gradient = gate_gradient @ self.recurrent_weights.T

        gradient_norm = math.sqrt(
            sum(float(np.sum(gradient**2)) for gradient in gradients.values())
        )
        clip_scale = min(1.0, 5.0 / (gradient_norm + 1e-8))
        for name, gradient in gradients.items():
            setattr(self, name, getattr(self, name) - learning_rate * gradient * clip_scale)
        return float(loss)

    def predict_logits(self, sequence: list[int]) -> np.ndarray:
        logits, _ = self._forward(np.asarray([sequence], dtype=np.int64))
        return logits[0]


def extract_note_sequence(midi_data: bytes) -> list[int]:
    """Read a MIDI file and return its pitches in chronological order."""
    parsed = mido.MidiFile(file=io.BytesIO(midi_data))
    events: list[tuple[int, int, int]] = []
    event_order = 0
    for track in parsed.tracks:
        absolute_ticks = 0
        for message in track:
            absolute_ticks += message.time
            if message.type == "note_on" and message.velocity > 0:
                events.append((absolute_ticks, event_order, message.note))
                event_order += 1
    events.sort()
    return [pitch for _, _, pitch in events]


def _make_training_tensors(
    sequences: list[list[int]], vocabulary: list[int], sequence_length: int
) -> tuple[np.ndarray, np.ndarray]:
    pitch_to_token = {pitch: token for token, pitch in enumerate(vocabulary)}
    inputs: list[list[int]] = []
    targets: list[int] = []
    stride = max(1, sequence_length // 4)

    for pitches in sequences:
        tokens = [pitch_to_token[pitch] for pitch in pitches if pitch in pitch_to_token]
        for start in range(0, len(tokens) - sequence_length, stride):
            inputs.append(tokens[start : start + sequence_length])
            targets.append(tokens[start + sequence_length])

    if not inputs:
        raise ValueError(
            f"No training windows found. At least one MIDI track must contain "
            f"{sequence_length + 1} or more notes."
        )
    return np.asarray(inputs, dtype=np.int64), np.asarray(targets, dtype=np.int64)


def train_model(
    sequences: list[list[int]],
    sequence_length: int = 24,
    epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 0.003,
    on_epoch: Callable[[int, int, float], None] | None = None,
) -> tuple[NoteLSTM, list[int]]:
    """Train a CPU LSTM and return it with its ordered pitch vocabulary."""
    if not sequences or not any(sequences):
        raise ValueError("The uploaded MIDI corpus contains no notes.")
    if sequence_length < 2:
        raise ValueError("Sequence length must be at least 2.")
    if epochs < 1:
        raise ValueError("Training epochs must be at least 1.")

    vocabulary = sorted({pitch for sequence in sequences for pitch in sequence})
    inputs, targets = _make_training_tensors(sequences, vocabulary, sequence_length)
    model = NoteLSTM(len(vocabulary))
    rng = np.random.default_rng()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(targets))
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            total_loss += model.train_batch(
                inputs[batch_indices],
                targets[batch_indices],
                learning_rate,
            ) * len(batch_indices)
        if on_epoch is not None:
            on_epoch(epoch, epochs, total_loss / len(targets))

    return model, vocabulary


def generate_notes(
    model: NoteLSTM,
    vocabulary: list[int],
    seed_pitches: list[int],
    note_count: int = 64,
    sequence_length: int = 24,
    temperature: float = 0.9,
) -> list[int]:
    """Sample new pitches from a trained model, continuing a corpus seed."""
    if not seed_pitches:
        raise ValueError("A non-empty MIDI track is required as the generation seed.")
    if note_count < 1:
        raise ValueError("Generated note count must be at least 1.")
    if temperature <= 0:
        raise ValueError("Temperature must be greater than 0.")

    pitch_to_token = {pitch: token for token, pitch in enumerate(vocabulary)}
    seed_tokens = [pitch_to_token[pitch] for pitch in seed_pitches if pitch in pitch_to_token]
    if not seed_tokens:
        raise ValueError("The selected seed track has no pitches in the trained vocabulary.")

    generated: list[int] = []
    context = seed_tokens[-sequence_length:]
    rng = np.random.default_rng()
    for _ in range(note_count):
        logits = model.predict_logits(context) / temperature
        logits -= logits.max()
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()
        next_token = int(rng.choice(len(vocabulary), p=probabilities))
        generated.append(vocabulary[next_token])
        context = (context + [next_token])[-sequence_length:]
    return generated


def create_midi(pitches: list[int], bpm: int = 110, beats_per_note: float = 0.5) -> bytes:
    """Convert generated pitches into a downloadable MIDI file."""
    if not pitches:
        raise ValueError("At least one pitch is required to create a MIDI file.")
    if not 30 <= bpm <= 240:
        raise ValueError("Tempo must be between 30 and 240 BPM.")
    if beats_per_note <= 0:
        raise ValueError("Note duration must be greater than 0 beats.")

    midi_file = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi_file.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    note_duration = round(beats_per_note * midi_file.ticks_per_beat)
    for pitch in pitches:
        track.append(mido.Message("note_on", note=pitch, velocity=80, time=0))
        track.append(mido.Message("note_off", note=pitch, velocity=0, time=note_duration))
    midi_data = io.BytesIO()
    midi_file.save(file=midi_data)
    return midi_data.getvalue()


def synthesize_wav(
    pitches: list[int],
    bpm: int = 110,
    beats_per_note: float = 0.5,
    sample_rate: int = 22050,
) -> bytes:
    """Render a lightweight sine-wave preview without external audio tools."""
    if not pitches:
        raise ValueError("At least one pitch is required to create an audio preview.")
    if not 30 <= bpm <= 240:
        raise ValueError("Tempo must be between 30 and 240 BPM.")
    if beats_per_note <= 0:
        raise ValueError("Note duration must be greater than 0 beats.")

    duration = 60.0 / bpm * beats_per_note
    sample_count = max(1, round(duration * sample_rate))
    pcm = bytearray()
    for pitch in pitches:
        frequency = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        for index in range(sample_count):
            progress = index / sample_count
            envelope = min(1.0, progress * 18.0, (1.0 - progress) * 12.0)
            sample = int(8500 * envelope * math.sin(2.0 * math.pi * frequency * index / sample_rate))
            pcm.extend(sample.to_bytes(2, byteorder="little", signed=True))

    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)
    return audio.getvalue()
