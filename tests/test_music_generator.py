import unittest
import wave
from io import BytesIO

from music_generator import (
    create_midi,
    extract_note_sequence,
    generate_notes,
    synthesize_wav,
    train_model,
)


class MusicGeneratorTests(unittest.TestCase):
    def test_midi_round_trip_preserves_pitch_sequence(self):
        pitches = [60, 64, 67, 65, 62]
        midi_data = create_midi(pitches, bpm=100)

        self.assertEqual(extract_note_sequence(midi_data), pitches)

    def test_wav_preview_is_playable_pcm(self):
        wav_data = synthesize_wav([60, 64, 67], bpm=120)

        with wave.open(BytesIO(wav_data), "rb") as audio:
            self.assertEqual(audio.getnchannels(), 1)
            self.assertEqual(audio.getsampwidth(), 2)
            self.assertGreater(audio.getnframes(), 0)

    def test_trained_model_generates_only_pitches_from_its_corpus(self):
        sequence = [60, 62, 64, 65, 67, 65, 64, 62] * 4
        model, vocabulary = train_model([sequence], sequence_length=4, epochs=1, batch_size=8)

        generated = generate_notes(
            model,
            vocabulary,
            sequence,
            note_count=12,
            sequence_length=4,
        )

        self.assertEqual(len(generated), 12)
        self.assertTrue(set(generated).issubset(set(sequence)))

    def test_training_rejects_tracks_shorter_than_context(self):
        with self.assertRaisesRegex(ValueError, "At least one MIDI track"):
            train_model([[60, 62, 64]], sequence_length=4, epochs=1)


if __name__ == "__main__":
    unittest.main()
