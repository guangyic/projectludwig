# Project Ludwig: Music Generation through Deep Learning

---

## Introduction

Project Ludwig (full name: **Ludwig S.T. Meinung**) is a deep-learning system
that learns the musical style of a set of MIDI training pieces and generates
new compositions in that style.  It was originally built to generate piano
music in the style of Beethoven.

The name is a tribute to Ludwig van Beethoven and a subtle acronym: the
initials **L.S.T.M** stand for *Long Short-Term Memory* — the neural network
architecture at the heart of the project.  The word *Meinung* is German for
"mind" or "opinion", nodding at the philosophical question the project explores:

> *Can a machine learn to compose music that sounds genuinely human?*

If a listener cannot tell that a piece was machine-generated, the model has
in effect passed a musical [Turing Test](https://en.wikipedia.org/wiki/Turing_test).

---

## How It Works

### The Pipeline at a Glance

```
MIDI files
    │
    ▼
extract.py   ── parse notes & chords, build per-piece event dictionary
    │
    ▼
musicology.py ── encode notes as grammar strings  (C/S/R + duration + interval)
    │
    ▼
training.py  ── vectorise grammar, train 3-layer LSTM
    │
    ▼
main.py      ── sample model, decode grammar → music21 stream
    │
    ▼
check.py     ── prune duplicates, clamp octaves
    │
    ▼
Output MIDI  (midi/ludwig<N>_epochs.midi)
```

### Step 1 — Reading & Converting (`extract.py`)

Each MIDI file is parsed with [music21](http://web.mit.edu/music21/).  The
parser collapses all instrument parts into a single flat stream, then extracts:

- **Notes** — individual pitches (`music21.note.Note`) and their beat offsets.
- **Chords** — simultaneous pitches (`music21.chord.Chord`) and their offsets.

These are stored in a per-file dictionary so later steps can look up the
harmonic context (which chord is "current") at any beat position.

### Step 2 — Music Theory Encoding (`musicology.py`)

Each note is translated into a compact grammar token, for example:

```
C,0.500,<P4,m-2>
```

| Field | Meaning |
|-------|---------|
| `C`   | Note type: **C** = chord tone, **S** = scale tone, **R** = rest |
| `0.500` | Duration in quarter-note beats (0.125 = 8th, 0.25 = quarter, 0.5 = half, 1.0 = whole) |
| `<P4,m-2>` | Interval range from the previous note (upper bound, lower bound).  Only present from the second note onward. |

**Note-type classification priority:**
1. If the element is a rest → `R`
2. If the pitch is in the current chord → `C`
3. If the pitch is in the chord's major/minor scale → `S`
4. Otherwise → `C` (fallback)

All notes across all training pieces are concatenated into one flat **corpus**
of tokens.  The set of unique tokens forms the model's **vocabulary**.

### Step 3 — LSTM Training (`training.py`)

The LSTM learns to predict the *next* grammar token given a window of the
previous `bars` (default 100) tokens.

**Architecture:**
```
Input (batch, 100, N_vocab)
  ↓  LSTM(128, return_sequences=True)
  ↓  LSTM(128, return_sequences=True)
  ↓  LSTM(128, return_sequences=False)
  ↓  Dropout(0.2)
  ↓  Dense(N_vocab) + Softmax
Output: probability distribution over vocabulary
```

Training examples are constructed with a sliding window of stride 3.
The loss function is categorical cross-entropy; the optimiser is RMSprop.

### Step 4 — Generation (`main.py`)

After training, the model generates a new piece bar by bar:

1. A random chord from the training corpus is chosen to anchor the bar's harmony.
2. A random window from the corpus seeds the LSTM's context.
3. The model predicts tokens one at a time, sliding the context window forward
   with each prediction, until 4 beats have been accumulated.
4. The grammar string is decoded back to music21 Note/Rest objects
   (`musicology.unparse_rules`), constrained by the anchor chord.

**Softmax temperature (`DIVERSITY = 0.5`):**  Values below 1 make the model
more conservative (safer harmonies); values above 1 make it more exploratory
(and potentially more dissonant).

### Step 5 — Post-processing (`check.py`)

Three cleanup passes are applied before writing the output:

| Pass | Function | What it does |
|------|----------|--------------|
| 1 | `prune_rules` | Removes consecutive duplicate grammar tokens |
| 2 | `prune_notes` | Removes back-to-back notes with identical pitch + duration |
| 3 | `clean_up_notes` | Clamps all notes to octaves 3–7 (comfortable piano range) |

---

## Preparation

### Requirements

- **Python 3.8 or newer**
- Dependencies (install via pip):

```bash
pip install -r requirements.txt
```

`requirements.txt`:
```
tensorflow>=2.10.0
music21>=8.1.0
numpy>=1.23.0
```

> **GPU note:** TensorFlow will automatically use a CUDA-enabled GPU if one is
> present.  Training on a GPU can be 10–50× faster than on a CPU for large
> corpora or high epoch counts.

### File Layout

```
projectludwig/
├── midi/                  ← put your .mid training files here
│   └── *.mid
├── main.py                ← entry point
├── extract.py             ← MIDI parsing
├── musicology.py          ← grammar encoding/decoding
├── training.py            ← LSTM model
├── check.py               ← post-processing
├── requirements.txt
└── README.md
```

### Getting MIDI Files

If you do not have MIDI files, the following are good sources:

- [Classical Archives](https://www.classicalarchives.com/midi.html)
- [Kunst der Fuge — Beethoven](http://www.kunstderfuge.com/beethoven/chamber.htm)
- [Piano MIDI](http://www.piano-midi.de)
- [Free MIDI (pop)](https://freemidi.org/genre-pop)
- [MIDI World](http://www.midiworld.com)

Place 3–5 pieces in the `midi/` directory.  More diversity in the training set
generally produces more interesting output.

---

## Usage

```bash
# Train for the default 700 epochs and generate a piece
python main.py

# Train for a custom number of epochs (e.g. 2000)
python main.py 2000
```

The output MIDI is written to:

```
midi/ludwig<epochs>_epochs.midi
```

The trained model is saved as `model_music_gen.h5` in the working directory.

---

## Module Reference

### `main.py`

| Symbol | Type | Description |
|--------|------|-------------|
| `initiate(N)` | function | CLI entry point; parses argv, calls `generate()` |
| `generate(...)` | function | Full end-to-end pipeline |
| `__predict(...)` | function | One forward pass of the model → next grammar token |
| `__sample(preds, diversity)` | function | Temperature-scaled multinomial sampling |
| `__generate_rules(...)` | function | Generates one bar's grammar string via autoregressive decoding |

**Constants inside `generate()`:**

| Name | Default | Description |
|------|---------|-------------|
| `BARS` | 100 | LSTM context window length (tokens) |
| `MAX_TRIES` | 100 | Retry budget for valid first-note selection |
| `DIVERSITY` | 0.5 | Softmax temperature |
| `BPM` | 100 | Tempo of the output MIDI |
| `MIDI_LOOP_DURATION` | 24 | Number of bars to generate |

---

### `extract.py`

| Symbol | Type | Description |
|--------|------|-------------|
| `get_musical_data(training_set, midi_number, cwd)` | function | Top-level parser; returns `(dictionary, theory_syntax)` |
| `get_corpus_data(theory_syntax)` | function | Builds the flat token list and vocabulary index maps |
| `__parse_midi(...)` | function | Loads MIDI, extracts notes/chords and their offsets |
| `__get_theory_syntax(...)` | function | Converts event dict → grammar strings via `parse_melody()` |

---

### `musicology.py`

| Symbol | Type | Description |
|--------|------|-------------|
| `parse_melody(fullMeasureNotes, fullMeasureChords)` | function | Encodes a note stream → grammar string |
| `unparse_rules(rules, chords)` | function | Decodes a grammar string → `stream.Voice` of notes |
| `__pick_ranged_note(...)` | function | Selects a note within a pitch range that satisfies a harmonic constraint |
| `__is_scale_tone(chord, note)` | function | Tests whether a note belongs to the chord's scale |
| `__is_chord_tone(chord, note)` | function | Tests whether a note belongs to the chord itself |
| `__generate_chord_tone(chord)` | function | Returns a random pitch from the chord |
| `__generate_scale_tone(chord)` | function | Returns a random pitch from the chord's scale |

---

### `training.py`

| Symbol | Type | Description |
|--------|------|-------------|
| `build_model(corpus, val_indices, bars, epochs)` | function | Constructs, trains, saves, and returns the Keras LSTM |

---

### `check.py`

| Symbol | Type | Description |
|--------|------|-------------|
| `prune_rules(rules)` | function | Collapses consecutive duplicate grammar tokens |
| `prune_notes(notes)` | function | Drops back-to-back notes with identical pitch + duration |
| `clean_up_notes(notes)` | function | Clamps note octaves to the range [3, 7] |

---

## Results

Sample outputs generated from Beethoven sonatas (700 training epochs) are
available on [SoundCloud](https://soundcloud.com/guang-yi-chua/sets/project-ludwig-output).

MuseScore can open the output MIDI to display it in standard notation:

![Music Output](https://github.com/guangyic/projectludwig/blob/master/siteelements/output_music.png?raw=true)

---

## Known Limitations & Areas for Improvement

- **Fixed time and key signature:** The model assumes 4/4 time throughout.
  Pieces with time- or key-signature changes may produce odd syncopation.
- **Hand span:** Generated chords sometimes span intervals that are
  physically difficult for a human pianist to play.
- **Single instrument:** Output is monophonic melody + chord; multi-instrument
  arrangements are not yet supported.
- **Metronome and time-signature extraction:** The parser reads these values
  but does not yet use them to condition generation.

---

## Background: Why LSTMs for Music?

Classical recurrent neural networks (RNNs) struggle with long-range
dependencies — by the time the network reaches the end of a long phrase, the
gradient signal from the beginning has all but vanished (the *vanishing
gradient* problem).

LSTMs solve this with a **cell state** (a kind of long-term memory) and three
learnable *gates* that control what information to write, read, and forget.
This allows the model to remember, for example, that a piece started in C
major even while generating notes dozens of beats later.

For an accessible explanation of LSTMs, see
[Christopher Olah's illustrated guide](http://colah.github.io/posts/2015-08-Understanding-LSTMs/).

---

## Conclusion

Project Ludwig is an end-to-end demonstration of applying sequence-to-sequence
deep learning to symbolic music generation.  The grammar-based intermediate
representation keeps the vocabulary manageable while still encoding the
musically relevant properties of each note: its harmonic role, duration, and
melodic motion.

Contributions and improvements are welcome.
