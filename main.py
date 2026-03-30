"""
main.py — Project Ludwig: Music Generation through Deep Learning
================================================================
Author:  Chua Guang Yi
Project: Ludwig S.T. Meinung ("Ludwig" for short)

Overview
--------
This is the top-level orchestration module for Project Ludwig.  It ties
together MIDI parsing (extract.py), music-theory rule generation
(musicology.py), LSTM model training (training.py), and post-processing
(check.py) into a single end-to-end pipeline.

Pipeline at a glance
--------------------
1. Read every .mid file from the ./midi directory.
2. Parse each file into notes, chords, and their time offsets.
3. Translate the raw musical events into a compact grammar string
   (e.g. "C,0.500,<P4,m-2>") — see musicology.py for the grammar spec.
4. Vectorise the grammar strings and train a 3-layer LSTM on them.
5. Use the trained model to predict new grammar strings, one bar at a time,
   constrained by a randomly-chosen chord from the training data.
6. Convert the predicted grammar strings back to music21 note/chord objects.
7. Prune repeated notes and clamp extreme octaves.
8. Write the assembled Stream to a MIDI file in ./midi.

Usage
-----
    # Default 700 training epochs:
    python main.py

    # Custom epoch count:
    python main.py 2000

Output
------
A MIDI file named  midi/ludwig<N>_epochs.midi  is written to disk, where <N>
is the number of training epochs used.

Module-level constants (inside generate())
-------------------------------------------
BARS               : int   — Context window length fed to the LSTM (in
                             grammar tokens, not quarter-note beats).
MAX_TRIES          : int   — How many times __generate_rules() will re-sample
                             the model before giving up on finding a valid
                             first note.
DIVERSITY          : float — Temperature for the softmax sampling in
                             __sample().  Higher values → more random output;
                             lower values → more conservative / repetitive.
BPM                : int   — Metronome marking written into the output MIDI.
MIDI_LOOP_DURATION : int   — Number of 4-beat bars in the generated piece.
"""

import logging
import random
from pathlib import Path

import numpy as np
from music21 import interval, midi, note, stream, tempo

from check import clean_up_notes, prune_notes, prune_rules
from extract import get_corpus_data, get_musical_data
from training import build_model

# Configure logging for the entire application.  All modules share this config
# because they call logging.getLogger(__name__) after this root setup runs.
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


# =============================================================================
# Entry point
# =============================================================================

def initiate(N):
    """Entry point called when the script is run directly.

    Reads the optional epoch count from the command line, locates all .mid
    files inside the ./midi subdirectory, and delegates to generate().

    Parameters
    ----------
    N : list[str]
        sys.argv — N[0] is the script name; N[1] (if present) is the desired
        number of training epochs as a string.

    Side-effects
    ------------
    Writes a MIDI file to  midi/ludwig<epochs>_epochs.midi.
    """
    # Use the epoch count from the command line; fall back to 700 if absent or
    # if the argument cannot be converted to an integer.
    try:
        epochs = int(N[1])
    except (IndexError, ValueError):
        epochs = 700  # default training length

    # Locate all .mid files in the ./midi subdirectory.
    cwd = Path.cwd() / 'midi'
    training_set = [s.name for s in cwd.iterdir() if s.suffix == '.mid']
    midi_number = len(training_set)

    # Output file: named after the epoch count so different runs don't clash.
    out_fn = Path('midi') / f'ludwig{epochs}_epochs.midi'

    generate(training_set, out_fn, epochs, midi_number, cwd)


# Run initiate() when the module is executed as a script.
if __name__ == '__main__':
    import sys
    initiate(sys.argv)


# =============================================================================
# Main generation pipeline
# =============================================================================

def generate(training_set, out_fn, epochs, midi_number, cwd):
    """Run the full parse → train → generate → export pipeline.

    Parameters
    ----------
    training_set : list[str]
        Filenames (not full paths) of the .mid files to train on.
    out_fn : Path
        Destination path for the generated MIDI output.
    epochs : int
        Number of LSTM training epochs.
    midi_number : int
        Length of training_set (pre-computed by the caller).
    cwd : Path
        Directory that contains the .mid files.

    Side-effects
    ------------
    * Writes  model_music_gen.h5  (trained Keras model).
    * Writes  out_fn  (generated MIDI).
    """
    # --- Generation hyperparameters ------------------------------------------
    # BARS controls how many grammar tokens form the LSTM's look-back window.
    # Increasing it gives the model more context but costs more memory/time.
    BARS = 100

    # Maximum retries when searching for a valid first note (must not be a
    # rest and must not carry an interval marker).
    MAX_TRIES = 100

    # Softmax temperature.  0.5 yields moderately varied output.  Values
    # closer to 0 make the model greedy (repetitive); values above 1 make it
    # nearly random.
    DIVERSITY = 0.5

    # Metronome marking embedded in the output MIDI file.
    BPM = 100

    # Number of 4-beat bars to generate.  Each bar is one iteration of the
    # generation loop below.
    MIDI_LOOP_DURATION = 24
    # -------------------------------------------------------------------------

    # --- Step 1: Parse MIDI files --------------------------------------------
    logger.info("Parsing MIDI files and obtaining theory syntax...")
    # dictionary : {filename: {"notes": ..., "chords": ..., "notes_offsets": ...,
    #                           "chords_offsets": ...}}
    # theory_syntax : {filename: grammar_string}
    dictionary, theory_syntax = get_musical_data(training_set, midi_number, cwd)

    # --- Step 2: Build training corpus ---------------------------------------
    logger.info("Preparing theory arrays for training...")
    # corpus       : flat list of all grammar tokens across all pieces
    # values       : set of unique grammar tokens (the model's vocabulary)
    # val_indices  : token → integer index  (used to build the one-hot matrix)
    # indices_val  : integer index → token  (used to decode model predictions)
    theory_list_fin, corpus, values, val_indices, indices_val = get_corpus_data(theory_syntax)

    # --- Step 3: Flatten per-piece data into single arrays -------------------
    # Concatenate all pieces so the generation loop can draw chords from the
    # entire training corpus rather than from a single piece.
    giant_piece_chords         = [b for a in dictionary for b in dictionary[a]["chords"]]
    giant_piece_notes          = [b for a in dictionary for b in dictionary[a]["notes"]]
    giant_piece_notes_offsets  = [b for a in dictionary for b in dictionary[a]["notes_offsets"]]
    giant_piece_chords_offsets = [b for a in dictionary for b in dictionary[a]["chords_offsets"]]

    # --- Step 4: Train the LSTM ----------------------------------------------
    model = build_model(corpus=corpus, val_indices=val_indices, bars=BARS,
                        epochs=epochs)

    # --- Step 5: Set up output stream ----------------------------------------
    music_gen = stream.Stream()  # Will hold the final generated piece.

    # Build a master chord voice containing every chord from the training data,
    # normalised to start within a 4-beat window (offset % 4).
    curr_offset = 0.0
    loopEnd = len(giant_piece_chords)

    curr_chords_master = stream.Voice()
    for loopIndex in range(loopEnd):
        # Normalise the chord's offset to [0, 4) so all chords sit within a
        # single 4-beat measure regardless of their original position.
        curr_chords_master.insert(
            giant_piece_chords_offsets[loopIndex] % 4,
            giant_piece_chords[loopIndex]
        )

    # Choose MIDI_LOOP_DURATION random chord indices to drive generation.
    # Each chosen chord will anchor one bar of the output.
    random_chord_picker = random.sample(range(loopEnd), MIDI_LOOP_DURATION)
    counter = 0

    # --- Step 6: Generate one bar per selected chord -------------------------
    for rand_chord in random_chord_picker:
        counter += 1
        logger.info("Generating bar number %d of %d", counter, len(random_chord_picker))

        # Wrap the selected chord in its own Voice so unparse_rules() can
        # look up "the current chord" at any offset within the bar.
        curr_chords = stream.Voice()
        curr_chords.insert(
            curr_chords_master[rand_chord].offset % 4,
            curr_chords_master[rand_chord]
        )

        # Ask the LSTM to generate a grammar string for this bar.
        # theory_syntax is passed as the fallback corpus when the model
        # cannot find a valid first note within max_tries attempts.
        logger.info("Generating rules")
        curr_rules = __generate_rules(
            model=model,
            corpus=corpus,
            theory_syntax=corpus,   # fallback pool for first-note retries
            values=values,
            val_indices=val_indices,
            indices_val=indices_val,
            bars=BARS,
            max_tries=MAX_TRIES,
            diversity=DIVERSITY
        )

        # Normalise 'A' and 'X' type tokens to 'C' (chord tone) so that
        # unparse_rules always has a known case to handle.
        curr_rules = curr_rules.replace(' A', ' C').replace(' X', ' C')

        # Pruning pass 1: remove consecutive duplicate grammar tokens.
        # This prevents the same note/duration being inserted twice in a row.
        curr_rules = prune_rules(curr_rules)

        # Convert the grammar string back into a stream of music21 Note/Rest
        # objects, constrained by the current bar's chord.
        curr_notes = unparse_rules(curr_rules, curr_chords)

        # Pruning pass 2: drop notes that are identical in pitch and duration
        # to their immediate predecessor (eliminates choppy repetition).
        curr_notes = prune_notes(curr_notes)

        # Final cleanup: clamp notes to the playable octave range [3, 7].
        curr_notes = clean_up_notes(curr_notes)

        logger.info(
            'After pruning: %d notes',
            len([i for i in curr_notes if isinstance(i, note.Note)])
        )

        # Insert the generated melody notes and accompaniment chord into the
        # output stream, offset by the cumulative bar position.
        for m in curr_notes:
            music_gen.insert(curr_offset + m.offset, m)
        for mc in curr_chords:
            music_gen.insert(curr_offset + mc.offset, mc)

        # Advance the write position by one 4-beat bar.
        curr_offset += 4.0

    # Stamp the tempo at the very beginning of the output stream.
    music_gen.insert(0.0, tempo.MetronomeMark(number=BPM))

    # --- Step 7: Export to MIDI ----------------------------------------------
    mf = midi.translate.streamToMidiFile(music_gen)
    mf.open(str(out_fn), 'wb')
    mf.write()
    mf.close()
    logger.info("Wrote output MIDI to %s", out_fn)


# =============================================================================
# Internal helpers (prefixed with __ — not part of the public API)
# =============================================================================

def __predict(model, x, indices_val, diversity):
    """Run one forward pass of the model and return the predicted grammar token.

    Parameters
    ----------
    model : tensorflow.keras.Model
        The trained LSTM model.
    x : np.ndarray, shape (1, bars, N_values)
        One-hot encoded input sequence (a single "sentence").
    indices_val : dict[int, str]
        Mapping from integer index back to grammar token string.
    diversity : float
        Softmax temperature passed to __sample().

    Returns
    -------
    str
        The predicted grammar token, e.g. "C,0.250,<P4,m-2>".
    """
    # model.predict returns shape (1, N_values); take the first (only) row.
    preds = model.predict(x, verbose=0)[0]
    next_index = __sample(preds, diversity)
    return indices_val[next_index]


def __sample(preds, diversity=1.0):
    """Sample an index from a probability distribution with temperature scaling.

    Temperature (diversity) reshapes the distribution before sampling:
    - diversity < 1 : sharpens the distribution → model picks likely tokens.
    - diversity = 1 : sample directly from the softmax probabilities.
    - diversity > 1 : flattens the distribution → more random / exploratory.

    The implementation uses the log-exp trick for numerical stability:
        scaled_log = log(p) / T
        distribution = softmax(scaled_log)  =  exp(scaled_log) / sum(exp(scaled_log))

    Parameters
    ----------
    preds : np.ndarray, shape (N_values,)
        Raw softmax probabilities output by the model.
    diversity : float, optional
        Temperature value (default 1.0).

    Returns
    -------
    int
        Sampled index into the vocabulary.
    """
    preds = np.log(preds) / diversity            # apply temperature scaling
    dist = np.exp(preds) / np.sum(np.exp(preds)) # re-normalise to probabilities
    choices = range(len(preds))
    return np.random.choice(choices, p=dist)


def __generate_rules(model, corpus, theory_syntax, values, val_indices,
                     indices_val, bars, max_tries, diversity):
    """Generate a grammar string for one 4-beat bar using the trained LSTM.

    The function feeds a sliding window of `bars` tokens into the model,
    predicts the next token one step at a time, and accumulates tokens until
    the total note duration exceeds 4 beats (running_length > 4.1).

    Special handling for the first token
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    The very first token of a bar must be an actual note (not a rest) and must
    not carry an interval-range marker (i.e. len(parts) == 2 after splitting on
    comma).  If the model keeps predicting an invalid first token, the function
    falls back to picking a random token from theory_syntax after `max_tries`
    attempts.

    Sliding-window update
    ~~~~~~~~~~~~~~~~~~~~~
    After each prediction the sentence window shifts left by one position and
    the new token is appended at the right, giving the model an ever-evolving
    context that incorporates its own recent predictions.

    Parameters
    ----------
    model : tensorflow.keras.Model
        Trained LSTM.
    corpus : list[str]
        Full flat list of grammar tokens from the training data.
        Used to seed the initial sentence window.
    theory_syntax : list[str]
        Same as corpus; used as the fallback pool when the first-note retry
        budget is exhausted.
    values : set[str]
        Vocabulary — the set of unique grammar tokens.
    val_indices : dict[str, int]
        Token → index mapping for building one-hot input vectors.
    indices_val : dict[int, str]
        Index → token mapping for decoding model output.
    bars : int
        Length of the look-back window (number of tokens).
    max_tries : int
        Maximum retries allowed when searching for a valid first note.
    diversity : float
        Softmax temperature for __sample().

    Returns
    -------
    str
        Space-separated grammar string representing one bar,
        e.g. "C,0.500 S,0.250,<M2,m-2> R,0.250 C,0.500,<P4,M-3>".
    """
    curr_rules = ''

    # Pick a random starting position in the corpus and extract a window of
    # `bars` tokens as the initial "sentence" for the model.
    start_index = np.random.randint(0, len(corpus) - bars)
    sentence = corpus[start_index: start_index + bars]

    # running_length tracks how many quarter-note beats have been generated.
    # We stop when we have filled at least one 4-beat bar (> 4.1 to avoid
    # floating-point edge cases exactly at 4.0).
    running_length = 0.0

    while running_length <= 4.1:

        # Build the one-hot input matrix for this sentence window.
        # Shape: (1, bars, N_values)  — batch_size=1, sequence, vocabulary.
        x = np.zeros((1, bars, len(values)))
        for t, val in enumerate(sentence):
            if val not in val_indices:
                logger.debug("Unknown val in sentence: %s", val)
            x[0, t, val_indices[val]] = 1.

        next_val = __predict(model, x, indices_val, diversity)

        # --- First-note constraint -------------------------------------------
        # The bar's opening note must not be a rest ('R') and must not have an
        # interval range attached (which would reference a non-existent previous
        # note).  Keep retrying until we get a plain note token.
        if running_length < 0.00001:
            tries = 0
            while (next_val.split(',')[0] == 'R' or
                   len(next_val.split(',')) != 2):
                if tries >= max_tries:
                    # Give up — pick the first token from a random training bar.
                    rand = np.random.randint(0, len(theory_syntax))
                    next_val = theory_syntax[rand].split(' ')[0]
                else:
                    next_val = __predict(model, x, indices_val, diversity)
                tries += 1
        # ---------------------------------------------------------------------

        # Slide the context window forward: drop the oldest token, add the new.
        sentence = sentence[1:]
        sentence.append(next_val)

        # Append to the output string (space-separated, no leading space).
        if running_length > 0.00001:
            curr_rules += ' '
        curr_rules += next_val

        # Accumulate the note duration (second comma-separated field).
        length = float(next_val.split(',')[1])
        running_length += length
        logger.debug("length=%.3f  token=%s", length, next_val)

    return curr_rules
