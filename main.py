'''
Author:     Chua Guang Yi
Project:    Ludwig S.T. Meinung (Ludwig for short)

'''

import logging
import random
from pathlib import Path

import numpy as np
from music21 import interval, midi, note, stream, tempo

from check import clean_up_notes, prune_notes, prune_rules
from extract import get_corpus_data, get_musical_data
from training import build_model

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

#----------------------------INITIATING FUNCTION------------------------------#

'''
Runs main function -- generating, playing, then storing a musical sequence
with the files in your MIDI folder.
Calling "python main.py 5000" runs 5000 epochs. Default is 700
'''
def initiate(N):
    try:
        epochs = int(N[1])
    except (IndexError, ValueError):
        epochs = 700  # default is 700

    # Finds MIDI files for training and generation
    cwd = Path.cwd() / 'midi'
    training_set = [s for s in cwd.iterdir() if s.suffix == '.mid']
    training_set = [s.name for s in training_set]
    midi_number = len(training_set)
    out_fn = Path('midi') / f'ludwig{epochs}_epochs.midi'

    generate(training_set, out_fn, epochs, midi_number, cwd)

# If run as script, execute main function above
if __name__ == '__main__':
    import sys
    initiate(sys.argv)

#----------------------------MAIN FUNCTION-----------------------------------#

'''
Generates musical sequence based on the given training pieces and settings.
Plays then stores (MIDI file) the generated output.
Called by initiate (the initiating function) above
'''
def generate(training_set, out_fn, epochs, midi_number, cwd):
    # Model settings
    BARS = 100
    MAX_TRIES = 100
    DIVERSITY = 0.5
    BPM = 100
    MIDI_LOOP_DURATION = 24

    # Read sequences from training MIDI files
    logger.info("Parsing MIDI files and obtaining theory syntax...")
    dictionary, theory_syntax = get_musical_data(training_set, midi_number, cwd)

    logger.info("Preparing theory arrays for training...")
    theory_list_fin, corpus, values, val_indices, indices_val = get_corpus_data(theory_syntax)

    # Compress dictionary elements into one giant piece
    giant_piece_chords         = [b for a in dictionary for b in dictionary[a]["chords"]]
    giant_piece_notes          = [b for a in dictionary for b in dictionary[a]["notes"]]
    giant_piece_notes_offsets  = [b for a in dictionary for b in dictionary[a]["notes_offsets"]]
    giant_piece_chords_offsets = [b for a in dictionary for b in dictionary[a]["chords_offsets"]]

    # Build model
    model = build_model(corpus=corpus, val_indices=val_indices, bars=BARS,
                        epochs=epochs)

    # Set up audio stream
    music_gen = stream.Stream()

    # Generation loop
    curr_offset = 0.0
    loopEnd = len(giant_piece_chords)

    curr_chords_master = stream.Voice()
    for loopIndex in range(loopEnd):
        curr_chords_master.insert((giant_piece_chords_offsets[loopIndex] % 4),
                                  giant_piece_chords[loopIndex])

    # Set how long the output piece should be
    random_chord_picker = random.sample(range(loopEnd), MIDI_LOOP_DURATION)
    counter = 0

    # Pick random chords to generate from
    for rand_chord in random_chord_picker:
        counter += 1
        logger.info("Generating bar number %d of %d", counter, len(random_chord_picker))
        curr_chords = stream.Voice()

        curr_chords.insert((curr_chords_master[rand_chord].offset % 4),
                           curr_chords_master[rand_chord])

        # Generate rules (called below)
        logger.info("Generating rules")
        curr_rules = __generate_rules(model=model, corpus=corpus,
                                      theory_syntax=corpus, values=values,
                                      val_indices=val_indices,
                                      indices_val=indices_val, bars=BARS,
                                      max_tries=MAX_TRIES,
                                      diversity=DIVERSITY)
        curr_rules = curr_rules.replace(' A', ' C').replace(' X', ' C')

        # Pruning #1: Smoothing measure
        curr_rules = prune_rules(curr_rules)

        # Get notes from rules and chords
        curr_notes = unparse_rules(curr_rules, curr_chords)

        # Pruning #2: Remove notes that are too close together or repeated
        curr_notes = prune_notes(curr_notes)

        # Checking produced notes: clean up notes
        curr_notes = clean_up_notes(curr_notes)

        # Print number of notes in curr_notes
        logger.info('After pruning: %d notes',
                    len([i for i in curr_notes if isinstance(i, note.Note)]))

        # Insert into the output stream
        for m in curr_notes:
            music_gen.insert(curr_offset + m.offset, m)
        for mc in curr_chords:
            music_gen.insert(curr_offset + mc.offset, mc)

        curr_offset += 4.0

    music_gen.insert(0.0, tempo.MetronomeMark(number=BPM))

    # Export music as MIDI
    mf = midi.translate.streamToMidiFile(music_gen)
    mf.open(str(out_fn), 'wb')
    mf.write()
    mf.close()

#----------------------------CALLED BY MAIN FUNCTION-------------------------#

'''
Sub-function to generate a predicted value from a given matrix
'''
def __predict(model, x, indices_val, diversity):
    preds = model.predict(x, verbose=0)[0]
    next_index = __sample(preds, diversity)
    next_val = indices_val[next_index]

    return next_val

# Sub-sub-function to sample an index from a probability array
def __sample(preds, diversity=1.0):
    preds = np.log(preds) / diversity
    dist = np.exp(preds) / np.sum(np.exp(preds))
    choices = range(len(preds))

    return np.random.choice(choices, p=dist)

'''
Sub-function to use the musicological rules from the model to generate its own
rules given a set of pieces, indices_val (mapping), theory_syntax (list),
and diversity floating point value
'''
def __generate_rules(model, corpus, theory_syntax, values, val_indices,
                     indices_val, bars, max_tries, diversity):
    # Pre-establish variables
    curr_rules = ''
    start_index = np.random.randint(0, len(corpus) - bars)
    sentence = corpus[start_index: start_index + bars]
    running_length = 0.0

    while running_length <= 4.1:

        # Transform musical sentence to matrix
        x = np.zeros((1, bars, len(values)))
        for t, val in enumerate(sentence):
            if (not val in val_indices): logger.debug("Unknown val: %s", val)
            x[0, t, val_indices[val]] = 1.

        next_val = __predict(model, x, indices_val, diversity)

        # Fix first note: must not have < > and should not be a rest
        if (running_length < 0.00001):
            tries = 0
            while (next_val.split(',')[0] == 'R' or
                   len(next_val.split(',')) != 2):
                # Give up after max_tries; pick random from input's first notes
                if tries >= max_tries:
                    rand = np.random.randint(0, len(theory_syntax))
                    next_val = theory_syntax[rand].split(' ')[0]
                else:
                    next_val = __predict(model, x, indices_val, diversity)

                tries += 1

        # Shift musical sentence over with new value
        sentence = sentence[1:]
        sentence.append(next_val)

        # Add a ' ' separator (skip first one)
        if (running_length > 0.00001): curr_rules += ' '
        curr_rules += next_val

        length = float(next_val.split(',')[1])
        running_length += length
        logger.debug("%s %s", length, next_val)

    return curr_rules
