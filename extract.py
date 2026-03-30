"""
extract.py — MIDI Parsing and Corpus Construction
==================================================
Author:  Chua Guang Yi
Project: Ludwig S.T. Meinung

Overview
--------
This module is responsible for reading raw MIDI files and transforming them
into two data structures that the rest of the pipeline depends on:

1. ``dictionary``
   A per-file mapping of musical events:
   {
     "<filename>": {
       "notes"         : music21.stream.iterator — individual Note objects,
       "notes_offsets" : list[float]             — beat offset of each note,
       "chords"        : music21.stream.iterator — Chord objects,
       "chords_offsets": list[float]             — beat offset of each chord,
     }
   }

2. ``theory_syntax``
   A per-file mapping of grammar strings produced by musicology.parse_melody():
   {
     "<filename>": "<grammar string>"
   }
   Files that yield no parseable notes or chords are silently excluded.

Public API
----------
get_musical_data(training_set, midi_number, cwd)
    Top-level entry point.  Parses MIDI and returns (dictionary, theory_syntax).

get_corpus_data(theory_syntax)
    Converts theory_syntax into the flat token list and index mappings the
    LSTM training step expects.

Grammar token format (defined in musicology.py, included here for reference)
-----------------------------------------------------------------------------
Each token looks like one of:

    C,0.500             — chord tone, half-note duration, first token in bar
    S,0.250,<M2,m-2>    — scale tone, quarter-note, interval range from prev
    R,0.125             — rest, eighth-note
    C,1.000,<P4,M-3>    — chord tone, whole-note, interval range from prev

Fields (comma-separated):
  [0]  Note type : C (chord tone) | S (scale tone) | R (rest)
  [1]  Duration  : float quarter-note length (0.125 = 8th, 0.25 = quarter, …)
  [2]  Upper interval bound (only present from the second note onward)
  [3]  Lower interval bound (only present from the second note onward)
"""

import logging
from pathlib import Path

from music21 import chord, converter, note, stream

from musicology import parse_melody

logger = logging.getLogger(__name__)


# =============================================================================
# Public API
# =============================================================================

def get_musical_data(training_set, midi_number, cwd):
    """Parse MIDI files and build the per-piece event dictionary and grammar.

    This is the primary entry point for the extraction stage.  It delegates
    to the two private helpers below and bundles their outputs.

    Parameters
    ----------
    training_set : list[str]
        Filenames (not full paths) of .mid files to process.
    midi_number : int
        Number of files in training_set (pre-computed by the caller).
    cwd : Path
        Directory that contains the .mid files.

    Returns
    -------
    dictionary : dict
        Keyed by filename.  Each value is a dict with keys
        "notes", "notes_offsets", "chords", "chords_offsets".
    theory_syntax : dict
        Keyed by filename.  Each value is the grammar string for that piece.
        Files with no parseable content are excluded.
    """
    dictionary = __parse_midi(training_set, midi_number, cwd)
    theory_syntax = __get_theory_syntax(dictionary)
    return dictionary, theory_syntax


def get_corpus_data(theory_syntax):
    """Flatten grammar strings into a token list and build vocabulary mappings.

    The LSTM in training.py operates on integer indices, not raw strings.
    This function performs the string-to-index conversion and returns all
    structures needed by the training step.

    How the corpus is built
    ~~~~~~~~~~~~~~~~~~~~~~~
    1. Collect all grammar strings from theory_syntax into a list.
    2. Concatenate them into one long string (no separator between files — the
       model treats the entire training set as one continuous sequence).
    3. Split on spaces to produce the flat token list (corpus).
    4. Derive the vocabulary (unique tokens) and build bidirectional index maps.

    Parameters
    ----------
    theory_syntax : dict[str, list[str]]
        Output of get_musical_data().  Values are lists of grammar tokens
        (one list per training piece).

    Returns
    -------
    theory_list_fin : list[str]
        Flat list of all grammar tokens from all pieces, in order.
    corpus : list[str]
        Same as theory_list_fin but re-derived by joining and splitting.
        (Functionally equivalent; kept for historical compatibility.)
    values : set[str]
        The complete vocabulary — all unique grammar tokens seen in training.
    val_indices : dict[str, int]
        Token → integer index.  Used to build one-hot input matrices.
    indices_val : dict[int, str]
        Integer index → token.  Used to decode model predictions.
    """
    # Collect each piece's token list and concatenate them all.
    theory_list = [theory_syntax[a] for a in theory_syntax]
    theory_list_fin = []
    for a in range(len(theory_list)):
        theory_list_fin += theory_list[a]

    # Rebuild a flat token list from the joined string.  Joining first and
    # re-splitting ensures consistent tokenisation even if list elements
    # already contain spaces (e.g. multi-token strings).
    grouped_string = "".join(theory_list_fin)
    corpus = grouped_string.split(' ')

    # Build vocabulary and bidirectional index maps.
    values = set(corpus)
    val_indices = dict((v, i) for i, v in enumerate(values))
    indices_val = dict((i, v) for i, v in enumerate(values))

    return theory_list_fin, corpus, values, val_indices, indices_val


# =============================================================================
# Private helpers
# =============================================================================

def __parse_midi(training_set, midi_number, cwd):
    """Load each MIDI file and extract notes, chords, and their time offsets.

    music21's ``converter.parse`` can read standard MIDI files (.mid) and
    returns a hierarchical Score object.  Calling ``.flat`` collapses all
    parts (e.g. treble + bass clef) into a single stream, making it easier
    to iterate over all events regardless of which instrument/part they
    belong to.

    The function stores four items per file in the output dictionary:

    * ``notes``          — An iterator of music21.note.Note objects in the
                           order they appear in the flattened stream.
    * ``notes_offsets``  — Beat offsets for every note.  The offset is the
                           number of quarter-note beats from the start of the
                           piece to the onset of each note.
    * ``chords``         — An iterator of music21.chord.Chord objects.
    * ``chords_offsets`` — Beat offsets for every chord.

    Parameters
    ----------
    training_set : list[str]
        Filenames (not full paths) of .mid files.
    midi_number : int
        Number of files in training_set.
    cwd : Path
        Directory containing the MIDI files.

    Returns
    -------
    dict
        { filename : {"notes": …, "notes_offsets": …,
                      "chords": …, "chords_offsets": …} }
    """
    dictionary = {}

    for n in range(midi_number):
        logger.info("Parsing piece number %d: %s", n, training_set[n])

        # Build the full path to this MIDI file.
        data = str(Path(cwd) / training_set[n])

        # Parse and flatten: music21 handles format detection automatically.
        midi_data = converter.parse(data)
        midi_data_flat = midi_data.flat  # collapse multi-part score to one stream

        # Extract all Note objects (single pitches) from the flat stream.
        notes = midi_data_flat.getElementsByClass(note.Note).notes

        # Extract all Chord objects (simultaneous pitches) from the flat stream.
        chords = midi_data_flat.getElementsByClass(chord.Chord)

        # Capture the beat offset of every note and chord.  These are used
        # later to reconstruct timing when building the music21 Voice streams.
        notes_offsets  = [a.offset for a in notes]
        chords_offsets = [b.offset for b in chords]

        dictionary[str(training_set[n])] = {
            "notes":          notes,
            "notes_offsets":  notes_offsets,
            "chords":         chords,
            "chords_offsets": chords_offsets,
        }

    return dictionary


def __get_theory_syntax(dictionary):
    """Convert raw note/chord event lists into musicological grammar strings.

    For each piece in the dictionary this function:
    1. Rebuilds time-stamped Voice streams from the flat note/chord lists.
    2. Calls musicology.parse_melody() to produce a grammar string.
    3. Discards any piece whose Voice stream is empty (no notes or no chords).

    Why rebuild Voice streams?
    ~~~~~~~~~~~~~~~~~~~~~~~~~~
    ``__parse_midi`` stores notes as plain iterators alongside separate offset
    lists.  music21's ``parse_melody`` expects a ``stream.Voice`` so that it
    can query element offsets with ``element.offset``.  Re-inserting each note
    at its recorded offset reconstructs that temporal structure.

    Parameters
    ----------
    dictionary : dict
        Output of __parse_midi().

    Returns
    -------
    dict[str, list[str]]
        { filename : grammar_token_list }
        Files with no parseable content are excluded (not mapped to None).
    """
    voices = {}   # filename → stream.Voice of notes
    chords = {}   # filename → stream.Voice of chords
    theory_syntax = {}

    for ix in dictionary:
        logger.info("Getting theory rules for %s", ix)

        # --- Rebuild the notes Voice -----------------------------------------
        n = stream.Voice()
        for i in range(len(dictionary[ix]["notes"])):
            # Insert each note at its original beat offset so parse_melody()
            # can correctly determine which chord is "current" for each note.
            n.insert(dictionary[ix]["notes_offsets"][i],
                     dictionary[ix]["notes"][i])
        voices[ix] = n

        # --- Rebuild the chords Voice ----------------------------------------
        c = stream.Voice()
        for i in range(len(dictionary[ix]["chords"])):
            c.insert(dictionary[ix]["chords_offsets"][i],
                     dictionary[ix]["chords"][i])
        chords[ix] = c

        # --- Parse into grammar, skipping empty streams ----------------------
        # A piece with no notes or no chords cannot be encoded into the grammar
        # (parse_melody would have nothing to iterate over), so we skip it.
        if len(voices[ix]) < 1:
            logger.warning("Skipping %s — no notes found.", ix)
            parsed = None
        elif len(chords[ix]) < 1:
            logger.warning("Skipping %s — no chords found.", ix)
            parsed = None
        else:
            parsed = parse_melody(voices[ix], chords[ix])

        theory_syntax[ix] = parsed

    # Remove entries where parsing failed.  Using a dict comprehension avoids
    # mutating the dict while iterating over it (which raises RuntimeError in
    # Python 3).
    theory_syntax = {k: v for k, v in theory_syntax.items() if v is not None}

    return theory_syntax
