"""
check.py — Post-processing: Pruning and Cleanup of Generated Music
==================================================================
Author:  Chua Guang Yi
Project: Ludwig S.T. Meinung

Overview
--------
This module provides three post-processing passes that are applied to the
raw output of the generation pipeline before it is written to a MIDI file.
Each pass operates on a different stage:

  1. prune_rules(rules)      — operates on the *grammar string* (text level)
  2. prune_notes(notes)      — operates on the *note stream* (after decoding)
  3. clean_up_notes(notes)   — final octave clamping on the note stream

Why post-processing?
--------------------
The LSTM predicts one token at a time and has no explicit constraint against
generating the same token twice in a row, or placing notes far outside the
piano's comfortable range.  These three passes correct the most common
artefacts:

* Consecutive identical grammar tokens produce a stuttering, monotonous melody.
  prune_rules() removes the duplicates before decoding even begins.

* After decoding, notes with the same pitch and duration back-to-back sound
  like a single sustained note rather than two distinct attacks.
  prune_notes() collapses these runs.

* The LSTM occasionally generates grammar intervals that land on very low or
  very high pitches.  clean_up_notes() clamps all notes to octaves 3–7
  (approximately C3–B7), keeping the output in a playable piano range.

Public API
----------
prune_rules(rules)      str           → str
prune_notes(notes)      stream.Voice  → stream.Voice
clean_up_notes(notes)   stream.Voice  → stream.Voice
"""

import logging

from music21 import note, stream

logger = logging.getLogger(__name__)


def prune_rules(rules):
    """Remove consecutive duplicate tokens from a grammar string.

    A "run" of identical tokens — e.g. three consecutive "C,0.500" entries —
    makes the decoded melody sound repetitive.  This pass keeps only the first
    token from each such run, so the LSTM's repetitive predictions are smoothed
    out before the string reaches unparse_rules().

    Example
    -------
    Input:  "C,0.500 C,0.500 S,0.250 R,0.250 R,0.250"
    Output: "C,0.500 S,0.250 R,0.250"

    Parameters
    ----------
    rules : str
        Space-separated grammar string as returned by main.__generate_rules().

    Returns
    -------
    str
        Grammar string with consecutive duplicate tokens collapsed to one.
    """
    tokens = rules.split(' ')
    pruned = []
    prev = None
    for token in tokens:
        # Only append if this token differs from the last one we kept.
        if token != prev:
            pruned.append(token)
        prev = token
    return ' '.join(pruned)


def prune_notes(notes):
    """Remove notes that are identical in pitch and duration to their predecessor.

    After decoding the grammar string, a melody may still contain adjacent
    notes with the same name (e.g. "C4") and the same quarter-length.  In a
    MIDI file these sound like a single sustained note, not two articulated
    attacks, making the output feel less dynamic.

    This function scans the Voice in element order and drops any Note whose
    pitch name and duration exactly match the immediately preceding Note.
    Rests and other non-Note elements are always kept.

    Parameters
    ----------
    notes : music21.stream.Voice
        The decoded note stream, as returned by musicology.unparse_rules().

    Returns
    -------
    music21.stream.Voice
        A new Voice with back-to-back identical notes reduced to one.
        The surviving notes retain their original offsets.

    Notes
    -----
    Pitch comparison uses ``note.name`` (pitch class without octave) rather
    than ``note.nameWithOctave`` so that, e.g., two C4s are collapsed but a
    C4 followed by a C5 is kept (octave leaps are musically distinct).
    """
    result    = stream.Voice()
    prev_name   = None
    prev_length = None

    for element in notes:
        if isinstance(element, note.Note):
            # Skip this note if it is identical to the last one we kept.
            if element.name == prev_name and element.quarterLength == prev_length:
                continue
            # Update the "last kept note" tracker.
            prev_name   = element.name
            prev_length = element.quarterLength

        # Insert the element (Note, Rest, or other) at its original offset.
        result.insert(element.offset, element)

    return result


def clean_up_notes(notes):
    """Clamp all notes to the playable piano range (octaves 3 – 7).

    The generation process can occasionally produce pitches that are extremely
    low (octave 0–2) or extremely high (octave 8+).  Such notes are difficult
    to hear clearly and lie outside the comfortable range of most piano
    arrangements.  This function moves any out-of-range note to the nearest
    boundary octave:

    * Octave < 3  →  octave 3   (lowest comfortable piano bass range)
    * Octave > 7  →  octave 7   (highest comfortable piano treble range)

    Rests and non-Note elements pass through unmodified.

    Parameters
    ----------
    notes : music21.stream.Voice
        Note stream to clean, typically the output of prune_notes().

    Returns
    -------
    music21.stream.Voice
        A new Voice with octaves clamped to [3, 7].  All offsets are
        preserved from the input.
    """
    result = stream.Voice()

    for element in notes:
        if isinstance(element, note.Note):
            # Clamp to the lower bound.
            if element.octave < 3:
                element.octave = 3
            # Clamp to the upper bound.
            elif element.octave > 7:
                element.octave = 7

        result.insert(element.offset, element)

    return result
