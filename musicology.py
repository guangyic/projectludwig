"""
musicology.py — Music Theory Rule Encoding and Decoding
========================================================
Author:  Chua Guang Yi
Project: Ludwig S.T. Meinung

Overview
--------
This module is the music-theory heart of Project Ludwig.  It provides two
complementary transformations:

  parse_melody()    MIDI events  →  grammar string    (encoding)
  unparse_rules()   grammar string  →  MIDI events    (decoding)

The grammar string is the intermediate representation that the LSTM learns
from.  It compactly encodes *what kind* of note (chord tone, scale tone, rest),
*how long* it lasts, and *how far* it is from the previous note — giving the
model enough musical context to generate plausible continuations.

Grammar format
--------------
Each token is a comma-separated string.  Tokens within a bar are
space-separated.

First-token example (no interval info because there is no previous note):

    C,0.500     — chord tone lasting half a beat (half note in 4/4)

Subsequent-token example (interval range relative to previous note):

    S,0.250,<M2,m-2>

Fields:
  [0]  Note type:
         C  — the note is a chord tone (pitch is in the current chord)
         S  — the note is a scale tone (pitch is in the chord's major/minor scale)
         R  — rest (no pitch)
  [1]  Duration as a decimal quarter-note count:
         0.125 = 8th note, 0.250 = quarter, 0.500 = half, 1.000 = whole, …
  [2]  Upper interval bound (directed interval name, e.g. "M2", "P4")
         Present from the second note onward.  Derived by adding a minor 3rd
         to the actual interval between the previous note and this one.
  [3]  Lower interval bound (directed interval name, e.g. "m-2", "M-3")
         Present from the second note onward.  Derived by subtracting a minor
         3rd from the actual interval.

The interval bounds define a *search window* used during decoding: when
unparse_rules() needs to pick the next note it looks for pitches that fall
within [lower, upper] of the previous note AND satisfy the note-type constraint.

Note-type priority during encoding (parse_melody)
--------------------------------------------------
For each note in the MIDI input:
  1. If it is a rest              → type = R
  2. If its pitch is in the chord → type = C
  3. If its pitch is in the scale → type = S
  4. Otherwise                   → type = C  (fallback to chord tone)

Note-type resolution during decoding (unparse_rules)
------------------------------------------------------
  C  → __generate_chord_tone() / __pick_ranged_note(..., __is_chord_tone)
  S  → __generate_scale_tone() / __pick_ranged_note(..., __is_scale_tone)
  R  → insert a rest directly, no pitch selection needed
  X  → treated the same as C (fallback)
"""

import copy
import logging
import random

from music21 import chord, interval, note, scale, stream

logger = logging.getLogger(__name__)


# =============================================================================
# Public API
# =============================================================================

def parse_melody(fullMeasureNotes, fullMeasureChords):
    """Encode a stream of notes and chords into a grammar string.

    This is the *encoding* direction of the module.  It walks through every
    note and rest in ``fullMeasureNotes``, determines its type (C / S / R),
    measures its duration, computes the interval range from the previous note,
    and concatenates all of that into a space-separated token string.

    Parameters
    ----------
    fullMeasureNotes : music21.stream.Voice
        A stream containing Note and Rest objects for one or more measures.
        The function processes the entire stream as a single sequence — it is
        not limited to a single 4/4 measure despite the variable name.
    fullMeasureChords : music21.stream.Voice
        A stream containing Chord objects that provide harmonic context.
        For each note, the function finds the most recent chord whose offset
        is ≤ the note's offset ("the current chord").

    Returns
    -------
    str
        Space-separated grammar string, trailing whitespace stripped.
        Example: "C,0.500 S,0.250,<M2,m-2> R,0.250 C,0.500,<P4,M-3>"

    Notes
    -----
    Deep copies of the input streams are taken so that this function does not
    mutate its arguments (e.g. the offset-shift applied to chords_m[0] when
    no chord precedes the first note).
    """
    # Work on copies so we never mutate the caller's streams.
    measure = copy.deepcopy(fullMeasureNotes)
    chords_m = copy.deepcopy(fullMeasureChords)

    # Strip anything that isn't a Note or Rest / Chord respectively so
    # downstream logic only sees the element types it knows how to handle.
    measure.removeByNotOfClass([note.Note, note.Rest])
    chords_m.removeByNotOfClass([chord.Chord])

    # Determine the beat on which this stream starts.
    # Offsets in music21 are cumulative from the beginning of the score, so
    # we snap to the nearest 4-beat boundary to get the measure's "clock zero".
    measureStartTime   = measure[0].offset - (measure[0].offset % 4)
    measureStartOffset = measure[0].offset - measureStartTime  # unused but kept for clarity

    fullRules = ""   # accumulator for the output token string

    prevNote    = None  # most recent Note (not Rest) — needed for interval calc
    numNonRests = 0     # count of non-rest elements seen so far

    for ix, nr in enumerate(measure):

        # ---- 1. Find the "current" chord ------------------------------------
        # The current chord is the last chord whose offset is ≤ the note's
        # offset.  If no chord qualifies (e.g. the first chord starts slightly
        # after the first note), shift the first chord to the measure start
        # and retry.
        try:
            lastChord = [n for n in chords_m if n.offset <= nr.offset][-1]
        except IndexError:
            # No chord precedes this note — move the first chord to time zero
            # of this measure so the note has some harmonic reference.
            chords_m[0].offset = measureStartTime
            lastChord = [n for n in chords_m if n.offset <= nr.offset][-1]

        # ---- 2. Classify the note type (R / C / S) --------------------------
        elementType = ' '  # placeholder; will be overwritten below

        if isinstance(nr, note.Rest):
            # Rests are unambiguous.
            elementType = 'R'

        elif nr.name in lastChord.pitchNames or isinstance(nr, chord.Chord):
            # The note's pitch class is present in the current chord.
            elementType = 'C'

        elif __is_scale_tone(lastChord, nr):
            # The note belongs to the major or minor scale derived from the
            # current chord, but is not one of the chord's own tones.
            elementType = 'S'

        else:
            # Fall through: treat as a chord tone regardless (keeps the
            # grammar vocabulary bounded and the model simpler).
            elementType = 'C'

        # ---- 3. Compute duration --------------------------------------------
        if ix == len(measure) - 1:
            # Last element: duration runs to the end of the 4-beat measure.
            diff = measureStartTime + 4.0 - nr.offset  # computed but unused below
        else:
            diff = measure[ix + 1].offset - nr.offset  # gap to next onset

        # Encode duration as the element's own quarterLength, not the gap,
        # so that tied or dotted notes are represented correctly.
        noteInfo = "%s,%.3f" % (elementType, nr.quarterLength)

        # ---- 4. Compute interval range (notes only, skip rests) -------------
        # The interval range tells the decoder the approximate pitch distance
        # from the previous note.  We add ±m3 headroom so the decoder has a
        # small window of acceptable pitches to choose from rather than being
        # forced to reproduce the exact training interval.
        intervalInfo = ""
        if isinstance(nr, note.Note):
            numNonRests += 1
            if numNonRests == 1:
                # First note in the stream: no previous note → no interval info.
                prevNote = nr
            else:
                noteDist      = interval.Interval(noteStart=prevNote, noteEnd=nr)
                noteDistUpper = interval.add([noteDist, "m3"])       # widen upward
                noteDistLower = interval.subtract([noteDist, "m3"])  # widen downward
                intervalInfo  = ",<%s,%s>" % (noteDistUpper.directedName,
                                              noteDistLower.directedName)
                prevNote = nr

        # ---- 5. Concatenate into one token ----------------------------------
        grammarTerm = noteInfo + intervalInfo
        fullRules  += (grammarTerm + " ")

    return fullRules.rstrip()


def unparse_rules(rules, chords):
    """Decode a grammar string back into a stream of music21 Note/Rest objects.

    This is the *decoding* direction of the module.  It is the inverse of
    parse_melody().  For each token in the grammar string it:
    1. Advances the running time offset by the token's duration.
    2. Inserts a Rest if the type is 'R'.
    3. Otherwise looks up the current chord and selects a pitch that satisfies
       the note-type constraint (chord tone or scale tone).
    4. If an interval range is present (tokens 2 and 3), the pitch is further
       constrained to fall within that range of the previous note.

    Parameters
    ----------
    rules : str
        Space-separated grammar string, e.g. the output of __generate_rules()
        in main.py after pruning.
    chords : music21.stream.Voice
        Chord stream for the current bar.  Used to determine harmonic context
        at each point in time.

    Returns
    -------
    music21.stream.Voice
        A Voice containing the decoded Note and Rest objects at their
        computed offsets.

    Implementation note — "no interval range" vs "with interval range"
    -------------------------------------------------------------------
    Tokens with exactly 2 comma-separated fields have no interval range
    (typically the first note of a bar, or rests).  Those with 4 fields carry
    upper and lower interval bounds that constrain pitch selection.
    """
    elements   = stream.Voice()
    currOffset = 0.0   # running beat offset within the bar
    prevElement = None # most recent inserted Note (for interval constraint)

    for ix, ruleElement in enumerate(rules.split(' ')):
        terms = ruleElement.split(',')

        # Advance the offset by this token's duration before inserting.
        currOffset += float(terms[1])

        # ---- Rest -----------------------------------------------------------
        if terms[0] == 'R':
            rNote = note.Rest(quarterLength=float(terms[1]))
            elements.insert(currOffset, rNote)
            continue  # no pitch to select; skip to next token

        # ---- Find the current chord ----------------------------------------
        # The current chord is the last chord in 'chords' whose offset is ≤
        # currOffset.  If the bar starts before any chord, shift the first
        # chord to offset 0 and retry.
        try:
            lastChord = [n for n in chords if n.offset <= currOffset][-1]
        except IndexError:
            chords[0].offset = 0.0
            lastChord = [n for n in chords if n.offset <= currOffset][-1]

        # ---- No interval range (first note, or simple token) ----------------
        if len(terms) == 2:
            # Without a range constraint we just generate an appropriate tone
            # from scratch using the current chord as harmonic context.
            if terms[0] == 'C':
                insertNote = __generate_chord_tone(lastChord)
            elif terms[0] == 'S':
                insertNote = __generate_scale_tone(lastChord)
            else:
                # 'X' or any other type — fall back to a chord tone.
                insertNote = __generate_chord_tone(lastChord)

            insertNote.quarterLength = float(terms[1])
            # Keep the melody in a comfortable mid-range; push very low notes up.
            if insertNote.octave < 4:
                insertNote.octave = 4
            elements.insert(currOffset, insertNote)
            prevElement = insertNote

        # ---- With interval range (most notes after the first) ---------------
        else:
            # Parse the interval bounds from tokens[2] and tokens[3].
            # The '<' and '>' characters are delimiters in the grammar string
            # and must be stripped before music21 can parse the interval name.
            interval1 = interval.Interval(terms[2].replace("<", ''))
            interval2 = interval.Interval(terms[3].replace(">", ''))

            # Ensure interval1 is the upper bound and interval2 is the lower.
            if interval1.cents > interval2.cents:
                upperInterval, lowerInterval = interval1, interval2
            else:
                upperInterval, lowerInterval = interval2, interval1

            # Transpose the previous note by each bound to get absolute pitches.
            lowPitch  = interval.transposePitch(prevElement.pitch, lowerInterval)
            highPitch = interval.transposePitch(prevElement.pitch, upperInterval)

            # Number of semitones in the search window (inclusive).
            numNotes = int(highPitch.ps - lowPitch.ps + 1)

            # Dispatch to the appropriate tone-type checker.
            # Cases C and X both use chord tones; Case S uses scale tones.
            if terms[0] == 'S':
                tone_checker = __is_scale_tone
            else:
                tone_checker = __is_chord_tone

            # Find a note within the pitch range that satisfies tone_checker.
            insertNote = __pick_ranged_note(
                lowPitch, numNotes, lastChord, prevElement, tone_checker
            )

            # Clamp to avoid extremely low-register output.
            if insertNote.octave < 3:
                insertNote.octave = 3

            insertNote.quarterLength = float(terms[1])
            elements.insert(currOffset, insertNote)
            prevElement = insertNote  # update for the next iteration

    return elements


# =============================================================================
# Private helpers
# =============================================================================

def __pick_ranged_note(lowPitch, numNotes, lastChord, prevElement, tone_checker):
    """Select a note from a pitch range that satisfies a harmonic constraint.

    Iterates through every semitone from ``lowPitch`` to
    ``lowPitch + numNotes - 1`` (inclusive), collects those that pass
    ``tone_checker``, and picks one at random — preferring not to repeat the
    exact pitch of ``prevElement`` (avoids melodic stagnation).

    If no pitch in the range satisfies the constraint (e.g. the range is very
    narrow and falls entirely outside the chord), the function falls back to
    transposing the previous note by a whole step up or down at random.

    Parameters
    ----------
    lowPitch : music21.pitch.Pitch
        The lowest pitch of the search window.
    numNotes : int
        Number of semitones in the window (``high.ps - low.ps + 1``).
    lastChord : music21.chord.Chord
        The current harmony — passed to tone_checker.
    prevElement : music21.note.Note
        The note immediately before this one in the generated stream.
    tone_checker : callable(chord, note) -> bool
        Either __is_chord_tone or __is_scale_tone depending on the token type.

    Returns
    -------
    music21.note.Note
        A note within (or near) the requested pitch window.
    """
    candidates = []
    for i in range(numNotes):
        # Transpose lowPitch up by i semitones and simplify enharmonic spelling
        # (e.g. B# → C, Fb → E) so music21 pitch comparisons work correctly.
        currNote = note.Note(lowPitch.transpose(i).simplifyEnharmonic())
        if tone_checker(lastChord, currNote):
            candidates.append(currNote)

    if len(candidates) > 1:
        # Prefer a note different from the previous element to encourage motion.
        non_unison = [n for n in candidates
                      if n.nameWithOctave != prevElement.nameWithOctave]
        return random.choice(non_unison if non_unison else candidates)
    elif len(candidates) == 1:
        return candidates[0]
    else:
        # No valid candidate found — step up or down a whole tone as a fallback.
        return prevElement.transpose(random.choice([-2, 2]))


def __is_scale_tone(chord, note):
    """Return True if ``note`` belongs to the major or minor scale of ``chord``.

    The scale is derived by asking music21 which major or minor scale contains
    all of the chord's pitches.  The chord quality (major / minor / other)
    determines whether a MajorScale or MinorScale is tried.

    Parameters
    ----------
    chord : music21.chord.Chord
        The current harmony.
    note : music21.note.Note
        The note to test.

    Returns
    -------
    bool
    """
    # Choose scale type based on chord quality: major chords → major scale,
    # everything else (minor, diminished, augmented, …) → minor scale.
    scaleType = scale.MinorScale()
    if chord.quality == 'major':
        scaleType = scale.MajorScale()

    # Derive the specific scale that fits this chord, then collect pitch names.
    # Octave is irrelevant for membership testing, so we only compare names.
    scales        = scaleType.derive(chord)
    allPitches    = list(set([pitch for pitch in scales.getPitches()]))
    allNoteNames  = [i.name for i in allPitches]

    return note.name in allNoteNames


def __is_chord_tone(lastChord, note):
    """Return True if ``note``'s pitch class is present in ``lastChord``.

    Parameters
    ----------
    lastChord : music21.chord.Chord
        The current harmony.
    note : music21.note.Note
        The note to test.

    Returns
    -------
    bool
    """
    # Compare pitch *names* (not nameWithOctave) so octave doublings match.
    return note.name in (p.name for p in lastChord.pitches)


def __generate_chord_tone(lastChord):
    """Return a random Note whose pitch is one of the chord's tones.

    Pitches are represented with their octave (e.g. "C4", "E3") so the
    generated note lands in a musically sensible register rather than
    defaulting to octave 0.

    Parameters
    ----------
    lastChord : music21.chord.Chord

    Returns
    -------
    music21.note.Note
    """
    lastChordNoteNames = [p.nameWithOctave for p in lastChord.pitches]
    return note.Note(random.choice(lastChordNoteNames))


def __generate_scale_tone(lastChord):
    """Return a random Note that belongs to the scale derived from ``lastChord``.

    The octave of the returned note is chosen randomly from the octaves
    present in the chord, keeping the melody in a register consistent with
    the accompaniment.

    Parameters
    ----------
    lastChord : music21.chord.Chord

    Returns
    -------
    music21.note.Note
    """
    # Derive the appropriate scale (same logic as __is_scale_tone).
    scaleType = scale.MinorScale()
    if lastChord.quality == 'major':
        scaleType = scale.MajorScale()

    scales       = scaleType.derive(lastChord)
    allPitches   = list(set([pitch for pitch in scales.getPitches()]))
    allNoteNames = [i.name for i in allPitches]

    # Pick a random pitch name from the scale.
    sNoteName = random.choice(allNoteNames)

    # Assign an octave drawn from those present in the chord so the generated
    # note lands in a register that makes musical sense with the harmony.
    lastChordSort = lastChord.sortAscending()
    sNoteOctave   = random.choice([i.octave for i in lastChordSort.pitches])

    return note.Note("%s%s" % (sNoteName, sNoteOctave))
