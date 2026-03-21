'''
Author:     Chua Guang Yi
Project:    Ludwig S.T. Meinung (Ludwig for short)

'''

import copy
import logging
import random

from music21 import chord, interval, note, scale, stream

logger = logging.getLogger(__name__)

#----------------------------MAIN FUNCTIONS-----------------------------------#

'''
Main function that will transform the parsed MIDI data into the first machine-
readable format that we can fit into our model.
Called by __get_theory_syntax in extract.py
'''
def parse_melody(fullMeasureNotes, fullMeasureChords): #(voices, chords)

    # Remove extraneous elements.
    measure = copy.deepcopy(fullMeasureNotes)
    chords_m = copy.deepcopy(fullMeasureChords)
    measure.removeByNotOfClass([note.Note, note.Rest])
    chords_m.removeByNotOfClass([chord.Chord])

    # Information for the start of the measure.
    # 1) measureStartTime: the offset for measure's start
    # 2) measureStartOffset: how long from the measure start to the first element.
    measureStartTime = measure[0].offset - (measure[0].offset % 4)
    measureStartOffset  = measure[0].offset - measureStartTime

    # Iterate over the notes and rests in measure, finding the rules for each
    # note in the measure and adding a string for it.

    fullRules = ""

    # Store previous note. Needed for intervals
    prevNote = None

    # Number of non-rest notes/chords. Need for updating prevNote.
    numNonRests = 0
    for ix, nr in enumerate(measure):
        # Get the last chord. If no last chord, then (assuming chords is
        # >0) shift first chord in chords to the beginning of the measure.
        try:
            lastChord = [n for n in chords_m if n.offset <= nr.offset][-1]
        except IndexError:
            chords_m[0].offset = measureStartTime
            lastChord = [n for n in chords_m if n.offset <= nr.offset][-1]

        # Code the notes
        elementType = ' '
        # R: First, check if it's a rest. Clearly a rest --> only one possibility.
        if isinstance(nr, note.Rest):
            elementType = 'R'
        # C: Next, check to see if note pitch is in the last chord.
        elif nr.name in lastChord.pitchNames or isinstance(nr, chord.Chord):
            elementType = 'C'
        # S: Check if it's a scale tone.
        elif __is_scale_tone(lastChord, nr):
            elementType = 'S'
        # X: Otherwise, it's an arbitrary tone. Generate random chord.
        else:
            elementType = 'C'

        # SECOND, get the length for each element. e.g. 8th note = R8, but
        # to simplify things use the decimal (e.g. R,0.125)
        if (ix == (len(measure)-1)):
            # formula for a in "a - b": start of measure (e.g. 476) + 4
            diff = measureStartTime + 4.0 - nr.offset
        else:
            diff = measure[ix + 1].offset - nr.offset

        # Combine into the note info.
        noteInfo = "%s,%.3f" % (elementType, nr.quarterLength)

        # THIRD, get the differences in range (max range up, max range down) based on where
        # the previous note was. Skips rests
        intervalInfo = ""
        if isinstance(nr, note.Note):
            numNonRests += 1
            if numNonRests == 1:
                prevNote = nr
            else:
                noteDist = interval.Interval(noteStart=prevNote, noteEnd=nr)
                noteDistUpper = interval.add([noteDist, "m3"])
                noteDistLower = interval.subtract([noteDist, "m3"])
                intervalInfo = ",<%s,%s>" % (noteDistUpper.directedName,
                    noteDistLower.directedName)
                prevNote = nr

        # Return. Do lazy evaluation for real-time performance.
        grammarTerm = noteInfo + intervalInfo
        fullRules += (grammarTerm + " ")

    return fullRules.rstrip()

'''
Main function that strips down a measure into individual chords and notes
given a string of notation.
Called in generate in main.py
'''
def unparse_rules(rules, chords):
    elements = stream.Voice()

    # To recalculate last chord.
    currOffset = 0.0
    prevElement = None
    for ix, ruleElement in enumerate(rules.split(' ')):
        terms = ruleElement.split(',')
        currOffset += float(terms[1])

        # Case 1: it's a rest. Just append
        if terms[0] == 'R':
            rNote = note.Rest(quarterLength=float(terms[1]))
            elements.insert(currOffset, rNote)
            continue

        # Get the last chord first so you can find chord note, scale note, etc.
        try:
            lastChord = [n for n in chords if n.offset <= currOffset][-1]
        except IndexError:
            chords[0].offset = 0.0
            lastChord = [n for n in chords if n.offset <= currOffset][-1]

        # If no < > to indicate next note range, use this. Usually from
        # first note or for rests
        if (len(terms) == 2): # If no < >.
            insertNote = note.Note() # default is C

            # Case C: chord
            if terms[0] == 'C':
                insertNote = __generate_chord_tone(lastChord)
            # Case S: scale tone
            elif terms[0] == 'S':
                insertNote = __generate_scale_tone(lastChord)
            # Case X: Anything else — insert a chord tone
            else:
                insertNote = __generate_chord_tone(lastChord)

            # Update the stream of generated notes
            insertNote.quarterLength = float(terms[1])
            if insertNote.octave < 4:
                insertNote.octave = 4
            elements.insert(currOffset, insertNote)
            prevElement = insertNote

        # If < > is present. Usually for notes after the first one.
        else:
            # Get lower, upper intervals and notes.
            interval1 = interval.Interval(terms[2].replace("<",''))
            interval2 = interval.Interval(terms[3].replace(">",''))
            if interval1.cents > interval2.cents:
                upperInterval, lowerInterval = interval1, interval2
            else:
                upperInterval, lowerInterval = interval2, interval1
            lowPitch = interval.transposePitch(prevElement.pitch, lowerInterval)
            highPitch = interval.transposePitch(prevElement.pitch, upperInterval)
            numNotes = int(highPitch.ps - lowPitch.ps + 1)

            # Cases C and X use chord tones; Case S uses scale tones.
            if terms[0] == 'S':
                tone_checker = __is_scale_tone
            else:
                tone_checker = __is_chord_tone

            insertNote = __pick_ranged_note(lowPitch, numNotes, lastChord, prevElement, tone_checker)
            if insertNote.octave < 3:
                insertNote.octave = 3
            insertNote.quarterLength = float(terms[1])
            elements.insert(currOffset, insertNote)

            # Update the previous element.
            prevElement = insertNote

    return elements


#----------------------------CALLED BY MAIN FUNCTIONS-------------------------#

def __pick_ranged_note(lowPitch, numNotes, lastChord, prevElement, tone_checker):
    '''
    Helper: collect candidate notes in [lowPitch, lowPitch+numNotes) that pass
    tone_checker, then pick one at random (avoiding unison with prevElement).
    Falls back to a whole-step transpose if no candidates are found.
    '''
    candidates = []
    for i in range(numNotes):
        currNote = note.Note(lowPitch.transpose(i).simplifyEnharmonic())
        if tone_checker(lastChord, currNote):
            candidates.append(currNote)
    if len(candidates) > 1:
        return random.choice([n for n in candidates
                               if n.nameWithOctave != prevElement.nameWithOctave])
    elif len(candidates) == 1:
        return candidates[0]
    else:
        return prevElement.transpose(random.choice([-2, 2]))


'''
Sub-function to determine if tone is a scale tone
'''
def __is_scale_tone(chord, note):
    # Derive major or minor scales based on the quality of the chord.
    scaleType = scale.MinorScale()
    if chord.quality == 'major':
        scaleType = scale.MajorScale()
    scales = scaleType.derive(chord)
    allPitches = list(set([pitch for pitch in scales.getPitches()]))
    allNoteNames = [i.name for i in allPitches]

    noteName = note.name
    return (noteName in allNoteNames)


'''
Sub-function to determine if tone is a chord tone
'''
def __is_chord_tone(lastChord, note):
    return (note.name in (p.name for p in lastChord.pitches))


'''
Sub-function to generate a chord tone
'''
def __generate_chord_tone(lastChord):
    lastChordNoteNames = [p.nameWithOctave for p in lastChord.pitches]
    return note.Note(random.choice(lastChordNoteNames))


'''
Sub-function to generate a scale tone
'''
def __generate_scale_tone(lastChord):
    # Derive major or minor scales based on the quality of the lastChord.
    scaleType = scale.MinorScale()
    if lastChord.quality == 'major':
        scaleType = scale.MajorScale()
    scales = scaleType.derive(lastChord)
    allPitches = list(set([pitch for pitch in scales.getPitches()]))
    allNoteNames = [i.name for i in allPitches]

    sNoteName = random.choice(allNoteNames)
    lastChordSort = lastChord.sortAscending()
    sNoteOctave = random.choice([i.octave for i in lastChordSort.pitches])
    sNote = note.Note(("%s%s" % (sNoteName, sNoteOctave)))
    return sNote
