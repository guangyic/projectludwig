'''
Author:     Chua Guang Yi
Project:    Ludwig S.T. Meinung (Ludwig for short)

Post-processing functions to prune and clean generated musical output.
'''

import logging
from music21 import note, stream

logger = logging.getLogger(__name__)


def prune_rules(rules):
    '''
    Smoothing pass: remove consecutive duplicate rule tokens.
    E.g. "C,0.500 C,0.500 S,0.250" -> "C,0.500 S,0.250"
    '''
    tokens = rules.split(' ')
    pruned = []
    prev = None
    for token in tokens:
        if token != prev:
            pruned.append(token)
        prev = token
    return ' '.join(pruned)


def prune_notes(notes):
    '''
    Remove notes that are too close in pitch and duration to their predecessor.
    Keeps the first of any run of identical (name + duration) notes.
    '''
    result = stream.Voice()
    prev_name = None
    prev_length = None
    for element in notes:
        if isinstance(element, note.Note):
            if element.name == prev_name and element.quarterLength == prev_length:
                continue
            prev_name = element.name
            prev_length = element.quarterLength
        result.insert(element.offset, element)
    return result


def clean_up_notes(notes):
    '''
    Final cleanup: clamp any notes below octave 3 up to octave 3,
    and any notes above octave 7 down to octave 7.
    '''
    result = stream.Voice()
    for element in notes:
        if isinstance(element, note.Note):
            if element.octave < 3:
                element.octave = 3
            elif element.octave > 7:
                element.octave = 7
        result.insert(element.offset, element)
    return result
