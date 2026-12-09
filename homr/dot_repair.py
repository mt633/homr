"""
Takes off a dot which the transformer read where none is printed.

A speck next to a note head, on a photo above all, reads as a dot. The voice of that note
then runs past the voices beside it: at the next chord they start together, it has not
ended yet, and the MusicXML generator lets the others wait for it with a gap. The measure
does not make sense in the way triplet_restoration checks it, without knowing the time
signature: a voice which does not carry on where its previous note ended.

If taking the dot off the notes of one voice in one chord makes every voice of the measure
carry on, and no other dot does the same, that dot was not printed.
"""

import copy
import re

from homr.transformer.vocabulary import EncodedSymbol
from homr.triplet_restoration import (
    _MAX_MEASURE_LENGTH,
    Measure,
    _count_breaks,
    _get_length,
    _split_into_measures,
)

_DOTTED = re.compile(r"(note|rest)_\d+\.+$")


def _undotted(symbol: EncodedSymbol) -> EncodedSymbol:
    result = copy.copy(symbol)
    result.rhythm = symbol.rhythm[:-1]
    result._duration = None
    return result


def _dotted_in_a_chord(measure: Measure, symbols: list[EncodedSymbol]) -> list[frozenset[int]]:
    """The dotted notes of each voice in each chord of the measure."""
    found = []
    for chord in measure:
        for voice in sorted({voice for voice, _, _ in chord}):
            dotted = frozenset(
                index
                for v, _, index in chord
                if v == voice and _DOTTED.match(symbols[index].rhythm)
            )
            if dotted:
                found.append(dotted)
    return found


def _without_dots(
    measure: Measure, symbols: list[EncodedSymbol], indices: frozenset[int]
) -> Measure:
    return [
        [
            (
                (voice, _undotted(symbols[index]).get_duration().fraction, index)
                if index in indices
                else (voice, duration, index)
            )
            for voice, duration, index in chord
        ]
        for chord in measure
    ]


def _dot_not_printed(measure: Measure, symbols: list[EncodedSymbol]) -> frozenset[int]:
    """The notes of the measure whose dot was not printed, if there is one such dot."""
    if _count_breaks(measure)[0] == 0 or _get_length(measure) > _MAX_MEASURE_LENGTH:
        return frozenset()
    repairs = [
        indices
        for indices in _dotted_in_a_chord(measure, symbols)
        if _count_breaks(_without_dots(measure, symbols, indices))[0] == 0
    ]
    return repairs[0] if len(repairs) == 1 else frozenset()


def remove_dots_not_printed(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """
    Takes the symbols of one voice of a page and returns them with the dots which make
    a measure fall apart taken off (see the module's description).
    """
    undotted = {
        index
        for measure in _split_into_measures(symbols)
        for index in _dot_not_printed(measure, symbols)
    }
    return [_undotted(symbol) if i in undotted else symbol for i, symbol in enumerate(symbols)]
