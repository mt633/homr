"""
One key signature for the staves of a page that belong together.

Each staff is read on its own, and on a blurred photo the small flats and sharps of a
key signature are hard to make out: the decoder might read one flat on a staff and three
on the next, and then reads the notes of each staff in the key it read there, even with a
high probability. The other staves of the page tell which key is right.

The page is in one key at a time and changes it rarely, at a new system. Every part
writes that key, a transposing part (a B-flat clarinet, an E-flat saxophone) as the same
number of fifths away from it on every system. So the key signatures of the page are
settled together: the keys of its systems and the transposition of each part (the
staves of a voice) that the decoder's own probabilities for all staves find most likely,
counting each change of key and each transposed part as unlikely.

A staff whose key differs from the settled one is read again with that key (see
ScoreDecoder.generate), so its notes follow the key too; but only if the decoder found
the key likely there itself, so that a staff it reads differently with good reason (a
horn written without key signature) keeps its key.
"""

import math
from collections.abc import Mapping, Sequence

from homr.transformer.vocabulary import EncodedSymbol

KEY_PREFIX = "keySignature_"
KEYS = range(-7, 8)
# How likely the key changes from one system to the next, against it staying.
CHANGE = 0.01
# How likely a part is transposed, against it being written in the key of the others.
TRANSPOSED = 0.01
# Transposing instruments write up to three fifths from the key: F +1, B-flat +2,
# E-flat +3, A -3...
TRANSPOSITIONS = range(-3, 4)
# The probability of a key the decoder didn't list for a staff, those it lists are likely.
UNLIKELY = 0.001

Staff = tuple[int, int]  # the system's index and the voice


def leading_key(symbols: list[EncodedSymbol]) -> EncodedSymbol | None:
    """The key signature a staff starts with, before its first note or rest."""
    for symbol in symbols:
        if symbol.rhythm.startswith(("note", "rest")):
            return None
        if symbol.rhythm.startswith(KEY_PREFIX):
            return symbol
    return None


def _fifths(rhythm: str) -> int:
    return int(rhythm.removeprefix(KEY_PREFIX))


def _key_probabilities(symbol: EncodedSymbol) -> dict[int, float]:
    return {
        _fifths(token): probability
        for token, probability in symbol.rhythm_probabilities.items()
        if token.startswith(KEY_PREFIX)
    }


def _log(probabilities: Mapping[int, float], key: int) -> float:
    return math.log(probabilities.get(key, UNLIKELY))


def _keys_of_systems(
    systems: Sequence[Mapping[int, Mapping[int, float]]], transposition: Mapping[int, int]
) -> tuple[float, list[int]]:
    """The most likely key of each system, as the voices without transposition write
    it, and its log likelihood, given the transposition of each voice."""
    found = [
        {
            key: sum(_log(found, key + transposition[voice]) for voice, found in system.items())
            for key in KEYS
        }
        for system in systems
    ]
    change = math.log(CHANGE)
    scores = dict(found[0])
    previous: list[dict[int, int]] = []
    for system in found[1:]:
        best = max(KEYS, key=lambda key: scores[key])
        came_from = {key: key if scores[key] >= scores[best] + change else best for key in KEYS}
        previous.append(came_from)
        scores = {
            key: scores[came_from[key]] + (0 if came_from[key] == key else change) + system[key]
            for key in KEYS
        }
    key = max(KEYS, key=lambda key: scores[key])
    likelihood = scores[key]
    keys = [key]
    for came_from in reversed(previous):
        key = came_from[key]
        keys.append(key)
    return likelihood, keys[::-1]


def _transpositions(systems: Sequence[Mapping[int, Mapping[int, float]]]) -> dict[int, int]:
    """The transposition of each voice from the first one: each voice is transposed in
    turn while that makes the page more likely."""
    voices = sorted({voice for system in systems for voice in system})

    def likelihood(transposition: Mapping[int, int]) -> float:
        transposed = sum(1 for shift in transposition.values() if shift != 0)
        return _keys_of_systems(systems, transposition)[0] + transposed * math.log(TRANSPOSED)

    transposition = dict.fromkeys(voices, 0)
    best = likelihood(transposition)
    improved = True
    while improved:
        improved = False
        for voice in voices[1:]:
            for shift in TRANSPOSITIONS:
                candidate = {**transposition, voice: shift}
                score = likelihood(candidate)
                if score > best:
                    best, transposition, improved = score, candidate, True
    return transposition


def settle_key_signatures(staffs: Mapping[Staff, list[EncodedSymbol]]) -> dict[Staff, int]:
    """
    The staves to read again, and the key to read each in: those whose key signature
    differs from the one settled for the page, if the decoder found that key likely.
    """
    read = {
        staff: symbol
        for staff, symbol in ((staff, leading_key(symbols)) for staff, symbols in staffs.items())
        if symbol is not None and symbol.rhythm_probabilities
    }
    numbers = sorted({system for system, _ in read})
    systems: list[dict[int, dict[int, float]]] = [{} for _ in numbers]
    for (system, voice), symbol in read.items():
        systems[numbers.index(system)][voice] = _key_probabilities(symbol)
    if not systems:
        return {}
    transposition = _transpositions(systems)
    keys = _keys_of_systems(systems, transposition)[1]
    settled: dict[Staff, int] = {}
    for (system, voice), symbol in read.items():
        key = keys[numbers.index(system)] + transposition[voice]
        if key != _fifths(symbol.rhythm) and key in _key_probabilities(symbol):
            settled[(system, voice)] = key
    return settled
