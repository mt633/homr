"""
One key signature where the decoder was unsure of a staff's.

Each staff is read on its own, and on a blurred photo the small flats and sharps of a
key signature are hard to make out: the decoder might read one flat on a staff and three
on the next, and then reads the notes of each staff in the key it read there. Where it
was sure, it was right: a key it reads with a high probability is taken as it is, a
real change of key included. Where it was unsure, the key the staves around it were
read with is usually the right one, and is most often among the decoder's own
alternatives for the staff.

So a staff whose key signature the decoder was unsure of gets, of the keys it found
likely there, the one that weighs most once any change from the keys around it is
counted as unlikely: the keys of the other staffs of its system read with confidence,
or else those of the nearest such systems before and after it, or, if no staff of the
page was read with confidence, the key all staves together find most likely. If that
is not the key it read, the staff is read again with that key (see
ScoreDecoder.generate), so its notes follow the key too.
"""

from collections.abc import Mapping

from homr.transformer.vocabulary import EncodedSymbol

KEY_PREFIX = "keySignature_"
# The decoder is sure of a key signature it reads with at least this probability.
# Its highest probabilities are around 0.9.
CONFIDENT = 0.5
# How likely a staff's key differs from the keys around it, against it being the same.
CHANGE = 0.05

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


def _neighbours(staff: Staff, sure: Mapping[Staff, int]) -> set[int]:
    """The keys read with confidence around a staff: in its system, or else in the
    nearest systems before and after it that have one."""
    system = staff[0]
    same = {key for (other, _), key in sure.items() if other == system}
    if same:
        return same
    before = [other for other, _ in sure if other < system]
    after = [other for other, _ in sure if other > system]
    systems = ([max(before)] if before else []) + ([min(after)] if after else [])
    return {key for (other, _), key in sure.items() if other in systems}


def settle_key_signatures(staffs: Mapping[Staff, list[EncodedSymbol]]) -> dict[Staff, int]:
    """
    The staves to read again, and the key to read each in: the staves whose key
    signature the decoder was unsure of, and for which a key the staves around them
    were read with weighs more.
    """
    keys = {staff: leading_key(symbols) for staff, symbols in staffs.items()}
    read = {staff: symbol for staff, symbol in keys.items() if symbol is not None}
    probabilities = {staff: _key_probabilities(symbol) for staff, symbol in read.items()}
    sure = {
        staff: _fifths(symbol.rhythm)
        for staff, symbol in read.items()
        if probabilities[staff].get(_fifths(symbol.rhythm), 0.0) >= CONFIDENT
    }
    if len(sure) == len(read):
        return {}
    page: dict[int, float] = {}
    for found in probabilities.values():
        for key, probability in found.items():
            page[key] = page.get(key, 0.0) + probability
    settled: dict[Staff, int] = {}
    for staff, symbol in read.items():
        if staff in sure or not probabilities[staff]:
            continue
        around = _neighbours(staff, sure) or {max(page, key=lambda key: page[key])}
        found = probabilities[staff]
        best = max(found, key=lambda key: found[key] * (1.0 if key in around else CHANGE))
        if best != _fifths(symbol.rhythm):
            settled[staff] = best
    return settled
