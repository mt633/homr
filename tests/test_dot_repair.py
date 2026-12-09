import unittest

from homr.dot_repair import remove_dots_not_printed
from homr.transformer.vocabulary import EncodedSymbol
from training.transformer.training_vocabulary import read_token_lines

HEADER = """clef_F4 _ _ _ _ upper
keySignature_-2 . . . . .
timeSignature/4 . . . . ."""

# Bereden väg (a photo): a speck beside the tenor's half note reads as a dot, so the bass
# has to wait a beat for the tenor at the third beat.
SPECK_BESIDE_A_HALF_NOTE = """note_2. B3 _ _ _ upper&note_8. G3 _ _ _ upper2
note_16 F3 _ _ _ upper2
note_8 E3 _ _ _ upper2
note_8 D3 _ _ _ upper2
note_4 C4 _ _ _ upper&note_4 C3 _ _ _ upper2
note_4 A3 _ _ _ upper&note_4 D3 _ _ _ upper2
barline . . . . ."""

# The same dotted half note, printed: the bass carries on with the tenor.
DOTTED_HALF_NOTE = """note_2. B3 _ _ _ upper&note_8. G3 _ _ _ upper2
note_16 F3 _ _ _ upper2
note_8 E3 _ _ _ upper2
note_8 D3 _ _ _ upper2
note_4 C3 _ _ _ upper2
note_4 A3 _ _ _ upper&note_4 D3 _ _ _ upper2
barline . . . . ."""

# Two dotted eighths in a row run past the bass by a sixteenth: either dot could be the one
# not printed.
TWO_DOTS_EITHER_WAY = """note_8. B3 _ _ _ upper&note_4 G3 _ _ _ upper2
note_8. A3 _ _ _ upper
note_16 F3 _ _ _ upper2
note_4 A3 _ _ _ upper&note_4 D3 _ _ _ upper2
barline . . . . ."""


def _voice(*parts: str) -> list[EncodedSymbol]:
    return read_token_lines("\n".join(parts).splitlines())


def _rhythms(symbols: list[EncodedSymbol]) -> list[str]:
    return [s.rhythm for s in symbols if s.rhythm.startswith(("note", "rest"))]


class TestRemoveDotsNotPrinted(unittest.TestCase):
    def test_a_dot_which_makes_a_voice_run_past_the_others_is_taken_off(self) -> None:
        result = remove_dots_not_printed(_voice(HEADER, SPECK_BESIDE_A_HALF_NOTE))
        self.assertEqual(
            _rhythms(result),
            ["note_2", "note_8.", "note_16", "note_8", "note_8"] + ["note_4"] * 4,
        )

    def test_a_dot_which_fits_the_measure_is_kept(self) -> None:
        symbols = _voice(HEADER, DOTTED_HALF_NOTE)
        self.assertEqual(_rhythms(remove_dots_not_printed(symbols)), _rhythms(symbols))

    def test_where_more_than_one_dot_would_do_none_is_taken_off(self) -> None:
        symbols = _voice(HEADER, TWO_DOTS_EITHER_WAY)
        self.assertEqual(_rhythms(remove_dots_not_printed(symbols)), _rhythms(symbols))


if __name__ == "__main__":
    unittest.main()
