import unittest

from homr.key_signatures import leading_key, settle_key_signatures
from homr.transformer.vocabulary import EncodedSymbol


def key(fifths: int, **probabilities: float) -> EncodedSymbol:
    """A key signature read with the given probabilities, keys named k-3, k0, k2..."""
    symbol = EncodedSymbol(f"keySignature_{fifths}")
    symbol.rhythm_probabilities = {
        "keySignature_" + name.removeprefix("k").replace("m", "-"): p
        for name, p in probabilities.items()
    }
    return symbol


def staff(signature: EncodedSymbol) -> list[EncodedSymbol]:
    return [EncodedSymbol("clef_G2"), signature, EncodedSymbol("note_4", "E4")]


def sure(fifths: int) -> EncodedSymbol:
    return key(fifths, **{f"k{fifths}".replace("-", "m"): 0.9})


class TestLeadingKey(unittest.TestCase):
    def test_the_key_before_the_first_note(self) -> None:
        self.assertEqual(leading_key(staff(sure(-3))), sure(-3))

    def test_a_key_change_later_in_the_staff_is_not_leading(self) -> None:
        symbols = [EncodedSymbol("clef_G2"), EncodedSymbol("note_4", "E4"), sure(2)]
        self.assertIsNone(leading_key(symbols))


class TestSettleKeySignatures(unittest.TestCase):
    def test_keys_read_with_confidence_stay(self) -> None:
        staffs = {(0, 0): staff(sure(0)), (1, 0): staff(sure(-3)), (2, 0): staff(sure(-3))}
        self.assertEqual(settle_key_signatures(staffs), {})

    def test_an_unsure_key_takes_the_key_around_it_if_likely(self) -> None:
        # Read with one flat, but three flats were likely too
        unsure = key(-1, km1=0.32, k0=0.18, km3=0.11, k1=0.08)
        staffs = {(0, 0): staff(sure(-3)), (1, 0): staff(unsure), (2, 0): staff(sure(-3))}
        self.assertEqual(settle_key_signatures(staffs), {(1, 0): -3})

    def test_even_a_less_likely_key_around_it_wins(self) -> None:
        unsure = key(-1, km1=0.42, k0=0.34, km3=0.03)
        staffs = {(0, 0): staff(sure(-3)), (1, 0): staff(unsure)}
        self.assertEqual(settle_key_signatures(staffs), {(1, 0): -3})

    def test_a_key_the_decoder_never_saw_there_is_not_forced(self) -> None:
        unsure = key(-1, km1=0.42, k0=0.34, k1=0.05)
        staffs = {(0, 0): staff(sure(-3)), (1, 0): staff(unsure)}
        self.assertEqual(settle_key_signatures(staffs), {})

    def test_the_staffs_of_its_own_system_come_first(self) -> None:
        unsure = key(-1, km1=0.3, km3=0.2, k2=0.2)
        staffs = {
            (0, 0): staff(sure(-3)),
            (1, 0): staff(unsure),
            (1, 1): staff(sure(2)),
        }
        self.assertEqual(settle_key_signatures(staffs), {(1, 0): 2})

    def test_an_unsure_staff_between_two_keys_may_take_either(self) -> None:
        # A real change of key from C to three flats, and the staff between unsure
        unsure = key(-1, km1=0.3, km3=0.25, k0=0.1)
        staffs = {(0, 0): staff(sure(0)), (1, 0): staff(unsure), (2, 0): staff(sure(-3))}
        self.assertEqual(settle_key_signatures(staffs), {(1, 0): -3})

    def test_without_any_sure_key_the_page_decides(self) -> None:
        staffs = {
            (0, 0): staff(key(-1, km1=0.3, km3=0.25)),
            (1, 0): staff(key(-3, km3=0.4, km1=0.1)),
            (2, 0): staff(key(1, k1=0.3, km3=0.2)),
        }
        self.assertEqual(settle_key_signatures(staffs), {(0, 0): -3, (2, 0): -3})

    def test_staffs_without_a_key_signature_are_left_alone(self) -> None:
        staffs = {(0, 0): staff(sure(-3)), (1, 0): [EncodedSymbol("clef_G2")]}
        self.assertEqual(settle_key_signatures(staffs), {})
