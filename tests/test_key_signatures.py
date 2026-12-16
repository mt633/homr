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

    def test_a_real_change_of_key_stays(self) -> None:
        # Each staff finds the other key a little likely too
        c = key(0, k0=0.85, km3=0.02)
        e_flat = key(-3, km3=0.85, k0=0.02)
        staffs = {(0, 0): staff(c), (1, 0): staff(c), (2, 0): staff(e_flat), (3, 0): staff(e_flat)}
        self.assertEqual(settle_key_signatures(staffs), {})

    def test_an_unsure_key_takes_the_key_around_it_if_likely(self) -> None:
        # Read with one flat, but three flats were likely too
        unsure = key(-1, km1=0.32, k0=0.18, km3=0.11, k1=0.08)
        staffs = {(0, 0): staff(sure(-3)), (1, 0): staff(unsure), (2, 0): staff(sure(-3))}
        self.assertEqual(settle_key_signatures(staffs), {(1, 0): -3})

    def test_even_a_key_read_with_confidence_yields_to_the_page(self) -> None:
        misread = key(-1, km1=0.83, km3=0.03)
        staffs = {
            (0, 0): staff(sure(-3)),
            (0, 1): staff(sure(-3)),
            (1, 0): staff(misread),
            (1, 1): staff(sure(-3)),
            (2, 0): staff(sure(-3)),
            (2, 1): staff(sure(-3)),
        }
        self.assertEqual(settle_key_signatures(staffs), {(1, 0): -3})

    def test_a_key_the_decoder_never_saw_there_is_not_forced(self) -> None:
        unsure = key(-1, km1=0.42, k0=0.34, k1=0.05)
        staffs = {(0, 0): staff(sure(-3)), (1, 0): staff(unsure), (2, 0): staff(sure(-3))}
        self.assertEqual(settle_key_signatures(staffs), {})

    def test_the_staffs_of_a_system_share_its_key(self) -> None:
        unsure = key(-1, km1=0.3, km3=0.2, k2=0.2)
        staffs = {(0, 0): staff(unsure), (0, 1): staff(sure(-3))}
        self.assertEqual(settle_key_signatures(staffs), {(0, 0): -3})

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

    def test_a_transposing_part_keeps_its_key(self) -> None:
        # A B-flat clarinet under a part in three flats writes one flat
        concert = key(-3, km3=0.85, km1=0.03)
        clarinet = key(-1, km1=0.85, km3=0.03)
        staffs = {(system, 0): staff(concert) for system in range(3)}
        staffs |= {(system, 1): staff(clarinet) for system in range(3)}
        self.assertEqual(settle_key_signatures(staffs), {})

    def test_a_transposing_part_is_read_in_its_own_key(self) -> None:
        misread = key(-3, km3=0.6, km1=0.1)
        staffs = {(system, 0): staff(sure(-3)) for system in range(3)}
        staffs |= {(0, 1): staff(sure(-1)), (1, 1): staff(sure(-1)), (2, 1): staff(misread)}
        self.assertEqual(settle_key_signatures(staffs), {(2, 1): -1})

    def test_a_part_without_key_signature_keeps_it_through_a_change_of_key(self) -> None:
        # A horn written without key signature, the others change from C to three flats
        staffs = {(0, 0): staff(sure(0)), (1, 0): staff(sure(0))}
        staffs |= {(2, 0): staff(sure(-3)), (3, 0): staff(sure(-3))}
        staffs |= {(system, 1): staff(sure(0)) for system in range(4)}
        self.assertEqual(settle_key_signatures(staffs), {})

    def test_staffs_without_a_key_signature_are_left_alone(self) -> None:
        staffs = {(0, 0): staff(sure(-3)), (1, 0): [EncodedSymbol("clef_G2")]}
        self.assertEqual(settle_key_signatures(staffs), {})
