import unittest

import numpy as np

from homr.model import Staff, StaffPoint
from homr.rest_placement import find_bar_lines, place_lone_rests
from homr.transformer.vocabulary import EncodedSymbol


def _symbols(*rhythms: str) -> list[EncodedSymbol]:
    return [EncodedSymbol(rhythm) for rhythm in rhythms]


class TestPlaceLoneRests(unittest.TestCase):
    def test_a_rest_alone_in_its_measure_goes_to_its_middle(self) -> None:
        # Vingar som örnen: an intro of measure rests, the attention near the clef.
        symbols = _symbols("clef_G2", "rest_1", "barline", "rest_1", "barline")
        points = [(20.0, 5.0), (30.0, 5.0), (100.0, 0.0), (35.0, 5.0), (200.0, 0.0)]
        placed = place_lone_rests(symbols, points, [100.0, 200.0], 0.0, 10.0)
        self.assertEqual(placed[1], (60.0, 5.0))
        self.assertEqual(placed[3], (150.0, 5.0))

    def test_a_rest_beside_notes_keeps_its_position(self) -> None:
        symbols = _symbols("note_4", "rest_2", "note_4", "barline")
        points = [(10.0, 0.0), (40.0, 0.0), (80.0, 0.0), (100.0, 0.0)]
        self.assertEqual(place_lone_rests(symbols, points, [100.0], 0.0, 10.0), points)

    def test_with_a_bar_line_missing_its_neighbours_are_matched_by_position(self) -> None:
        # Ingen ensam: the system's last bar line was not found on the page.
        symbols = _symbols("rest_1", "barline", "rest_1", "barline", "rest_1", "barline")
        points = [(30.0, 0.0), (95.0, 0.0), (35.0, 0.0), (210.0, 0.0), (40.0, 0.0), (300.0, 0.0)]
        placed = place_lone_rests(symbols, points, [100.0, 200.0], 0.0, 10.0)
        self.assertEqual(
            [placed[0], placed[2], placed[4]], [(50.0, 0.0), (150.0, 0.0), (40.0, 0.0)]
        )

    def test_nothing_moves_where_no_bar_line_is_near(self) -> None:
        symbols = _symbols("rest_1", "barline", "rest_1", "barline")
        points = [(30.0, 0.0), (100.0, 0.0), (35.0, 0.0), (200.0, 0.0)]
        self.assertEqual(place_lone_rests(symbols, points, [400.0], 0.0, 10.0), points)


class TestFindBarLines(unittest.TestCase):
    def _staff(self) -> Staff:
        lines = [20.0, 30.0, 40.0, 50.0, 60.0]
        return Staff([StaffPoint(float(x), lines, 0.0) for x in range(0, 400, 10)])

    def test_a_gray_bar_line_is_found_and_a_double_one_is_one(self) -> None:
        page = np.full((80, 400), 255, dtype=np.uint8)
        page[20:61, 100] = 150  # light on a scan
        page[20:61, 300] = 0
        page[20:61, 304:307] = 0
        self.assertEqual(find_bar_lines(page, self._staff()), [100.0, 303.75])

    def test_a_line_short_of_the_staff_is_no_bar_line(self) -> None:
        page = np.full((80, 400), 255, dtype=np.uint8)
        page[30:61, 200] = 0  # a stem
        self.assertEqual(find_bar_lines(page, self._staff()), [])


if __name__ == "__main__":
    unittest.main()
