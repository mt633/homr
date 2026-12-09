"""
Moves the position of a rest which fills its measure alone into the middle of that measure.

The position of a rest comes from the transformer's center of attention, like a note's, but
unlike a note it has no note head to be moved onto (see note_head_snapping). Over a run of
measure rests the attention can drift far: two measures apart, two rests a few pixels
apart near the clef. A rest alone in its measure is printed in the middle of the measure,
so where the bar lines found on the page match the ones the transformer read, the rest is
put between them.
"""

import bisect

import cv2
import numpy as np

from homr.model import Staff
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray

Point = tuple[float, float]

# Gray level: darker is ink. Light, as a bar line on a scan can be gray, not black.
INK = 200
# A bar line is ink over at least this share of the staff's height.
BAR_INK = 0.9
# Columns of bar line ink closer together than this, in unit sizes, are one bar line: a
# double bar line, a final one with its thick line.
BAR_WIDTH = 1.5
# A column this close to a note head, in unit sizes, may be its stem.
NOTE_CLEAR = 1.0
# A bar line this close to where the staff begins, in unit sizes, opens the system: the
# transformer reads no bar line there.
SYSTEM_START = 1.0
# Bar lines are looked for this far past where the staff was found to end, in unit sizes.
SYSTEM_END = 1.0
# Where the counts differ, a bar line read is matched to one on the page at most this far
# from its attention, in unit sizes.
BAR_MATCH = 5.0

_SIGNATURES = ("clef", "keySignature", "timeSignature")


def _is_bar_line(rhythm: str) -> bool:
    return rhythm in ("barline", "doublebarline", "bolddoublebarline") or rhythm.startswith(
        "repeat"
    )


def find_bar_lines(image: NDArray, staff: Staff) -> list[float]:
    """
    The x of each bar line crossing the staff on the page, left to right: columns with ink
    over the height of the staff, away from the note heads.
    """
    if not staff.grid:
        return []
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # noqa: PLR2004
    unit = staff.average_unit_size
    grid_x = [point.x for point in staff.grid]
    heads = [note.center[0] for note in staff.get_notes()]
    start = staff.min_x + SYSTEM_START * unit
    columns: list[int] = []
    for x in range(
        max(0, int(start)), min(gray.shape[1], int(staff.max_x + SYSTEM_END * unit) + 1)
    ):
        point = staff.grid[min(bisect.bisect_left(grid_x, x), len(grid_x) - 1)]
        top, bottom = int(round(point.y[0])), int(round(point.y[-1]))
        if bottom <= top or top < 0 or bottom >= gray.shape[0]:
            continue
        if any(abs(x - head) <= NOTE_CLEAR * unit for head in heads):
            continue
        if np.mean(gray[top : bottom + 1, x] < INK) >= BAR_INK:
            columns.append(x)
    bar_lines: list[list[int]] = []
    for x in columns:
        if bar_lines and x - bar_lines[-1][-1] <= BAR_WIDTH * unit:
            bar_lines[-1].append(x)
        else:
            bar_lines.append([x])
    return [float(np.mean(group)) for group in bar_lines]


def _matched(
    bars: list[int], points: list[Point | None], bar_lines: list[float], unit: float
) -> list[float | None]:
    """
    The bar line on the page for each bar line the transformer read, None where none is
    found. As many on both sides are taken in order, however far the attention strayed;
    otherwise each takes the next one within BAR_MATCH of its attention.
    """
    if len(bars) == len(bar_lines):
        return list(bar_lines)
    result: list[float | None] = []
    start = 0
    for bar in bars:
        point = points[bar]
        near = [
            k
            for k in range(start, len(bar_lines))
            if point is not None and abs(bar_lines[k] - point[0]) <= BAR_MATCH * unit
        ]
        if not near or point is None:
            result.append(None)
            continue
        k = min(near, key=lambda k: abs(bar_lines[k] - point[0]))
        result.append(bar_lines[k])
        start = k + 1
    return result


def place_lone_rests(
    symbols: list[EncodedSymbol],
    points: list[Point | None],
    bar_lines: list[float],
    staff_start: float,
    unit: float,
) -> list[Point | None]:
    """
    The positions of the symbols of one staff, with every rest that is alone in its measure
    moved into the middle of it, where both its bar lines are found on the page (see
    _matched). The first measure begins after the clef and the signatures.
    """
    bars = [index for index, symbol in enumerate(symbols) if _is_bar_line(symbol.rhythm)]
    if not bars or not bar_lines:
        return list(points)
    result = list(points)
    begin = 0
    left: float | None = staff_start
    for bar, right in zip(bars, _matched(bars, points, bar_lines, unit), strict=True):
        measure = range(begin, bar)
        begin = bar + 1
        if left is None or right is None:
            left = right
            continue
        signatures = [
            point[0]
            for index in measure
            if symbols[index].rhythm.startswith(_SIGNATURES)
            and (point := points[index]) is not None
            and left < point[0] < right
        ]
        if signatures:
            left = max(signatures)
        rests = [index for index in measure if symbols[index].rhythm.startswith("rest")]
        notes = [index for index in measure if symbols[index].rhythm.startswith("note")]
        if len(rests) == 1 and not notes and (point := points[rests[0]]) is not None:
            result[rests[0]] = ((left + right) / 2, point[1])
        left = right
    return result
