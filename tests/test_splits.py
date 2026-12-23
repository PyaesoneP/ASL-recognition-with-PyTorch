import random

from src.splits import contiguous_split


def number(path):
    return int("".join(c for c in path if c.isdigit()))


def test_split_is_contiguous_with_a_gap_at_each_boundary():
    paths = [f"A/A{i}.jpg" for i in range(1, 501)]
    random.Random(0).shuffle(paths)
    train, val, test = (sorted(map(number, part)) for part in contiguous_split(paths, gap=10))
    assert (len(train), len(val), len(test)) == (380, 50, 50)
    assert val[0] - train[-1] == 11 and test[0] - val[-1] == 11
    for part in (train, val, test):
        assert part == list(range(part[0], part[-1] + 1))


def test_each_recording_is_split_on_its_own():
    paths = [f"A/A{i}.jpg" for i in range(300)] + [f"A/me_{i}.jpg" for i in range(300)]
    for part in contiguous_split(paths):
        assert {p.split("/")[1][0] for p in part} == {"A", "m"}


def test_a_short_recording_only_trains():
    paths = [f"A/x{i}.jpg" for i in range(12)]
    train, val, test = contiguous_split(paths)
    assert len(train) == 12 and not val and not test


def test_no_file_is_in_two_splits():
    train, val, test = map(set, contiguous_split([f"B{i}.png" for i in range(1000)]))
    assert not (train & val or train & test or val & test)
