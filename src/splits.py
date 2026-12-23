"""Train/validation/test splits that keep neighbouring video frames together.

The training images are consecutive frames, so a random split puts
near-identical pictures in train and test and measures memory rather than
generalisation. Here each split is one contiguous run of the recording, with
the frames next to each boundary dropped.

This is still the same signer and room. Only images from new people can show
how the model does on new people.
"""

import re
from collections import defaultdict
from pathlib import Path


def natural_key(name):
    """Sort A2 before A10, so file order is capture order."""
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]


def source_of(path):
    """Files from one recording share a name once the digits are removed."""
    return re.sub(r"[\d_\-\s]+", "", Path(path).stem).lower()


def contiguous_split(paths, val_fraction=0.10, test_fraction=0.10, gap=10):
    """Split one class's files into (train, val, test), oldest frames first.

    ``gap`` frames are dropped at each boundary. A recording too short to
    spare them gives all its frames to train.
    """
    recordings = defaultdict(list)
    for path in paths:
        recordings[source_of(path)].append(path)
    train, val, test = [], [], []
    for source in sorted(recordings):
        frames = sorted(recordings[source], key=lambda p: natural_key(Path(p).name))
        n = len(frames)
        n_val, n_test = int(n * val_fraction), int(n * test_fraction)
        n_train = n - n_val - n_test - 2 * gap
        if not n_val or not n_test or n_train < n_val + n_test:
            train.extend(frames)
            continue
        train.extend(frames[:n_train])
        val.extend(frames[n_train + gap:n_train + gap + n_val])
        test.extend(frames[n - n_test:])
    return train, val, test
