"""Compare paired 840x480 pilot renders. Only tests removal of the sky sliver."""
import sys
import numpy as np
from PIL import Image


def check(before, after):
    a, b = [np.asarray(Image.open(p).convert('RGB'), dtype=float) for p in (before, after)]
    assert a.shape == b.shape == (480,840,3)
    roi = np.s_[220:283,165:193]
    counts = [int((im[roi].mean(axis=2) < 150).sum()) for im in (a,b)]
    changed = np.max(abs(a-b), axis=2) > 30
    outside = changed.copy()
    outside[roi] = False
    print(before, 'dark pixels', counts, 'other strong changes above river', outside[:285].sum())
    assert counts[0] > 50 and counts[1] < counts[0]*.1
    assert outside[:285].sum() < 50


if __name__ == '__main__':
    check(*sys.argv[1:])
