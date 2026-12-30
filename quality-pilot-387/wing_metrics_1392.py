"""Directional variation of matched central glass patches. Not a color error."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image


def metrics(image, x, y, w, h):
    pixels = np.asarray(image.convert('RGB'), dtype=float)[y:y+h,x:x+w]
    assert pixels.shape == (h,w,3)
    mean = pixels.mean((0,1))
    value = pixels.mean(2)
    # Average three pixels along each edge to reduce sensitivity to sample noise.
    horizontal = np.abs(np.diff(sum(value[k:k+h-2] for k in range(3)),axis=1)).mean()
    vertical = np.abs(np.diff(sum(value[:,k:k+w-2] for k in range(3)),axis=0)).mean()
    return dict(rgb=mean.round(1).tolist(), vertical_line_ratio=round(float(horizontal/vertical),3))


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    for label in sys.argv[2:]:
        for offset, x in [(0,341),(12,376)]:
            frame = Image.open(folder / f'{label}{offset}.png')
            print(label, offset, metrics(frame,x,158,48,134))
