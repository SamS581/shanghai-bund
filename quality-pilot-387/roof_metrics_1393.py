"""Fit visible roof fall in the two fixed sector views. Fail on missing edges."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

for offset, left in [(0,332),(12,368)]:
    slopes = []
    for variant in ['glass','roof']:
        path = Path(sys.argv[1]) / f'{variant}{offset}.png'
        pixels = np.array(Image.open(path))[:170,left:left+67,:3]
        mask = pixels.mean(2)<180
        assert mask.any(0).all()
        y = mask.argmax(0)
        slope, intercept = np.polyfit(np.arange(len(y)), y, 1)
        error = abs(y-(slope*np.arange(len(y))+intercept))
        print(variant,offset,'fall/run',round(slope,3),'max residual',round(error.max(),2))
        assert error.max() < 3
        slopes.append(slope)
    # Separate frame, visually measured crest-to-join drop and horizontal run.
    reference = 78/98
    assert abs(slopes[1]-reference)<.1 and abs(slopes[1]-reference)<abs(slopes[0]-reference)
