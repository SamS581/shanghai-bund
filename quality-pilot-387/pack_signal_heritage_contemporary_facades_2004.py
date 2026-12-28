"""Pack exact photograph with geometry-verified bounded alpha masks."""
from pathlib import Path
from PIL import Image,ImageFilter
import numpy as np
P=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/heritage-night-public-references');src=Image.open(P/'bund-2026-dvtor8303.jpg').convert('RGB');masks=np.load(P/'heritage-2026-facades-masks-private.npz')
for key,visible in masks.items():
 a=Image.fromarray(visible).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(.9));a=a.resize(src.size,Image.Resampling.BILINEAR);rgba=src.copy();rgba.putalpha(a);rgba.save(P/f'heritage-2026-{key}-facade-appearance.png')
