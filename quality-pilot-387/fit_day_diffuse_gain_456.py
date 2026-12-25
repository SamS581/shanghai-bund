"""Fit a local training-only color gain in linear diffuse space using actual
physical render and corroborated photographic atlas. No holdout used."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387/day-ground-calibration-456')
a=np.asarray(Image.open('day-plaza-data-304/day-coherent-tint-305/day-plaza-corroborated.png').convert('RGBA'),np.float32)/255
b=np.asarray(Image.open(p/'baseline-training-ortho.png').convert('RGB'),np.float32)/255
assert a.shape[:2]==b.shape[:2]
def lin(c):return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
x=lin(a[...,:3]);y=lin(b);mask=(a[...,3]>.98)&(a[...,:3].mean(2)>.18)&(a[...,:3].mean(2)<.85)&(b.mean(2)>.12)&(b.mean(2)<.9)&((b.max(2)-b.min(2))<.3)
assert mask.sum()>1000
# Compare median sample colors rather than misalign individual joints.
medx=np.median(x[mask],axis=0)
medy=np.median(y[mask],axis=0);gain=np.clip(medx/np.maximum(medy,.01),.55,1.65)
R={'trainingSamples':int(mask.sum()),'medianActualLinearRGB':medx.tolist(),'medianPhysicalLinearRGB':medy.tolist(),'boundedDiffuseGain':gain.tolist(),'initialTrainingMaskedMAE':float(abs(a[...,:3]-b)[mask].mean()),'limits':'Train-only plausible material gain from one measured plaza; compare independent views before broader use. Atlas alignment has uncertainty and lighting varies.'}
(p/'fit-report.json').write_text(json.dumps(R,indent=2));print(R)
