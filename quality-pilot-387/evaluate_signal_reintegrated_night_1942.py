"""Approximate nearby-source landmark luminance/presence measures, no calibrated pixel claim.
Four mapped manually located image neighborhoods, raw same-camera prior/after renders.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-reintegrated-context-1941';A=J/'signal-night-heritage-material-1936';P=J/'signal-day-night-source-audit-1689/acquired-lighting-private'
src=np.asarray(Image.open(P/'night-812503328459109.jpg').convert('RGB').resize((800,600)),float)/255
b=np.asarray(Image.open(A/'upperpath-source-candidate.png').convert('RGB'),float)/255;c=np.asarray(Image.open(O/'night-approx-source.png').convert('RGB'),float)/255
assert src.shape==b.shape==c.shape
masks={'historic_turret_neighborhood':[230,235,270,298],'hsbc_dome_body_neighborhood':[310,286,349,362],'customs_clock_neighborhood':[346,280,380,360],'white_magnolia_neighborhood':[668,250,703,335]}
def stats(a,bb):
 x0,y0,x1,y1=bb;q=a[y0:y1,x0:x1]@np.array([.2126,.7152,.0722]);return {'medianLuma':float(np.median(q)),'brightFractionAbove0_16':float((q>.16).mean()),'meanLuma':float(np.mean(q))}
r={'limits':'Approximate source pose with only one withheld landmark, source photo different actual exposure and time. Fixed image neighborhoods are qualitative landmark appearance/presence summaries, NOT independent pixel accuracy. Raw before/after same camera/settings.','landmarks':{k:{'source':stats(src,v),'previous':stats(b,v),'restored':stats(c,v),'bounds':v}for k,v in masks.items()}}
(O/'night-approx-landmark-presence-public.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
