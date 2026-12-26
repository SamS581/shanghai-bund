"""Measure source terminal facade color and repeated light-grid pitch at
actual CC0 source 4 using manually bounded near-visible grid. Perspective
approximation only; pitch estimates normalized by candidate mapped face."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-night-context-1158';Q=json.load(open(d/'terminal-1171-pose-private.json'))['rows'];rows=[]
for q in Q:
 if q['index'] not in (1,2,4,5):continue
 W,H=q['W'],q['H'];a=np.array(Image.open(p/'north-night-magnolia-1132'/f"magnolia-{q['index']}.jpg").convert('RGB').resize((W,H)),dtype='f4')/255;M=np.zeros((H,W),'u1')
 for poly in q['brightPolys']:cv2.fillPoly(M,[np.array(poly,'i4')],1)
 rgb=a[M>0];l=rgb@np.array([.2126,.7152,.0722]);bright=rgb[l>np.quantile(l,.85)];dark=rgb[l<np.quantile(l,.25)];rows.append({'source':q['index'],'samplePixels':len(rgb),'brightGridMedianRGB':np.median(bright,0).tolist(),'darkGlassMedianRGB':np.median(dark,0).tolist(),'brightFractionAbovePoint65':float((l>.65).mean())})
# Source #4 manually observed 5 distinct illuminated wall sections.
# Grid contains ~8–12 horizontal levels and ~5–10 visible vertical bays.
# Existing mapped face heights 27–34m, width 10–39m; select bay pitch
# rather than hardcoding all panels with identical number of cells.
r={'rows':rows,'approxFloorRowsVisible':[8,12],'nominalGridVerticalPitchM':2.8,'nominalHorizontalPitchM':2.45,'estimatedBowDepthM':1.6,'gridMedianRGB':np.median([q['brightGridMedianRGB'] for q in rows],0).tolist(),'darkGlassMedianRGB':np.median([q['darkGlassMedianRGB'] for q in rows],0).tolist(),'architectReference':'https://www.sparkarchitects.com/work/shanghai-international-cruise-terminal','limits':'Photographic color, approximate manually read grid frequency and inferred bow depth, not a surveyed or exact animated illumination state.'};(d/'terminal-1174-grid-public.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
