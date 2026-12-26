"""Diagnostic comparison of fixed camera crop render candidates to whole held-out photos.
Central-body regions were manually chosen after viewing the render so are descriptive only.
No photometric calibration, no pixel or identity export."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';old=J/'signal-bund-structure-render-1723';new=J/'signal-bund-frame-render-1734';source=J/'signal-tower-daylight-candidate-1709/geometry-recovery-private';rows=[]
for i,b in [(2,(160,265,290,435)),(3,(70,235,195,385))]:
 a=np.asarray(Image.open(source/f'reserve-{i}-private.jpg').convert('RGB').crop(b),dtype=float)/255
 xy=[(54,34),(92,38),(91,116),(55,125),(40,112)] if i==2 else [(38,37),(77,40),(82,84),(47,85)]
 m=Image.new('L',(a.shape[1],a.shape[0]));ImageDraw.Draw(m).polygon(xy,fill=1);m=np.asarray(m)>0
 r={'reserve':i,'pixels':int(m.sum()),'variants':{}}
 for label,f in [('old-native',old/f'reserve{i}-old-native.png'),('1723-new-physical',old/f'reserve{i}-new-physical.png'),('1734-pane-collar',new/f'reserve{i}-pane-collar.png')]:
  c=np.asarray(Image.open(f).convert('RGB'),dtype=float)/255;d=np.abs(c-a)
  r['variants'][label]={'cropMAE':float(d.mean()),'descriptiveBodyMAE':float(d[m].mean()),'medianBodyRGB':np.median(c[m],0).tolist()}
 rows.append(r)
report={'limits':'Independent whole photo poses reserved, fixed full crop (same previous render camera). Central-body mask is post-hoc visual diagnostic, not independent metric selection. Raw RGB, no photometric calibration.','selection':'Not selected: larger aperture groups and dark overhang remain significantly inaccurate despite better whole-crop error. Body region mixed vs existing. Earlier selected scene unchanged.','rows':rows}
(new/'bund-frame-eval-public.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
