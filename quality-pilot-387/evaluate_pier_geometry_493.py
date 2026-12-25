"""Compare actual projected body hulls against predeclared visible pier
interior masks. This is geometry QA, not an occlusion-exact image metric."""
import cv2,numpy as np,json
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387/lamp-pier-493-actual');a=json.load(open(p/'projected-baseline.json'));b=json.load(open(p/'projected-candidate.json'));res=[]
for key in a:
 m=np.array(Image.open(p/(key+'-fixed-visible-pier-mask.png')))>127
 vals=[]
 for q in (a,b):
  pred=np.zeros(m.shape,'u1')
  for o in q[key]:
   uv=np.array(o['pixelPolygonVertices'],'f4');h=cv2.convexHull(uv);cv2.fillConvexPoly(pred,np.round(h).astype('i4'),1)
  roi=cv2.dilate(m.astype('u1'),np.ones((21,21),'u1'))>0
  vals.append({'visibleMaskRecall':float((pred[m]>0).mean()),'localIoU':float(np.sum((pred>0)&m)/max(1,np.sum(((pred>0)|m)&roi)))})
 res.append({'view':key,'baseline':vals[0],'candidate':vals[1]})
(p/'geometry-evaluation.json').write_text(json.dumps({'views':res,'limits':'Projected actual mesh hull overlap against predeclared visible-pier interior masks. Not a visibility/occlusion-exact segmentation.'},indent=2))
