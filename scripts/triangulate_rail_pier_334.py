"""Three independent static training-photo views of one actual lamp pier.
Hand identified corners of the same solid stone face; metric geometry from
calibrated camera rays. Third-view leave-one-out is a measurement check,
not a whole-photo held-out appearance comparison."""
import json,itertools
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
root=Path('near-rail-pier2-334');out=Path('near-rail-pier-measurement-334');out.mkdir(exist_ok=True)
views=json.load(open(root/'views.json'))
# Outermost edges of the visible front stone panel, lamp mount center, rail bend.
obs={
 'frontTopLeft':[(3,947,402),(4,711,429),(5,333,523)],
 'frontTopRight':[(3,1072,378),(4,846,404),(5,533,482)],
 'frontBottomLeft':[(3,932,486),(4,707,521),(5,362,625)],
 'frontBottomRight':[(3,1044,461),(4,829,494),(5,541,586)],
 'lampMount':[(3,1005,377),(4,772,401),(5,437,484)],
 'railBendTop':[(3,1112,355),(4,923,390),(5,647,466)],
}
def ray(o):
 i,u,v=o;q=views[i];fx,fy,cx,cy=q['intrinsics'];R=np.array(q['rotationWorldToCamera']);d=R.T@np.array([(u-cx)/fx,(v-cy)/fy,1]);return np.array(q['cameraWorldM']),d/np.linalg.norm(d)
def fit(oo):
 A=np.zeros((3,3));b=np.zeros(3)
 for o in oo:
  c,d=ray(o);M=np.eye(3)-np.outer(d,d);A+=M;b+=M@c
 return np.linalg.solve(A,b)
def project(p,i):
 q=views[i];x,y,z=np.array(q['rotationWorldToCamera'])@(p-np.array(q['cameraWorldM']));fx,fy,cx,cy=q['intrinsics'];return np.array([x/z*fx+cx,y/z*fy+cy])
results={}
for k,oo in obs.items():
 P=fit(oo);errs=[float(np.linalg.norm(project(P,o[0])-o[1:])) for o in oo];loo=[float(np.linalg.norm(project(fit([x for j,x in enumerate(oo) if j!=i]),o[0])-o[1:])) for i,o in enumerate(oo)];results[k]={'positionM':P.tolist(),'reprojectionPixels':errs,'leaveOneViewOutPixels':loo};print(k,np.round(P,3),np.round(errs,2),np.round(loo,2))
a=lambda k:np.array(results[k]['positionM'])
dims={'widthTopM':float(np.linalg.norm(a('frontTopLeft')-a('frontTopRight'))),'widthBottomM':float(np.linalg.norm(a('frontBottomLeft')-a('frontBottomRight'))),'heightLeftM':float(np.linalg.norm(a('frontTopLeft')-a('frontBottomLeft'))),'heightRightM':float(np.linalg.norm(a('frontTopRight')-a('frontBottomRight')))}
report={'features':results,'dimensions':dims,'limits':'All three views are public Mapillary training poses; hand-labelled approximate visible corners. LOO errors quantify projection consistency, not surveyed accuracy. Do not select geometry until independent whole-photo check.'}
(out/'report.json').write_text(json.dumps(report,indent=2));print(dims)
grid=Image.new('RGB',(1500,310),'#222222');colors=['#66eaff','#ff8866','#aaff77','#ffbeee','#ffff33','#ff6666']
for j,i in enumerate([3,4,5]):
 im=Image.open(root/f'rail-{i}.jpg');D=ImageDraw.Draw(im)
 for (k,oo),col in zip(obs.items(),colors):
  o=next(o for o in oo if o[0]==i);u,v=o[1:];x,y=project(a(k),i);D.ellipse((u-6,v-6,u+6,v+6),outline=col,width=3);D.line((x-9,y,x+9,y),fill=col,width=2);D.line((x,y-9,x,y+9),fill=col,width=2)
 grid.paste(im.resize((500,304),Image.Resampling.LANCZOS),(j*500,6))
grid.save(out/'triangulated-pier.jpg',quality=93)
