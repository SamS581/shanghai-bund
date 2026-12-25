"""Independent whole-panorama landmark coordinates, never used in fit.
Previous points estimated from existing mesh part bounds/centers; report
approximate old projection comparators explicitly."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'west-landmarks-holdout-483';A=json.load(open(p/'west-landmarks-483-fit.json'));rows=json.load(open(d/'cases.json'))
old={'customsFrontClockCenter':[-51.6,56.3,118.5],'customsFlagpoleBase':[-57.32,70.2,119.74],'hsbcLanternBase':[-51.53,46.6,191.98]}
marks={'customs-0':{'customsFrontClockCenter':[267.5,237.5],'customsFlagpoleBase':[268,199.5]},'customs-1':{'customsFrontClockCenter':[288,246.5],'customsFlagpoleBase':[280,210]},'hsbc-0':{'hsbcLanternBase':[308.5,184.5]},'hsbc-1':{'hsbcLanternBase':[316.5,205.5]}}
out=[];g=Image.new('RGB',(1024,1080),(25,27,32));dr=ImageDraw.Draw(g)
for i,q in enumerate(rows):
 k=q['key'];im=Image.open(d/(k+'-ref.png')).convert('RGB');draw=ImageDraw.Draw(im);C=np.asarray(q['cameraWorldM']);R=np.asarray(q['rotationWorldToCamera']);fx,fy,cx,cy=np.asarray(q['intrinsicsNormalized'])*512
 def proj(P):
  v=R@(np.array(P)-C);return np.array([fx*v[0]/v[2]+cx,fy*v[1]/v[2]+cy])
 for point,uv in marks[k].items():
  a=proj(old[point]);b=proj(A[point]['worldM']);e0=float(np.linalg.norm(a-uv));e1=float(np.linalg.norm(b-uv));out.append({'case':k,'feature':point,'referenceXY':uv,'oldApproxProjectionXY':a.tolist(),'fitProjectionXY':b.tolist(),'oldApproxResidualPx':e0,'fitResidualPx':e1})
  for v,col in [(a,'#ff5050'),(b,'#4dff79')]:
   x,y=v;draw.ellipse((x-5,y-5,x+5,y+5),outline=col,width=2)
  x,y=uv;draw.line((x-4,y,x+4,y),fill='white',width=2);draw.line((x,y-4,x,y+4),fill='white',width=2)
 X=i%2*512;Y=i//2*540;dr.text((X+8,Y+6),k+' | red prior approx, green fitted, white actual',fill='white');g.paste(im,(X,Y+28))
g.save(d/'independent-landmark-overlay-private.jpg',quality=92);rep={'holdoutViews':len(rows),'independentLandmarks':len(out),'medianPriorApproxErrorPx':float(np.median([r['oldApproxResidualPx'] for r in out])),'medianFitErrorPx':float(np.median([r['fitResidualPx'] for r in out])),'results':out,'limits':'Manual approximate reserved image annotations and old mesh coordinate estimate. Actual rendering test still required.'};(d/'landmark-validation.json').write_text(json.dumps(rep,indent=2));print(rep)
