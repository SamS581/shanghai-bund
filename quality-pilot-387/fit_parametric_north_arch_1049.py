"""Fit physically coherent extruded arch crown to frozen training silhouettes.
Optimize calibrated shape, not an independently warped panorama. No reserve views
used in optimization; backside and material remain inferred."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.optimize import differential_evolution
from scipy.spatial import ConvexHull
p=Path(__file__).resolve().parent/'north-context-1016'
Q={q['name']:q for q in json.load(open(p/'views-1016-private.json'))}
R=json.load(open(p/'arch-hull-1028-public.json'));polys=R['trainingPolygons'];keys=list(polys)
# Evaluate all masks at original pixel resolution but within fixed local crops.
M={}
for k,xy in polys.items():
 a=np.array(xy);lo=a.min(0)-80;hi=a.max(0)+80;shape=hi-lo+1
 im=Image.new('L',tuple(shape));ImageDraw.Draw(im).polygon([tuple(q) for q in a-lo],fill=1)
 M[k]=(lo,np.asarray(im)>0)
T=np.linspace(-np.pi/2,np.pi/2,23)
def mesh(s):
 x,z,y,w,h,dep,yaw,shape=s
 theta=np.deg2rad(yaw);u=np.array([np.cos(theta),0,np.sin(theta)]);v=np.array([-np.sin(theta),0,np.cos(theta)])
 U=(w/2)*np.sin(T);Y=h*np.cos(T)**shape
 P=np.array([x,y,z])+U[:,None]*u+Y[:,None]*[0,1,0]
 return np.concatenate([P-dep/2*v,P+dep/2*v])
def silhouette(P,q):
 a=(P-q['C'])@np.asarray(q['R']).T;uv=a[:,:2]/a[:,2:]*q['F']+np.asarray(q['shape'][::-1])/2
 return uv[ConvexHull(uv).vertices]
def score(s,details=False):
 P=mesh(s);rows=[]
 for k in keys:
  lo,m=M[k];uv=silhouette(P,Q[k])-lo
  im=Image.new('L',(m.shape[1],m.shape[0]));ImageDraw.Draw(im).polygon([tuple(q) for q in uv],fill=1);b=np.asarray(im)>0
  inter=(b&m).sum();iou=inter/max(1,(b|m).sum());fp=(b&~m).sum()/max(1,b.sum());rows.append((k,float(iou),float(fp)))
 # measured stereo target is conservative central support, not exact extent
 mean=np.mean([r[1] for r in rows]);false=np.mean([r[2] for r in rows])
 val=mean-.50*false
 return (val,rows) if details else -val
b=[(75,130),(-785,-700),(84,108),(25,75),(12,45),(2,58),(-180,180),(.45,2.2)]
res=differential_evolution(score,b,popsize=9,maxiter=85,polish=False,seed=1049,tol=.002,workers=1,updating='immediate');P=mesh(res.x);sc,rows=score(res.x,True)
hull=ConvexHull(P);center=P.mean(0);F=[]
for f in hull.simplices:
 a,b,c=P[f];F.append(f.tolist() if np.dot(np.cross(b-a,c-a),a-center)>0 else f[[0,2,1]].tolist())
report={'parameters':dict(zip(['centerX','centerZ','baseY','width','archHeight','depth','yawDegrees','archProfileExponent'],res.x.tolist())),'trainingMeanIoU':float(np.mean([r[1] for r in rows])),'trainingMeanFalseCoverage':float(np.mean([r[2] for r in rows])),'rows':[dict(zip(['case','IoU','falseCoverageFraction'],r)) for r in rows],'boundsM':[P.min(0).tolist(),P.max(0).tolist()],'vertices':len(P),'triangles':len(F),'limits':'Frozen manually selected training crown silhouette only. Extruded arch backside and depth inferred; independent holdout verification pending. No scene changes.'}
(p/'parametric-arch-1049-public.json').write_text(json.dumps(report,indent=2));(p/'parametric-arch-1049-geometry-private.json').write_text(json.dumps({'V':P.tolist(),'F':F}));print(report,flush=True)
grid=Image.new('RGB',(900*2,640*4),'#222')
for i,k in enumerate(keys):
 im=Image.open(p/(k+'-private.png')).convert('RGB');d=ImageDraw.Draw(im);a=polys[k];d.line(a+[a[0]],fill='yellow',width=2);u=silhouette(P,Q[k]);d.line([tuple(x) for x in np.vstack((u,u[0]))],fill='cyan',width=2);d.text((4,4),k+' source yellow / fitted arch cyan',fill='white',stroke_width=1,stroke_fill='black');grid.paste(im,(i%2*900,i//2*640))
grid.save(p/'parametric-arch-1049-proof-private.jpg',quality=93)
