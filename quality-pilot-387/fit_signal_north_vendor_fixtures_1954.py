"""Find recurring non-identifying promenade fixtures in training photos.
Blue service cart and magenta shade look stationary across several capture stations.
Manual approximate visual anchors, no brand or personal identity reconstruction."""
import numpy as np,json
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-vendor-fixtures-1954';O.mkdir(exist_ok=True);D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')
f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
# row: upper center, approximate supporting lower axis. The cart roof and canopy
# tip are visual landmarks; lower edges may be occluded by pedestrians.
obs={'blueCartRoof':{56:[155,355.5],59:[204,338.5],62:[257.5,329.5],65:[314,325.5],68:[304,330]},'blueCartLower':{56:[155,390],59:[204,363],62:[257.5,348],65:[314,339],68:[304,340]},'magentaCanopyPeak':{56:[380,347],59:[338,328],62:[364,317],65:[395,320],68:[373,324]},'magentaCanopyLower':{56:[385,421],59:[340,363],62:[370,345],65:[401,339],68:[378,338]}}
def ray(p):
 a,b=p;v=f+(a-419.5)*r/432-(b-299.5)*u/432;return v/np.linalg.norm(v)
def fit(ro):
 A=[];B=[]
 for i,p in ro.items():
  v=ray(p);M=np.eye(3)-np.outer(v,v);A.append(M);B.append(M@D['C'][i])
 return np.linalg.lstsq(np.concatenate(A),np.concatenate(B),rcond=None)[0]
def project(p,i):
 v=p-D['C'][i];z=v@f;return np.array([419.5+432*(v@r)/z,299.5-432*(v@u)/z])
out={}
for name,ro in obs.items():
 p=fit(ro);e=[float(np.linalg.norm(project(p,i)-xy)) for i,xy in ro.items()];cv=[float(np.linalg.norm(project(fit({j:v for j,v in ro.items() if i!=j}),i)-xy)) for i,xy in ro.items()]
 out[name]={'worldXYZ':p.tolist(),'trainResidualPx':e,'leaveOneStationOutPx':cv,'medianPx':float(np.median(e)),'cvMedianPx':float(np.median(cv))}
r={'limits':'Visual training-only manual anchor picks. Fixtures may have moved and may be occluded; reject inconsistent triangulations, test actual ground contact and holdout appearance. No source identity or branded imagery.','observations':obs,'fits':out}
(O/'vendor-landmark-fit-public.json').write_text(json.dumps(r,indent=2));print(json.dumps(out,indent=2))
