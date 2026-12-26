"""Actual ray checks only within isolated 118F candidate mesh; detects whether
physical windows, rails or floor obscure corrected roof targets."""
import numpy as np,json
from pathlib import Path
D=Path(__file__).resolve().parent
r=json.load(open(D/'mapped-tower-footprints-public.json'))
h=np.load(D.parent/'shanghai-118f-single-skin-candidate'/'shanghai-118f-single-skin-mesh.npz')
T=h['vertices'][h['triangles']].astype(float);M=h['material_ids'];A=T[:,0];E1=T[:,1]-A;E2=T[:,2]-A
def first(p,d,ignore=False):
 d=d/np.linalg.norm(d);g=np.cross(d,E2);a=np.einsum('ij,ij->i',E1,g)
 with np.errstate(divide='ignore',invalid='ignore'):
  s=p-A;u=np.einsum('ij,ij->i',s,g)/a;q=np.cross(s,E1);w=np.einsum('ij,j->i',q,d)/a;t=np.einsum('ij,ij->i',E2,q)/a
  ok=(np.abs(a)>1e-9)&(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)&(t>1e-5)&np.isfinite(t)
 if ignore:ok &= M!=4
 if not ok.any():return None
 t[~ok]=np.inf;i=np.argmin(t);return {'material':int(M[i]),'distanceM':float(t[i])}
tar={'jinTip':[1452.67348836,417.07,272.56531088],'jinHighestTerrace':[1452.67348836,365.6,272.56531088],'swfcCrest':[1609.15475566,488.57,347.67330285],'swfc97Bridge':[1609.15475566,435.57,347.67330285]}
a=[]
for c in r['cameraCandidates']:
 p=np.array(c['cameraWorldXYZ']);d=[]
 for n,target in tar.items():
  v=np.array(target)-p;hi=first(p,v);ig=first(p,v,True);d.append({'target':n,'firstHit':hi,'firstHitIgnoringTransmission':ig,'clearOfOpaqueCandidate':ig is None})
 a.append({'name':c['name'],'cameraWorldXYZ':p.tolist(),'rays':d})
(D/'roof-view-camera-audit-public.json').write_text(json.dumps({'candidateViews':a,'limits':'Isolated 118F physical mesh only; actual view occlusion by old host/city geometry or optical transmission not tested.'},indent=2))
print(json.dumps(a,indent=2))
