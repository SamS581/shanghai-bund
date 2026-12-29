"""Physical mesh gate after source fit. Reject any inverted face, even when
reserved source contrast improves. Only the first cross-seam bow is prepared.
"""
import json,numpy as np
from scipy.interpolate import PchipInterpolator
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');A=json.loads((R/'original-corridor-middle-continuous-rail-top-fit-private.json').read_text());assert all(q['qualified'] for q in A['bays'])
def area(v):
 a=v[:-1,:-1,:2];b=v[1:,:-1,:2];c=v[1:,1:,:2];d=v[:-1,1:,:2];ab=b-a;ac=c-a;ad=d-a;return ab[...,0]*ac[...,1]-ab[...,1]*ac[...,0]+ac[...,0]*ad[...,1]-ac[...,1]*ad[...,0]
def candidate(q):
 n,w=q['fitStations'],q['fitOffsetM'];f=PchipInterpolator(n,w);out={};geometry={}
 for reg in ('third','fourth'):
  D=json.loads((R/f'original-corridor-{reg}-refined-deck-private.json').read_text());V=np.asarray(D['vertices']).reshape(-1,31,3);r=np.asarray(D['rail']);u=np.asarray(D['shore'])-r;u[:,2]=0;u/=np.linalg.norm(u,axis=-1,keepdims=True);s=np.linspace(D['stationStart'],D['stationEnd'],len(r));off=np.zeros_like(s);ok=(s>n[0])&(s<n[-1]);off[ok]=f(s[ok]);W=V+off[:,None,None]*u[:,None,:]*np.maximum((15-np.arange(31))/15,0)[None,:,None]**2
  assert np.array_equal(W[:,15:],V[:,15:]) and np.array_equal(W[:,:,2],V[:,:,2]);x,y=area(V),area(W);rat=y/x
  out[reg]=dict(station=s.tolist(),offsetM=off.tolist(),outward=u.tolist(),minSignedAreaRatio=float(rat.min()),invertedFaces=int(np.sum(rat<=0)),minimumCenterToShoreWidthM=float(np.linalg.norm(W[:,0,:2]-W[:,15,:2],axis=1).min()),affectedSections=int(ok.sum()))
  geometry[reg]=(V,W)
 P,Q=geometry['third'],geometry['fourth'];old=float(np.max(np.linalg.norm(P[0][-1]-Q[0][0],axis=-1)));new=float(np.max(np.linalg.norm(P[1][-1]-Q[1][0],axis=-1)))
 return dict(label=q['label'],regions=out,seamPriorM=old,seamCandidateM=new,qualified=all(x['invertedFaces']==0 and x['minSignedAreaRatio']>.25 and x['minimumCenterToShoreWidthM']>5 for x in out.values()) and new<.05)
results=[candidate(q) for q in A['bays']];assert results[0]['qualified'] and not results[1]['qualified']
(R/'original-corridor-middle-continuous-rail-geometry-prep-private.json').write_text(json.dumps(dict(selected=results[0],rejected=results[1],limits='One source-qualified cross-seam bay physically safe. The second source-qualified bow is rejected for existing mesh face inversion and is not rendered.'),indent=2))
print([(q['label'],q['qualified'],q['seamCandidateM'],[(r,z['minSignedAreaRatio'],z['invertedFaces'])for r,z in q['regions'].items()])for q in results])
