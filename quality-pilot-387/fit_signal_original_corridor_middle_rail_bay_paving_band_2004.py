"""Fit dark transverse stone bands from native training views on physical deck.
Only manually visible static edges, no projected crowd/lighting shadows.
Each source row stays distinct; independent reserved-photo evaluation follows.
"""
import json,numpy as np
from scipy.spatial import cKDTree
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
D=json.loads((R/'original-corridor-fourth-refined-deck-private.json').read_text());C={q['row']:q for q in json.loads((R/'original-corridor-middle-rail-bay-train-cameras-private.json').read_text())}
M=json.loads((R/'original-corridor-middle-rail-bay-paving-band-train-marks-private.json').read_text());V=np.asarray(D['vertices']).reshape(-1,31,3);center=V[:,15];S=np.linspace(D['stationStart'],D['stationEnd'],len(center));g=np.arange(S[0],S[-1],.025);J=np.stack([np.interp(g,S,center[:,i])for i in range(3)],-1);t=cKDTree(J[:,:2]);B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
def world(c,pts):
 O=np.asarray(c['cameraLocalM'])@B.T;r=np.c_[(pts-np.asarray(c['principal']))/c['focalPx'],np.ones(len(pts))]@np.asarray(c['cameraFrame'])@B.T;r/=np.linalg.norm(r,axis=1,keepdims=True)
 h=np.full(len(r),np.median(J[:,2]))
 for i in range(7):
  l=(h-O[2])/r[:,2];p=O+l[:,None]*r;_,ix=t.query(p[:,:2]);h=J[ix,2]
 assert np.all(l>0) and np.all(l<30)
 return p,g[ix]
samples=[]
for key,lines in M.items():
 c=C[int(key)];assert c['part']=='train';edges=[]
 for line in lines:
  a,b=np.array(line[0])*2,np.array(line[-1])*2;pts=a[None]+np.linspace(0,1,20)[:,None]*(b-a)[None];w,s=world(c,pts);edges.append(dict(world=w.tolist(),station=s.tolist(),pixels=pts.tolist()))
 edges.sort(key=lambda e:float(np.median(e['station'])));samples.append(dict(row=int(key),edges=edges))
 print(key,[(float(np.median(e['station'])),float(np.ptp(e['station'])))for e in edges])
# Independent edge lines are estimated by a common unit normal perpendicular to
# the 3D ground-band direction. Cross-camera offsets establish width and location.
points=[np.array([p for q in samples for p in q['edges'][i]['world']])[:,:2] for i in range(2)]
norm=[];forwards=[]
for p in points:
 a=p-p.mean(0);_,_,v=np.linalg.svd(a,full_matrices=False);norm.append(v[-1]);forwards.append(v[0])
if np.dot(*norm)<0:norm[1]*=-1
n=np.mean(norm,axis=0);n/=np.linalg.norm(n);offsets=np.array([np.median(p@n)for p in points]);width=float(abs(np.diff(offsets)[0]))
# Residuals per source row are reported, no holdout input.
rowstats=[]
for q in samples:
 rowstats.append(dict(row=q['row'],edgeMedianResidualM=[float(np.median(abs(np.asarray(e['world'])[:,:2]@n-offsets[i])))for i,e in enumerate(q['edges'])]))
rec=dict(sampledSourceRows=len(samples),sampledEdges=len(samples)*2,sourceTrainingOnly=True,normal=n.tolist(),edgeOffsets=offsets.tolist(),widthM=width,rowResiduals=rowstats,medianResidualM=float(np.median([a for q in rowstats for a in q['edgeMedianResidualM']])),trainingSamples=samples,limits='Locally observed cross-deck dark stone band; only source training marks, no held-out fit, no geometry/light change.')
# Fixed fit, independently marked reserved source edges; no revision.
Q=json.loads((R/'original-corridor-middle-rail-bay-holdout-cameras-private.json').read_text());H=json.loads((R/'original-corridor-middle-rail-bay-paving-band-holdout-marks-private.json').read_text());hold=[]
for k,lines in H.items():
 c=next(q for q in Q if q['row']==int(k));assert c['part']=='holdout';edges=[]
 for a,b in lines:
  a,b=np.array(a)*2,np.array(b)*2;pts=a[None]+np.linspace(0,1,24)[:,None]*(b-a)[None];w,st=world(c,pts);edges.append((float(np.median(st)),w))
 edges.sort(key=lambda v:v[0]);hold.append(dict(row=int(k),medianEdgeDistanceM=[float(np.median(abs(w[:,:2]@n-offsets[i])))for i,(z,w) in enumerate(edges)],independentSamples=sum(len(w)for _,w in edges)))
rec['reservedEvaluation']=hold;print('reserved',hold)
(R/'original-corridor-middle-rail-bay-paving-band-fit-private.json').write_text(json.dumps(rec,indent=2));print(width,rowstats)
