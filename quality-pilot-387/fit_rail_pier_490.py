"""Triangulate independently observed rail-pier stone corners from 3 native
training perspectives. Reserve an entire fourth photograph for validation.
Camera transforms/track points are private source geometry, not public output."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387/rail-crops-490');cases={q['label']:q for q in json.load(open(p/'cases-private.json'))}
tracks={
 '86.43-train':[[570,410],[640,405],[574,456],[638,452],[560,400],[630,397]],
 '90.46-train':[[359,430],[444,425],[363,484],[443,475],[354,418],[438,413]],
 '95.45-train':[[57,436],[156,428],[71,488],[169,484],[77,426],[165,418]],
}
held=np.array([[209,441],[302,435],[220,498],[307,490]])
def ray(label,uv):
 q=cases[label];v=np.array([(uv[0]+.5-384)/q['focalPx'],(uv[1]+.5-384)/q['focalPx'],1.])@np.asarray(q['RworldToCamera']);return np.asarray(q['C']),v/np.linalg.norm(v)
def project(label,X):
 q=cases[label];a=(X-np.asarray(q['C']))@np.asarray(q['RworldToCamera']).T;return a[...,:2]/a[...,2:]*q['focalPx']+383.5
def fit(i):
 pairs=[ray(q,t[i]) for q,t in tracks.items()];A=sum(np.eye(3)-np.outer(v,v) for c,v in pairs);b=sum((np.eye(3)-np.outer(v,v))@c for c,v in pairs);return np.linalg.solve(A,b)
xyz=np.array([fit(i) for i in range(6)])
train={q:np.linalg.norm(project(q,xyz)-t,axis=-1).tolist() for q,t in tracks.items()};pred=project('92.93-holdout',xyz[:4]);err=np.linalg.norm(pred-held,axis=-1)
tl,tr,bl,br,backl,backr=xyz
center=(tl+tr+bl+br)/4;direction=(tr+br-tl-bl)/2;direction[1]=0;wide=np.linalg.norm(direction);direction/=wide
normal=np.array([direction[2],0,-direction[0]])
if normal[0]<0:normal=-normal
height=(tl[1]+tr[1]-bl[1]-br[1])/2;depth=np.dot((backl+backr-tl-tr)/2,normal)
body={'frontCenterXZ':[float(center[0]),float(center[2])],'baseY':float((bl[1]+br[1])/2),'heightM':float(height),'widthM':float(wide),'depthM':float(depth),'tangentXZ':direction[[0,2]].tolist(),'outwardXZ':normal[[0,2]].tolist()}
out={'trainResidualPx':train,'heldResidualPx':err.tolist(),'heldMedianPx':float(np.median(err)),'heldProjectedPx':pred.tolist(),'cornersWorldM':xyz.tolist(),'pier':body}
(p/'pier-fit-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
