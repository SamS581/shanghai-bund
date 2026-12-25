"""Actual culprit diagnostic: the fixed longitudinal radiance mesh contains
near foreground lamps and kilometre-scale stretched triangles. Gate using
world-space proximity to captured path, triangle length relative to distance,
and predeclared lamp alpha exclusions in its source atlas. Original retained.
No held-out image colors are used."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import cKDTree
p=Path(__file__).resolve().parent/'north-context-1016'/'legacy-projection-1072';d=p/'cleanup-1086';d.mkdir(exist_ok=True)
D=np.load(p/'north-actual-radiance-mesh-1072-private.npz');W=D['world'];T=D['T'];L=D['loops'];UV=D['uv_UVMap'];A=W[T];route=np.array(json.load(open(Path(__file__).resolve().parent/'physical-walk-envelope-500.json'))['samples']);xz=route[:,[1,0]];dist=cKDTree(xz).query(W[:,[0,2]])[0];edge=np.linalg.norm(A-np.roll(A,-1,axis=1),axis=-1).max(1);mind=dist[T].min(1);med=dist[T].mean(1);near=mind<170.;# exclude projected near fixtures/floating surfaces along the captured shoreline
# A native depth mesh needs local samples, not 100–1000m curtain triangles.
# Keep somewhat generous angular extent to preserve genuinely continuous roofs.
stretch=edge>np.maximum(18.,med*.045);ratio=(dist[T].max(1)+1)/(dist[T].min(1)+1);jump=ratio>1.22;good=~(near|stretch|jump)
# Exact legacy north RGBA texture, alpha only removal around visible foreground
# lamp shades. Values observed in original packed training/source atlas, not
# in reserve photos. No edits to retained RGB.
im=Image.open(p/'0-packed-private.bin').convert('RGBA');I=np.asarray(im).copy();H,WW=I.shape[:2];mask=np.zeros((H,WW),np.uint8)
# Source atlas has four obvious near glowing lamps in the west strip. Include
# broad glow margin but keep surrounding photographed building color intact.
for cx,cy,rx,ry in [(476,630,19,19),(515,629,17,23),(581,627,19,26),(719,624,20,31)]:cv2.ellipse(mask,(cx,cy),(rx,ry),0,0,360,255,-1)
alpha=cv2.GaussianBlur(mask.astype('f4')/255.,(0,0),2.0);I[...,3]=np.uint8(I[...,3]*(1-alpha));Image.fromarray(I,'RGBA').save(d/'north-color-clean-1086-private.png',compress_level=6)
# Actual ray face identities are from the real scene, not assumed rendering.
rays=json.load(open(Path(__file__).resolve().parent/'endpoint-surface-1052'/'actual-render-layer-audit-1072-private.json'));hits=[]
for q in rays:
 if q['object']=='fixed longitudinal city north' and q['faceIndex'] is not None and q['faceIndex']<len(T):
  i=q['faceIndex'];hits.append({'region':q['region'],'faceIndex':i,'kept':bool(good[i]),'near':bool(near[i]),'stretch':bool(stretch[i]),'jump':bool(jump[i]),'minRoutePlanDistanceM':float(mind[i]),'maxTriangleEdgeM':float(edge[i])})
np.savez_compressed(d/'north-clean-1086-private.npz',world=W,T=T[good],uv=UV[L[good]],oldFaceIndices=np.where(good)[0]);report={'originalTriangles':len(T),'retainedTriangles':int(good.sum()),'nearRejected':int(near.sum()),'stretchedRejected':int(stretch.sum()),'depthJumpRejected':int(jump.sum()),'maxOriginalEdgeM':float(edge.max()),'medianOriginalEdgeM':float(np.median(edge)),'medianRetainedEdgeM':float(np.median(edge[good])),'removedAtlasAlphaPixels':int(((np.asarray(im)[...,3]>0)&(I[...,3]<np.asarray(im)[...,3])).sum()),'rayAudit':hits,'limits':'Actual old radiance mesh geometry, route proximity and stretch heuristic; may remove valid surfaces, actual A/B required. Alpha exclusions target observed old source-atlas near lamps, retained RGB unchanged. Candidate is not complete geometry.'};(d/'report-1086-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
