"""Separate mesh UID raster, depth in metric units, and confidence from
distance to mesh-ID boundary. Same source mask and actual prior geometry."""
from pathlib import Path
import numpy as np,cv2,json
from PIL import Image
p=Path('quality-pilot-387/customs-cc0-night-1165/architecture-1195');m=json.load(open(p.parent/'architecture-1176/manifest.json'));q=np.load(p/'visibility-1195-private.npz');D=q['distance'];I=q['objectId'];G=q['group'];H,W=D.shape
depth=np.uint16(np.rint(np.clip(D/3500,0,1)*65535));zero=np.zeros_like(depth,'u1');fn=p/'visibility-depth-1195.png';Image.fromarray(np.stack([np.uint8(depth>>8),np.uint8(depth&255),zero],-1)).save(fn)
# exclude near adjacent projected mesh boundaries, where a tenth degree of
# registration error can place stone across trim or unrelated surfaces.
boundary=np.zeros_like(I,bool);boundary[1:]|=I[1:]!=I[:-1];boundary[:-1]|=I[:-1]!=I[1:];boundary[:,1:]|=I[:,1:]!=I[:,:-1];boundary[:,:-1]|=I[:,:-1]!=I[:,1:]
dist=cv2.distanceTransform((~boundary).astype('u1'),cv2.DIST_L2,5);confidence=np.clip((dist-.25)/2.75,0,1);rows=[]
vis=json.load(open(p/'visibility-1195-private.json'));names=vis['objectNames'];assert len(set(x['meshUID'] for x in names.values()))==len(names)
for j,s in enumerate(m['sources'],1):
 ids=np.where(G==j,I,0).astype('u2');conf=np.uint8(np.rint(np.where(G==j,confidence,0)*255));fi=p/f"{s['key']}-id-1195.png";Image.fromarray(np.stack([np.uint8(ids>>8),np.uint8(ids&255),conf],-1)).save(fi)
 a=np.array(Image.open(s['sourceFile']).convert('RGBA').resize((W,H),Image.Resampling.BILINEAR));eligible=a[...,3]>192;good=eligible&(ids>0)&(D<3500);strong=good&(confidence>=.9);s.update(visibilityTexture=str(fn),idTexture=str(fi),visibilityResolution=[W,H],actualSourceAlphaAndModeledVisibilityPixels=int(good.sum()),strongInteriorPixels=int(strong.sum()));rows.append({'key':s['key'],'sourceMaskPixels':int(eligible.sum()),'uniqueVisibilityPixels':int(good.sum()),'strongInteriorPixels':int(strong.sum()),'uniqueVisibleMeshCount':int(len(np.unique(ids[good]))),'strongInteriorCoverage':float(strong.sum()/max(1,eligible.sum()))})
(p/'manifest.json').write_text(json.dumps(m,indent=2));(p/'visibility-1195-public.json').write_text(json.dumps({'rows':rows,'assignedUniqueMeshUIDs':len(names),'distinctLegacyPassIDs':len(set(x['legacyPassIndex'] for x in names.values())),'limits':'Exact authored geometry, individual mesh identity and interior boundary confidence. Source camera calibration and true architectural mesh accuracy remain limited.'},indent=2));print(rows)
