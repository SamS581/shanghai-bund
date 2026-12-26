from pathlib import Path
import sys
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O.parent/'signal-plaza-paving-bands-candidate'))
from sweep_surface import *
O=Path(__file__).resolve().parent
prow=json.load(open(J/'signal-flower-planter-candidate/signal-flower-row-geometry-v1-public.json'))['moduleRows'];a=np.array(prow[0]['shellCenterXZ']);d=unit(np.array(prow[7]['shellCenterXZ'])-a);n=np.array([-d[1],d[0]])
fit=json.load(open(O/'drive-fit-public.json'));off,ang,Y0,sl,cs,edge=fit['paramsCenterOffset_AngleRelativeToNearRow_RoadYAtS0_SlopeAlong_SlopeAcross_FarCurbOffset']
dd=d*np.cos(ang)+n*np.sin(ang);nn=-d*np.sin(ang)+n*np.cos(ang)
def pos(st):
 xy=a+st[...,0,None]*dd+st[...,1,None]*nn
 return np.stack([xy[...,0],Y0+sl*st[...,0]+cs*(st[...,1]-off),xy[...,1]],-1)
# strict bounded interior alongside observed planter modules, exclude nearer planter plinth footprint and farther curb.
lo=np.array([1.,1.4]);hi=np.array([8.,8.1]);pix=.025;wh=np.ceil((hi-lo)/pix).astype(int);step=(hi-lo)/wh
s=lo[0]+(np.arange(wh[0])+.5)*step[0];t=lo[1]+(np.arange(wh[1])+.5)*step[1];S,T=np.meshgrid(s,t);st=np.stack([S,T],-1);q=pos(st)
gA=[55,57,59,61];gB=[56,60,62,64];holds=[58,63,65]
D={}
for i in sorted(gA+gB+holds):
 im,mask=cam_image(i,native=True)
 D[i]=sample(q,i,im,mask)
 print(i,np.isfinite(D[i][...,0]).sum(),flush=True)
rgb,ok,err,ca,cb=combine(np.array([D[i]for i in gA]),np.array([D[i]for i in gB]))
sat=rgb.max(-1)-rgb.min(-1);lum=rgb.mean(-1);ok&=(sat<.18)&(lum>.10)&(lum<.85)
# No invented center marks; white dash color remains only where corroborated, and verify measured source-line locations.
rgba=np.concatenate([np.uint8(np.clip(rgb*255,0,255)),ok[...,None].astype(np.uint8)*255],-1)
Image.fromarray(rgba).save(O/'drive-observed-dusk-private.png')
valid=[]
for i in holds:
 m=ok&np.isfinite(D[i][...,0])
 if m.any():valid.append({'camera':i,'texels':int(m.sum()),'MAE':float(np.mean(abs(D[i]-rgb)[m]))})
# Physically opaque asphalt mesh interior only. Lane paint not physically authored unless independently supported.
stq=np.array([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]]);V=pos(stq);F=np.array([[0,1,2],[0,2,3]],int)
if np.cross(V[1]-V[0],V[2]-V[0])[1]<0:F=F[:,::-1]
uv=(stq-lo)/(hi-lo);uv[:,1]=1-uv[:,1];UV=uv[F];M=np.zeros(2,np.int16)
np.savez_compressed(O/'service-drive-geometry-v1-private.npz',V=V.astype('f4'),F=F.astype('i4'),UV=UV.astype('f4'),M=M,ST=stq.astype('f4'))
# Check point-to-polygon proximity of all 8 planters and known tower mapped footprint.
def segmin(p,poly):
 d=np.roll(poly,-1,axis=0)-poly;r=p-poly;t=np.clip((r*d).sum(-1)/np.maximum((d*d).sum(-1),1e-9),0,1);return np.linalg.norm(r-t[:,None]*d,axis=1).min()
foot=V[:,[0,2]];tp=json.load(open(next((J/'gutzlaff-signal-physical-candidate').glob('*public.json'))))['mapFootprintXZ'];tp=np.array(tp)
# Exact segment crossing and containment using scipy convex hull inequalities.
from scipy.spatial import ConvexHull
def inside(points,poly):
 eq=ConvexHull(poly).equations;return np.all(points@eq[:,:2].T+eq[:,2]<=1e-8,axis=1)
def cross(a,b,c,d):
 def ori(p,q,r):return np.linalg.det(np.array([q-p,r-p]))
 return ori(a,b,c)*ori(a,b,d)<0 and ori(c,d,a)*ori(c,d,b)<0
def overlap(A,B):
 return inside(A,B).any()or inside(B,A).any()or any(cross(p,q,r,s)for p,q in zip(A,np.roll(A,-1,axis=0))for r,s in zip(B,np.roll(B,-1,axis=0)))
assert not overlap(foot,tp),'road overlaps Signal Tower mapped footprint'
# Main new paving band rectangles in shared ST frame; no geometry overlap.
prev=json.load(open(J/'signal-plaza-paving-bands-candidate/continuous-plaza-geometry-v1-public.json'));oo=np.array(prev['originXZ']);u=np.array(prev['directionS_XZ']);v=np.array(prev['directionT_XZ'])
over=[]
for r0 in prev['candidateRectanglesST']:
 a1,b1,c1,d1=r0['bounds'];poly=np.array([oo+s*u+t*v for s,t in [(a1,c1),(b1,c1),(b1,d1),(a1,d1)]])
 if overlap(foot,poly):over.append(r0['bounds'])
assert not over,'road intersects plaza'
pcs=[]
for p in prow:
 c=np.array(p['shellCenterXZ']);dist=float(segmin(c,foot));pcs.append({'i':p['i'],'centerDistanceM':dist,'centerInside':bool(inside(c[None],foot)[0])})
assert not any(z['centerInside']for z in pcs)
rgbmed=np.median(rgb[ok],axis=0).tolist()if ok.any()else None
meta={'name':'Bounded actual service-drive asphalt interior adjacent to Signal Tower, no route','format':'V=(X,Y,Z) local; Blender=(X,-Z,Y); F triangles; material M; UV corner; ST per-vertex meters in road axes.','materials':[{'name':'rough asphalt surface physical fallback','rgb':[.16,.175,.174],'roughness':.9,'observedAtlas':'drive-observed-dusk-private.png','observedDuskMedianSRGB':rgbmed,'atlasAlphaMeaning':'alpha0 opaque physically shaded fallback; no unsupported line paint'}],'boundsRoadST':[lo.tolist(),hi.tolist()],'originXZ':a.tolist(),'directionS_XZ':dd.tolist(),'directionT_XZ':nn.tolist(),'footprintXZ':foot.tolist(),'meshAreaM2':float((hi-lo).prod()),'textureSupportedM2':float(ok.sum()*np.prod(step)),'sourceMedianCrossGroupError':float(np.median(err[ok]))if ok.any()else None,'reserveAppearanceDiagnostics':valid,'fit':fit,'planterCenterClearance':pcs,'noTowerMappedFootprintOverlap':True,'noNewPavingPatchOverlap':True,'limits':'Inferred planar asphalt interior constrained by visible painted dash alignment and far-side curb lines; full road width, curb profile and entrance levels not certified. Existing planters may be raised relative to this independently line-fit plane; no placement changes. Not a pedestrian/vehicle route and no road crossing connection. Candidate patch is deliberately detached from neighboring measured paving and bounded by visible planter rows. Source mesh not rendered.'}
(O/'service-drive-geometry-v1-public.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
