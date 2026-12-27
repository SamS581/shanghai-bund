"""Infer a bounded roadside canopy corridor from training-only color silhouettes and sparse multi-view tracks.
This constrains physical tree instances but does not claim surveyed individual trees."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_closing,binary_dilation,distance_transform_edt,gaussian_filter
from scipy.spatial import cKDTree
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-forward-canopy-near-plan-1888';O.mkdir(exist_ok=True)
T=J/'signal-forward-vegetation-tracks-1881';raw=np.load(T/'canopy-tracks-private.npz');r=json.load(open(T/'canopy-tracks-public.json'));a=np.array(r['mastOriginXZ']);t=np.array(r['alongXZ']);n=np.array(r['riverwardXZ']);cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']};train=[60,63,65,67,71,73,75,77,79,81,83,86,88]
# Approximate visual hull in actual roadside band: no terrain beyond that corridor or trees in the walking deck.
along=np.arange(-31,1,.50);d=np.arange(1.,13.51,.50);y=np.arange(-1.,20.51,.5);U,D,Y=np.meshgrid(along,d,y,indexing='ij');shape=U.shape;P=np.stack([a[0]+t[0]*U-n[0]*D,Y,a[1]+t[1]*U-n[1]*D],-1).reshape(-1,3)
def proj(i,P):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=P-C;z=v@f;return np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1),z
votes=np.zeros(len(P),np.int16);strict=np.zeros_like(votes);eligible=np.zeros_like(votes)
for i in train:
 im=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'),float)/255;R,G,B=im.transpose(2,0,1);lum=im.mean(2)
 green=(G>=R*.84)&(G>B*1.10)&(G-B>.025)&(lum>.018)&(lum<.60)
 # No uncertain sky, river or road; fill small texture holes conservatively.
 green[:40,:]=False;green[580:,:]=False;green[:,:470]=False;green=binary_closing(green,iterations=3);dist=distance_transform_edt(~green);xy,z=proj(i,P);k=np.rint(xy).astype(int);ok=(z>3)&(k[:,0]>=475)&(k[:,0]<im.shape[1]-5)&(k[:,1]>45)&(k[:,1]<575);d0=np.full(len(P),1e3);d0[ok]=dist[k[ok,1],k[ok,0]]
 votes+=((d0<7)&ok);strict+=((d0<2)&ok);eligible+=ok
# Require at least four consistent distinct training views, with ≥75% silhouette support. Color may be occluded by near foliage.
keep=(eligible>=4)&(votes>=4)&(votes>=np.ceil(eligible*.68))&(strict>=3)
# Source-feature tracks provide extra checks, but discard gray/highlight points and those on the railing.
q=raw['xyz'];col=raw['rgb'];uu=(q[:,[0,2]]-a)@t;dd=-(q[:,[0,2]]-a)@n;good=(dd>.4)&(q[:,1]>0)&(col[:,1]>=.8*col[:,0])&(col[:,1]-col[:,2]>10)&(col.mean(1)<145)
measured=q[good];support=P[keep]
# Derive broad tree row envelopes in fixed longitudinal bands; no individual measured trunk claim.
plans=[]
for k,u in enumerate(np.arange(-27.5,0,8.5)):
 band=(abs((support[:,[0,2]]-a)@t-u)<4.25)&(support[:,1]>1.5);p=support[band]
 if len(p)<25:continue
 d0=-(p[:,[0,2]]-a)@n;lo,hi=np.percentile(d0,[10,90]);yc=np.percentile(p[:,1],[10,50,92]);trackCount=int(np.sum(abs((measured[:,[0,2]]-a)@t-u)<4.25))
 # Root lies inward of the observed front foliage, median depth; broad stable width.
 rootD=float(np.clip(np.median(d0)+1.4,3.8,10.0));root=a+t*u-n*rootD
 plans.append({'stationM':float(u),'rootXZ':root.tolist(),'rootInlandFromMastLineM':rootD,'observedHullY':yc.tolist(),'observedInlandPercentilesM':[float(lo),float(hi)],'hullCellCount':len(p),'nearbyTrackCount':trackCount})
np.savez_compressed(O/'canopy-visual-hull-private.npz',P=P,keep=keep,eligible=eligible,votes=votes,strict=strict,supportTracks=measured)
# Visual evidence of inferred volume projected to training images, shown as bounded occupancy pixels.
for i in [73,77,81,86]:
 im=Image.open(A/f'{i}-source-private.png').convert('RGB');draw=ImageDraw.Draw(im);xy,z=proj(i,support[::6]);k=np.rint(xy).astype(int)
 for x,y0 in k[(z>3)&(k[:,0]>=0)&(k[:,0]<im.width)&(k[:,1]>=0)&(k[:,1]<im.height)]:draw.point((int(x),int(y0)),fill='#00ff8d')
 for q in plans:
  xy,z=proj(i,np.array([[q['rootXZ'][0],q['observedHullY'][2],q['rootXZ'][1]]]));x,y0=xy[0];draw.ellipse((x-4,y0-4,x+4,y0+4),outline='#ffad20',width=2)
 im.save(O/f'{i}-hull-review-private.jpg',quality=88)
rep={'limits':'Color-based training-only silhouette intersections in source-mast anchored roadside corridor + 3-view feature tracks. Vegetation can occlude itself; depth not uniquely measured. Plan for linked static physical canopy instances, not surveyed trunks or a literal complete visual hull. No reserve data used.','gridCellM':.5,'candidateCells':len(P),'supportedCells':int(keep.sum()),'strictlyGreenTrackCount':int(good.sum()),'plannedRootCount':len(plans),'plan':plans,'mastOriginXZ':a.tolist(),'alongXZ':t.tolist(),'riverwardXZ':n.tolist(),'trainingRows':train}
(O/'canopy-plan-public.json').write_text(json.dumps(rep,indent=2));print('supported',keep.sum(),'tracks',good.sum(),'plan',len(plans))
for q in plans:print(q)
