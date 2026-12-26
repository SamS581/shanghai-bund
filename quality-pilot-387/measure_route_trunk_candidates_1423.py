"""Measured low woody tree-structure candidates, full route. Derive
vertical narrow support from dusk TRAIN stereo, semantic vegetation,
native-coordinate crown neighborhood, and chromatic neutrality. Separate
camera geometry reserve. These are candidate axes, not botanical
identities; require source photo overlays and actual active tree audit.
Never add a trunk solely because a crown cell exists.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');o=p/'route-trunks-1423';o.mkdir(exist_ok=True);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);pitch=.25
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
C=np.load(p/'route-native-canopy-1410/route-corroborated-canopy-1410-private.npz')['positions'];rel=C[:,1]-gy(C[:,0],C[:,2]);crowns=C[rel>3.5];crownTree=cKDTree(crowns[:,[0,2]]);P=[];H=[];I=[];RGB=[]
for i,q in enumerate(Q):
 id=q['id'];d=np.load(Path('capture/depth')/(id+'.npz'));h,w=d['shape'];v,u=np.divmod(d['index'],w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=(ray@np.asarray(q['rotationCameraToWorld']).T)*d['depth'][:,None]+q['cameraLocalM'];L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));lab=L[np.clip(((v+.5)/h*L.shape[0]).astype(int),0,L.shape[0]-1),np.clip(((u+.5)/w*L.shape[1]).astype(int),0,L.shape[1]-1)];M=np.asarray(Image.open(Path('capture/train')/(id+'-rgb.webp')).convert('RGB'));rgb=M[np.clip(((v+.5)/h*M.shape[0]).astype(int),0,M.shape[0]-1),np.clip(((u+.5)/w*M.shape[1]).astype(int),0,M.shape[1]-1)].astype('f4')
 x,y,z=X.T;hh=y-gy(x,z);margin=np.interp(z,E[:,0],E[:,1]+E[:,2])-x;r,g,b=rgb.T;good=(lab==8)&(d['agree']>=1)&(d['depth']<35)&(z>E[0,0])&(z<E[-1,0])&(margin>.9)&(margin<25)&(hh>.35)&(hh<5.5)&(g-r<14)&(g-b<30)&(rgb.mean(1)>18)&(rgb.mean(1)<180)
 k=np.flatnonzero(good)
 if not len(k):continue
 dc,_=crownTree.query(X[k][:,[0,2]]);k=k[dc<1.65]
 if not len(k):continue
 P.append(X[k].astype('f4'));H.append(hh[k].astype('f4'));I.append(np.full(len(k),i,'i2'));RGB.append(rgb[k].astype('u1'))
 if i%24==0:print('source',i,len(k),flush=True)
P=np.concatenate(P);H=np.concatenate(H);I=np.concatenate(I);RGB=np.concatenate(RGB);fit=I%4!=1;print('static near-neutral vegetation samples',len(P),int(fit.sum()),int((~fit).sum()),flush=True)
# Camera-balanced local columns in metrical coordinates. Existing canopy
# surface points at high elevation alone are not enough; require low vertical support.
XY=P[:,[0,2]];q=np.floor(XY[fit]/pitch).astype('i4');v=np.unique(np.c_[q,np.floor(H[fit]/.25).astype('i4'),I[fit]],axis=0);uv,n=np.unique(v[:,:3],axis=0,return_counts=True);v=uv[n>=2];cells,bins=np.unique(v[:,:2],axis=0,return_counts=True);centers=(cells[bins>=3]+.5)*pitch;tree=cKDTree(XY);rows=[]
for k,nbr in enumerate(tree.query_ball_point(centers,.42)):
 idx=np.asarray(nbr,'i4');t=idx[fit[idx]];r=idx[~fit[idx]]
 if len(t)<45 or len(r)<12:continue
 # best low-to-mid vertical contiguous chain, support distinct cameras
 # in each height bin. Horizontal centroid stability across height.
 b=np.floor(H[t]/.25).astype('i4');allbins=np.arange(1,23);cent=[];good=[];cc=[]
 for a in allbins:
  k0=t[b==a];cams=np.unique(I[k0]);
  if len(k0)>=6 and len(cams)>=2:
   per=np.array([np.median(XY[k0[I[k0]==c]],axis=0) for c in cams]);cent.append(np.median(per,axis=0));good.append(a);cc.append(len(cams))
 if len(good)<6 or min(good)>5:continue
 good=np.asarray(good);cent=np.asarray(cent);lo=int(good.min());hi=int(good.max());span=(hi-lo+1)*.25
 if span<1.5 or len(good)<.62*(hi-lo+1):continue
 # Fit a straight near-vertical axis, with bounded tilt. Avoid a broad
 # opaque wall: per-height centers must be consistent and compact.
 Y=(good+.5)*.25;A=np.c_[np.ones(len(Y)),Y];coef=np.linalg.lstsq(A,cent,rcond=None)[0];tilt=float(np.linalg.norm(coef[1]));pred=A@coef;e=np.linalg.norm(pred-cent,axis=1);c=coef[0];res=float(np.median(e))
 if tilt>.19 or res>.13:continue
 pos=lambda h:coef[0]+h[:,None]*coef[1]
 t0=t[(H[t]>=lo*.25)&(H[t]<(hi+1)*.25)];r0=r[(H[r]>=lo*.25)&(H[r]<(hi+1)*.25)];D=np.linalg.norm(XY[t0]-pos(H[t0]),axis=1);DR=np.linalg.norm(XY[r0]-pos(H[r0]),axis=1);rad=float(np.clip(np.percentile(D,75),.11,.31));keep=DR<rad+.12;rr=r0[keep];nc=len(np.unique(I[t0]));nr=len(np.unique(I[rr]));rb=len(np.unique(np.floor(H[rr]/.25)));rmed=float(np.median(DR)) if len(DR) else 1.
 if nc<4 or nr<2 or rb<5 or len(rr)<20 or rmed>.28 or keep.mean()<.58:continue
 # Measured axis relative to ground; base below lowest supported height
 # is explicitly inferred later if actual source images prove trunk.
 rows.append({'baseXZ':c.tolist(),'slopeXZPerHeight':coef[1].tolist(),'observedHeightIntervalM':[lo*.25,(hi+1)*.25],'radiusM':rad,'fitCameras':nc,'reserveCameras':nr,'fitHeightBins':len(good),'reserveHeightBins':rb,'fitSamples':len(t0),'reserveSamples':len(rr),'fitAxisMedianResidualM':res,'reserveAxisMedianResidualM':rmed,'reserveInlierFraction':float(keep.mean()),'medianSourceRGB':np.median(RGB[t0],axis=0).tolist()})
# Spatial nonmaximum suppression deterministic: rank by support, then
# keep only well-separated source candidates.
rows.sort(key=lambda q:(-q['reserveCameras'],-q['reserveHeightBins'],q['fitAxisMedianResidualM'],-q['fitSamples']));chosen=[]
for q in rows:
 if any(np.linalg.norm(np.asarray(q['baseXZ'])-np.asarray(r['baseXZ']))<.85 for r in chosen):continue
 chosen.append(q)
chosen.sort(key=lambda r:r['baseXZ'][1]);(o/'trunks-1423-private.json').write_text(json.dumps(chosen,indent=2));np.savez_compressed(o/'neutral-vegetation-points-1423-private.npz',points=P,height=H,camera=I,rgb=RGB)
rep={'fitCameras':len([i for i in range(len(Q)) if i%4!=1]),'reserveCameras':len([i for i in range(len(Q)) if i%4==1]),'staticNearNeutralVegetationSamples':len(P),'coarseColumnCandidates':len(centers),'qualifiedOverlappingAxes':len(rows),'candidateSeparatedAxes':len(chosen),'medianFitCameras':float(np.median([r['fitCameras'] for r in chosen])) if chosen else None,'medianReserveCameras':float(np.median([r['reserveCameras'] for r in chosen])) if chosen else None,'medianReserveResidualM':float(np.median([r['reserveAxisMedianResidualM'] for r in chosen])) if chosen else None,'limits':'Neutral vegetation and vertical support can include dense branches or stones. Approximate candidate axes only, no botanical identities, source image overlays and current scene audit required. No new geometry; whole appearance holdouts not read.'};(o/'trunks-1423-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
im=Image.new('RGB',(1450,620),'#232930');d=ImageDraw.Draw(im);d.text((12,10),'Native route vegetation depth: narrow vertical axis candidates (not a render)',fill='white');z0,z1=E[[0,-1],0];x0,x1=XY[:,0].min(),XY[:,0].max()
def proj(x,z):return (45+(z-z0)/(z1-z0)*1365,570-(x-x0)/(x1-x0)*515)
for i in range(0,len(P),12):
 a,b=proj(*XY[i]);d.point((a,b),fill='#709765' if fit[i] else '#af9964')
for i,q in enumerate(chosen):
 a,b=proj(*q['baseXZ']);d.ellipse((a-4,b-4,a+4,b+4),fill='#f29750');d.text((a+5,b-8),str(i+1),fill='white')
for z in range(-200,301,50):
 if z0<z<z1:a=proj(x0,z)[0];d.line((a,40,a,580),fill='#515d68');d.text((a-12,590),str(z)+'m',fill='white')
im.save(o/'trunks-1423-private.jpg',quality=94)
