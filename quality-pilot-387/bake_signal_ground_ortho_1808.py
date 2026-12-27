"""Direct native rectification of the already selected connected physical deck.
Train and reserve sets strictly separated; produce per-camera orthographic samples,
test local vertical correction by robust cross-camera color consistency, and
retain actual photo evidence without treating unsupported observations as ground truth.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-deck-native-ground-1808';O.mkdir(exist_ok=True)
g=np.load(O/'selected-deck-grid-private.npz');V=g['V'];width=g['width'];z=V[:,0,2];cal=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=cal['C'],cal['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
train=[71,73,74,75,76,77,81,83,84,86];reserve=[72,78,79,80,82,85,87]
Z=np.arange(z[0],z[-1]+.01,.14);U=np.arange(.35,18.51,.14);zz,uu=np.meshgrid(Z,U);idx=np.interp(zz,z,np.arange(len(z)));wd=np.interp(zz,z,width);tx=24*uu/wd;valid=uu<wd-.15
world=np.stack([map_coordinates(V[:,:,k],(idx,tx),order=1,mode='nearest')for k in range(3)],-1)
offsets=np.arange(-.50,.651,.075);acc=[];mask=[]
def sample(im,P,i):
 ray=P-C[i];d=np.linalg.norm(ray,axis=-1);ray=ray/np.maximum(d[...,None],1e-9);local=ray@R[i];theta=np.arctan2(local[...,0],-local[...,2])%(2*np.pi);elev=np.arcsin(np.clip(local[...,1],-1,1));H,W=im.shape[:2];x=theta/(2*np.pi)*W-.5;y=(.5-elev/np.pi)*H-.5;rgb=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='wrap')for k in range(3)],-1).astype(np.float32)/255
 horizontal=np.linalg.norm(P[...,[0,2]]-C[i,[0,2]],axis=-1);ok=(horizontal>1.8)&(horizontal<13)&(ray[...,1]<-.20)&(rgb.max(-1)-rgb.min(-1)<.17)&(rgb.mean(-1)>.16)&(rgb.mean(-1)<.91);return rgb,ok
for i in train:
 im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));colors=[];masks=[]
 for dy in offsets:
  P=world.copy();P[...,1]+=dy;rgb,ok=sample(im,P,i);colors.append(rgb);masks.append(ok&valid)
 acc.append(np.uint8(np.clip(np.array(colors)*255,0,255)));mask.append(np.array(masks));print('train',i,flush=True)
C0=np.stack(acc).astype(np.float32)/255;M=np.stack(mask)
# Compare gray lightness, after modest per-view source normalization; preserve stripes and local stains.
G=C0.mean(-1);G=np.where(M,G,np.nan)
with np.errstate(invalid='ignore'):med=np.nanmedian(G,axis=0);dif=np.abs(G-med)
agree=M&(dif<.10);count=agree.sum(0);mean=np.sum(np.where(agree,dif,0),axis=0)/np.maximum(count,1);score=np.where(count>=3,mean,np.nan)
# Local tiles have many independent samples. Fit each tile separately, requiring a sharp score advantage and enough overlap.
tiles=[];delta=np.zeros_like(zz);weight=np.zeros_like(zz)
for k in range(0,len(Z),16):
 for j in range(0,len(U),16):
  sl=(slice(None),slice(j,min(j+16,len(U))),slice(k,min(k+16,len(Z))));S=score[sl];validN=(count[sl]>=3).sum((1,2));s=np.nansum(S,axis=(1,2))/np.maximum(validN,1);s+=np.maximum(0,50-validN)*.00065
  if max(validN)<50:continue
  base=int(np.argmin(abs(offsets)));best=int(np.argmin(s));improvement=(s[base]-s[best]);confidence=(validN[best]>=65 and improvement>.002 and best not in (0,len(offsets)-1))
  tiles.append({'zM':float(Z[min(k+7,len(Z)-1)]),'acrossM':float(U[min(j+7,len(U)-1)]),'offsetM':float(offsets[best]),'support':int(validN[best]),'baselineScore':float(s[base]),'bestScore':float(s[best]),'accepted':bool(confidence)})
  if confidence:delta[j:j+16,k:k+16]=offsets[best];weight[j:j+16,k:k+16]=1
D=gaussian_filter(delta,(3,3));W=gaussian_filter(weight,(3,3));D=D/np.maximum(W,1e-5);D=np.where(W>.18,D,0)
np.savez_compressed(O/'ground-height-sweep-private.npz',offsets=offsets,Z=Z,U=U,world=world,valid=valid,delta=D,weight=W)
out={'limits':'Training only; robust projected gray-value consistency for local vertical offset hypothesis. This is not surveyed elevation; camera pose, low texture and moving people may produce ambiguity. Reserve images not used. Bounded local correction is experimental, not selected.','trainRows':train,'reserveRows':reserve,'gridShape':list(zz.shape),'hypotheses':offsets.tolist(),'acceptedTiles':sum(q['accepted']for q in tiles),'tiles':tiles}
(O/'ground-height-sweep-public.json').write_text(json.dumps(out,indent=2));print('accepted',out['acceptedTiles'],'of',len(tiles),flush=True)
# Native orthographic crops around observed clean ground. Direct projection with selected offset field; no image generation.
from scipy.ndimage import zoom
for i in train:
 # each panorama samples one 6x6m patch around its closest deck point, avoid camera axis
 cc=C[i];dist=np.linalg.norm(world[:,:,[0,2]]-cc[[0,2]],axis=-1);jj,kk=np.unravel_index(np.argmin(np.where(valid,dist,np.inf)),dist.shape);zc=Z[kk];uc=U[jj];z2=np.linspace(max(Z[0],zc-3),min(Z[-1],zc+3),900);u2=np.linspace(max(.4,uc-3),min(18.25,uc+3),900);zz2,uu2=np.meshgrid(z2,u2);idx2=np.interp(zz2,z,np.arange(len(z)));w2=np.interp(zz2,z,width);tx2=24*uu2/w2
 P2=np.stack([map_coordinates(V[:,:,k],(idx2,tx2),order=1,mode='nearest')for k in range(3)],-1);di=map_coordinates(D,(np.interp(uu2,U,np.arange(len(U))),np.interp(zz2,Z,np.arange(len(Z)))),order=1,mode='nearest');P2[:,:,1]+=di
 im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));rgb,ok=sample(im,P2,i);rgba=np.dstack([rgb,ok.astype(float)]);Image.fromarray(np.uint8(np.clip(rgba*255,0,255))).save(O/f'ortho{i}-private.png');print('ortho',i,flush=True)
 (O/f'ortho{i}-coordinates-public.json').write_text(json.dumps({'row':i,'zRange':[float(z2[0]),float(z2[-1])],'uRange':[float(u2[0]),float(u2[-1])],'limits':'native projected training source, provisional local height correction; alpha excludes near photographer and non-neutral colors'}))
