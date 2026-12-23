"""CPU inverse-depth plane sweep on the two matched 2026 Bund skyline photos."""
import cv2,numpy as np,json
from pathlib import Path
from PIL import Image
from scipy.ndimage import median_filter,gaussian_filter
m=json.load(open('stereo-input/skyline-stereo-refined.json'));K=np.array(m['K1']);K2=np.array(m['K2']);R=np.array(m['R']);t=np.array(m['t']);E1=np.array(m['E1'])
W,H=960,427
a=cv2.resize(cv2.imread('stereo-input/dvtor-2026/day.jpg'),(W,H),interpolation=cv2.INTER_AREA)
b=cv2.resize(cv2.imread('stereo-input/skyline-multiview/july1.jpg'),(960,720),interpolation=cv2.INTER_AREA)
mask=np.asarray(Image.open('public/photos/pudong.webp').getchannel('A').resize((W,H)))>100
label=np.asarray(Image.open('public/panorama/pudong-proxy-labels.webp'))[:,:,0]
g1=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype('float32')/255;g2=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY).astype('float32')/255
def norm(x):
 mean=cv2.boxFilter(x,-1,(11,11));sq=cv2.boxFilter(x*x,-1,(11,11));return (x-mean)/np.sqrt(np.maximum(sq-mean**2,.00012))
r=norm(g1);texture=np.sqrt(np.maximum(cv2.boxFilter(g1*g1,-1,(11,11))-cv2.boxFilter(g1,-1,(11,11))**2,0))
levels=1/np.linspace(1/450,1/1950,101);cost=np.empty((len(levels),H,W),'float32')
for i,d in enumerate(levels):
 hom=K2@(R+np.outer(t,np.array([0.,0.,1.]))/d)@np.linalg.inv(K)
 warped=cv2.warpPerspective(g2,hom,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
 valid=cv2.warpPerspective(np.ones(g2.shape,'float32'),hom,(W,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
 e=cv2.boxFilter(np.minimum(abs(norm(warped)-r),2.5),-1,(9,9))
 cost[i]=np.where(valid,e,3.0)
 if i%20==0:print(i,round(float(d)),flush=True)
ix=cost.argmin(0);best=np.take_along_axis(cost,ix[None],0)[0];near=np.abs(np.arange(len(levels))[:,None,None]-ix[None])<=4
second=np.min(np.where(near,np.inf,cost),axis=0)
cf=np.clip((second-best)/.12,0,1)*np.clip(texture/.026,0,1)*np.clip((.95-best)/.55,0,1)
cf[(ix==0)|(ix==len(levels)-1)|(~mask)]=0
depth=levels[ix]
# Sparse, triangulated match consistency on the very same image pair.
p=np.array(m['p']);actual=np.array(m['depthZ']);px=np.rint(p).astype(int);valid=(px[:,0]>=0)&(px[:,0]<W)&(px[:,1]>=0)&(px[:,1]<H)
px=px[valid];actual=actual[valid];pred=depth[px[:,1],px[:,0]];conf=cf[px[:,1],px[:,0]]
err=abs(pred-actual);sel=conf>.2
U,V=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);rays=np.stack((U,V,np.ones_like(U)),axis=-1)@np.linalg.inv(K).T
worldray=rays@E1[:3,:3];horiz=np.sqrt(worldray[:,:,0]**2+worldray[:,:,2]**2);radial=depth*horiz
# Compare statistically stable per-building estimates with existing map priors.
meta=json.load(open('data/reconstruction/pudong-proxy.json'))
rows=[]
for layer in meta['layers']:
 region=(label==layer['id'])&mask;good=region&(cf>.2);n=int(good.sum())
 vals=radial[good]
 q=[float(v) for v in np.percentile(vals,[10,50,90])] if n else None
 rows.append(dict(name=layer['name'],id=layer['id'],support_fraction=float(n/max(1,region.sum())),prior_distance_m=layer['distance'],stereo_distance_p10_50_90_m=q,support_pixels=n))
 print(rows[-1],flush=True)
stats=dict(levels=len(levels),masked_pixels=int(mask.sum()),confident_fraction=float(((cf>.2)&mask).sum()/mask.sum()),triangulated_points=int(len(actual)),confident_comparison_points=int(sel.sum()),median_consistency_m=float(np.median(err)),median_confident_consistency_m=float(np.median(err[sel])) if sel.any() else None,layers=rows,warning='Same-source match consistency, not independent metric survey. Image calibration estimated from approximate geodata and landmark priors.')
np.savez_compressed('stereo-input/skyline-dense-stereo.npz',depth=depth,confidence=cf,mask=mask,radial=radial)
Path('stereo-input/skyline-dense-stereo-stats.json').write_text(json.dumps(stats,indent=2)+'\n')
cv2.imwrite('/tmp/skyline-stereo-depth.png',cv2.applyColorMap(np.uint8(np.clip((radial-450)/1200,0,1)*255),cv2.COLORMAP_TURBO)*mask[:,:,None]);cv2.imwrite('/tmp/skyline-stereo-confidence.png',np.uint8(cf*255))
print('final', {k:v for k,v in stats.items() if k!='layers'},flush=True)
