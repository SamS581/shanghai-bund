"""Trace the visible July skyline, refine boundaries by GrabCut, and generate
reverse stereo depth with map/source-1 fallback. Run from repository root."""
import cv2, numpy as np, json
from PIL import Image
from pathlib import Path
from scipy.ndimage import gaussian_filter, distance_transform_edt, median_filter
W,H=960,720
base=Path('data/reconstruction')
source=Path('stereo-input/skyline-multiview/july1.jpg')
img=cv2.resize(cv2.imread(str(source)),(W,H),interpolation=cv2.INTER_AREA)
# Hand-traced silhouette in a 768x576 reference image; uncertain borders
# are refined against actual image color. Boat/river pixels are excluded.
p=[(0,370),(8,370),(8,365),(15,365),(16,382),(30,382),(30,372),(52,372),(52,365),(62,365),(62,389),(85,389),(85,381),(119,381),
(120,350),(126,350),(126,337),(132,337),(132,323),(137,322),(140,310),(144,310),(144,301),(146,299),(148,311),(155,313),(156,323),(163,325),(164,347),
(174,347),(174,320),(183,320),(183,314),(191,314),(197,327),(201,346),(205,346),(205,336),(221,336),(221,322),(231,322),(231,311),(241,311),
(241,303),(244,294),(245,242),(239,238),(237,227),(236,222),(239,213),(246,208),(250,205),(250,177),(251,170),(253,168),(253,140),(254,113),(255,140),(255,169),(257,173),(257,204),(264,211),(267,219),(266,231),(260,238),(258,242),(258,300),(264,309),(270,311),(275,301),(282,299),(292,290),(298,296),(304,301),
(314,294),(321,312),(321,332),(332,332),(333,320),(345,320),(345,289),(350,287),(361,287),(363,333),(368,347),
(384,347),(385,326),(391,320),(391,312),(397,307),(401,312),(405,320),(409,320),(409,325),(416,325),(415,266),(421,261),(430,261),(442,268),(443,294),(446,294),(446,265),(449,260),(459,258),(474,260),(475,290),(480,290),(482,229),(503,224),(510,224),(511,247),(509,257),(514,287),(515,296),(532,295),(534,320),(536,317),(545,272),(542,154),(552,153),(561,154),(565,177),(574,281),(587,280),(592,289),(604,291),
(612,298),(625,300),(627,276),(649,272),(659,276),(666,279),(667,286),(678,286),(680,314),(689,314),(697,319),(699,333),(715,332),(719,337),(730,337),(735,350),(745,349),(748,356),(758,351),(767,354),(767,392),(700,393),(640,394),(560,396),(480,398),(400,399),(320,400),(240,400),(160,401),(80,401),(0,402)]
poly=np.rint(np.array(p)*1.25).astype(np.int32)
rough=np.zeros((H,W),np.uint8);cv2.fillPoly(rough,[poly],255)
kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
er=cv2.erode(rough,kernel);di=cv2.dilate(rough,kernel)
seed=np.full((H,W),cv2.GC_BGD,np.uint8);seed[di>0]=cv2.GC_PR_BGD;seed[rough>0]=cv2.GC_PR_FGD;seed[er>0]=cv2.GC_FGD
# Preserve very thin antenna manually; avoid accidentally removing it.
cv2.line(seed,(317,148),(317,215),cv2.GC_PR_FGD,2)
cv2.grabCut(img,seed,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),4,cv2.GC_INIT_WITH_MASK)
alpha=np.uint8((seed==cv2.GC_FGD)|(seed==cv2.GC_PR_FGD))*255
alpha[505:]=0;alpha[:110]=0
cv2.line(alpha,(317,130),(316,170),255,1,cv2.LINE_AA)
# Shift the near-black edge matte one pixel inside the silhouette; retain antenna.
rgba=cv2.cvtColor(img,cv2.COLOR_BGR2RGBA);rgba[:,:,3]=alpha
hi=Image.open(source).convert('RGB').resize((W*2,H*2),Image.Resampling.LANCZOS).convert('RGBA')
hi.putalpha(Image.fromarray(alpha).resize((W*2,H*2),Image.Resampling.BILINEAR))
hi.save('public/panorama/pudong-july-photo.webp',quality=92,method=6)
# Approximate the source sky by sampling unobstructed hazy blue patches;
# an equirectangular vertical gradient preserves the real photo palette.
sky=np.zeros((512,1024,3),np.uint8)
rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
samples=np.stack([np.median(rgb[y-5:y+5,20:80],axis=(0,1)) for y in [25,100,200,300,430]])
for i in range(512):
 f=np.clip((i/511-.30)/.20,0,1)*(len(samples)-1)
 j=int(f);sky[i]=np.rint(samples[j]*(1-(f-j))+samples[min(j+1,len(samples)-1)]*(f-j)).astype('uint8')
Image.fromarray(sky).save('public/panorama/pudong-july-sky.webp',quality=90,method=6)
cv2.imwrite('/tmp/july-masked.png',cv2.cvtColor(rgba,cv2.COLOR_RGBA2BGRA))
print('July mask',int((alpha>0).sum()),flush=True)
m=json.load(open(base/'stereo/skyline-stereo-refined.json'))
K1=np.array(m['K1']);K2=np.array(m['K2']);E1=np.array(m['E1']);E2=np.array(m['E2']);C1=np.array(m['C1']);C2=np.array(m['C2'])
R=np.array(m['R']);t=np.array(m['t']);r=R.T;trans=-r@t
april=cv2.resize(cv2.imread('stereo-input/dvtor-2026/day.jpg'),(960,427),interpolation=cv2.INTER_AREA)
# Reproject the first packed map into the July camera as a conservative prior.
map1=np.array(Image.open('public/panorama/pudong-stereo-depth.webp')).astype(float)
d=(map1[:,:,0]*256+map1[:,:,1])/65535*2400
ys,xs=np.where(map1[:,:,2]>0);ray=np.stack([xs+.5,ys+.5,np.ones_like(xs)],1)@np.linalg.inv(K1).T@E1[:3,:3]
X=C1+ray*(d[ys,xs]/np.linalg.norm(ray[:,[0,2]],axis=1))[:,None]
X2=X@E2[:3,:3].T+E2[:3,3];q=X2@K2.T;p2=np.rint(q[:,:2]/q[:,2,None]).astype(int)
ok=(p2[:,0]>=0)&(p2[:,0]<W)&(p2[:,1]>=0)&(p2[:,1]<H)&(X2[:,2]>0)
p2=p2[ok];depth2=X2[ok,2];y,x=p2[:,1],p2[:,0];zbuf=np.full((H,W),np.inf)
np.minimum.at(zbuf,(y,x),depth2);valid=np.isfinite(zbuf)
nearest=distance_transform_edt(~valid,return_distances=False,return_indices=True);prior=zbuf[tuple(nearest)]
# Reverse plane sweep independent of the source-1 depth choice.
def gray(x):return cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype('float32')/255
def norm(x):
 mean=cv2.boxFilter(x,-1,(11,11));sq=cv2.boxFilter(x*x,-1,(11,11));return (x-mean)/np.sqrt(np.maximum(sq-mean**2,.00012))
g1,g2=gray(img),gray(april);reference=norm(g1)
texture=np.sqrt(np.maximum(cv2.boxFilter(g1*g1,-1,(11,11))-cv2.boxFilter(g1,-1,(11,11))**2,0))
levels=1/np.linspace(1/400,1/2100,101);cost=np.empty((len(levels),H,W),'float32')
for i,z in enumerate(levels):
 hom=K1@(r+np.outer(trans,[0.,0.,1.])/z)@np.linalg.inv(K2)
 warp=cv2.warpPerspective(g2,hom,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
 inside=cv2.warpPerspective(np.ones(g2.shape,'float32'),hom,(W,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
 cost[i]=np.where(inside,cv2.boxFilter(np.minimum(abs(norm(warp)-reference),2.5),-1,(9,9)),3)
 if i%25==0:print('sweep',i,flush=True)
ix=cost.argmin(0);best=np.take_along_axis(cost,ix[None],0)[0];sec=np.min(np.where(np.abs(np.arange(len(levels))[:,None,None]-ix[None])<=4,np.inf,cost),0)
conf=np.clip((sec-best)/.12,0,1)*np.clip(texture/.026,0,1)*np.clip((.95-best)/.55,0,1);conf[(ix==0)|(ix==len(levels)-1)|(alpha==0)]=0
raw=levels[ix];med=median_filter(raw,5)
direct=(conf>.2)&(abs(raw-prior)<np.maximum(110,.24*prior))&(abs(raw-med)<np.maximum(35,.08*prior))
# Avoid global convolution across depth discontinuities; use nearest prior
# and direct values only for local regions where the match is plausible.
z=np.where(direct,med,prior)
U,V=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);ray2=np.stack([U,V,np.ones_like(U)],2)@np.linalg.inv(K2).T@E2[:3,:3]
rad=z*np.linalg.norm(ray2[:,:,[0,2]],axis=2)
packed=np.uint16(np.clip(rad/2400,0,1)*65535+.5);rgb=np.stack([packed>>8,packed&255,np.where(alpha>0,np.where(direct,255,80),0)],-1).astype('uint8')
Image.fromarray(rgb).save('public/panorama/pudong-july-depth.webp',lossless=True)
stats={'C2':m['C2'],'E2':m['E2'],'K2':m['K2'],'width':W,'height':H,'depthMax':2400,'maskedPixels':int((alpha>0).sum()),'directSupport':float(direct.sum()/max(1,(alpha>0).sum())),'confidenceFraction':float((conf>.2).sum()/max(1,(alpha>0).sum())),'source':'July 23 2026 reverse stereo plus geographic/April reprojection fallback'}
(base/'pudong-july-stereo.json').write_text(json.dumps(stats,indent=2)+'\n')
print(stats,flush=True)
