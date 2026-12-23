"""Prepare a rectified photographic nighttime skyline and discrete depth layers.
Input: DvTor8303, Pudong skyline at night from Huangpu River 20260417 (2), CC0.
Manual skyline and layer polygons mark visible features, not measured 3D geometry.
"""
import sys,hashlib,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFilter
from scipy.optimize import least_squares
from scipy.ndimage import distance_transform_edt
src=Path(sys.argv[1]);im=Image.open(src).convert('RGB')
W=960;H=400;SW,SH=960,599;cx=460.;vp=1130.
M=np.array([[1,cx/vp,0],[0,1,0],[0,1/vp,1]],float)
def warp_point(x,y):
 q=M@np.array([x,y,1.]);return q[:2]/q[2]
anchor=np.array([(121.486208-121.48613)*111320*np.cos(np.radians(31.2397)),(31.23970-31.241667)*111125])
xyz=np.array([[817.2718,-218.8545],[1607.05286,347.28857],[1446.49533,462.26767]])
x=np.array([warp_point(328,66)[0],warp_point(719,243)[0],warp_point(785,151)[0]])
bearing=np.arctan2(xyz[:,1]-anchor[1],xyz[:,0]-anchor[0])
res=least_squares(lambda p:np.arctan((x-480)/p[0])+p[1]-bearing,[900,.15],bounds=([450,-.5],[1800,.8]))
f,heading=res.x
source_mask=Image.new('L',(SW,SH));d=ImageDraw.Draw(source_mask)
sil=[(0,432),(29,432),(38,420),(53,416),(60,395),(66,354),(74,330),(85,325),(93,306),(100,320),(109,332),(115,386),(148,386),(173,373),(190,369),(210,376),(230,385),(253,385),(260,371),(272,355),(280,350),(293,226),(287,216),(287,201),(298,186),(308,177),(309,157),(312,149),(310,141),(314,128),(319,121),(321,99),(326,59),(330,59),(328,100),(326,124),(331,135),(329,146),(325,157),(325,174),(334,186),(337,202),(334,217),(328,226),(316,350),(332,359),(359,365),(370,347),(386,330),(401,325),(421,345),(431,338),(445,336),(456,350),(476,357),(478,325),(496,322),(511,330),(531,321),(548,338),(571,341),(574,291),(583,280),(606,282),(627,300),(631,274),(652,270),(674,270),(681,280),(688,246),(725,241),(729,303),(754,318),(767,304),(769,164),(781,147),(795,148),(805,159),(823,291),(849,292),(864,297),(870,330),(891,338),(921,345),(933,304),(949,286),(960,285),(960,521),(0,513)]
d.polygon(sil,fill=255)
mask=np.asarray(source_mask)>0
labels=np.zeros((SH,SW),dtype='uint8');desc=[]
def layer(name,poly,dist):
 ident=len(desc)+1;ma=Image.new('L',(SW,SH));ImageDraw.Draw(ma).polygon(poly,fill=255)
 sel=(np.asarray(ma)>0)&mask
 if not sel.any():return
 labels[sel]=ident;desc.append(dict(id=ident,name=name,distance=float(dist)))
layer('left tower',[(0,300),(125,300),(125,475),(0,475)],730)
layer('Convention Center globes',[(55,365),(251,365),(263,477),(45,477)],535)
layer('Oriental Pearl',[(280,229),(285,182),(305,175),(309,145),(311,110),(324,58),(331,58),(331,171),(339,194),(338,220),(321,347),(328,365),(327,410),(311,477),(253,477),(259,413),(263,367),(278,348)],np.linalg.norm(xyz[0]-anchor))
layer('left lit masonry tower',[(354,325),(431,325),(431,465),(353,465)],810)
layer('left rear glass',[(431,320),(481,320),(481,463),(431,463)],1100)
layer('mid city',[(477,318),(569,318),(569,469),(477,469)],990)
layer('back left glass',[(572,275),(623,275),(623,430),(570,430)],1250)
layer('Jin Mao cluster',[(625,268),(684,262),(694,429),(621,429)],1500)
layer('World Financial Center',[(686,243),(726,240),(734,358),(682,358)],np.linalg.norm(xyz[1]-anchor))
layer('central foreground highrise',[(681,308),(768,312),(785,459),(681,467)],900)
layer('Shanghai Tower',[(765,145),(804,145),(825,294),(779,308)],np.linalg.norm(xyz[2]-anchor))
layer('right glass tower',[(786,292),(867,288),(879,460),(782,460)],1000)
layer('right gilded building',[(817,329),(906,329),(921,474),(813,474)],690)
layer('right edge towers',[(909,280),(960,280),(960,485),(909,485)],1200)
layer('Museum of Art Pudong',[(316,385),(494,405),(489,474),(305,475)],510)
layer('riverfront foreground glass',[(485,345),(605,345),(610,475),(485,475)],580)
layer('mall and foreground masonry',[(601,350),(819,350),(824,477),(600,477)],690)
layer('shoreline foreground',[(0,468),(960,468),(960,525),(0,525)],560)
idx=distance_transform_edt(labels==0,return_distances=False,return_indices=True)
labels=np.where(mask,labels[tuple(idx)],0).astype('uint8')
rectlabels=cv2.warpPerspective(labels,M,(W,H),flags=cv2.INTER_NEAREST)
for row in desc:
 yy,xx=np.where(rectlabels==row['id'])
 row['bounds']=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)];row['centerX']=float((xx.min()+xx.max()+1)/2);row['pixels']=len(xx)
out=Path('public/panorama')
Image.fromarray(np.stack((rectlabels,np.zeros_like(rectlabels),np.zeros_like(rectlabels)),axis=-1)).save(out/'pudong-night-labels.webp',lossless=True,method=6)
# Projective correction of the actual source photo and its silhouette at 4x.
scale=4;D=np.diag([scale,scale,1]);MH=D@M@np.linalg.inv(D)
rgb=np.asarray(im.resize((SW*scale,SH*scale),Image.Resampling.LANCZOS))
rect=cv2.warpPerspective(rgb,MH,(W*scale,H*scale),flags=cv2.INTER_CUBIC)
al=np.asarray(source_mask.resize((SW*scale,SH*scale),Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(1.1)))
al=cv2.warpPerspective(al,MH,(W*scale,H*scale),flags=cv2.INTER_LINEAR)
# Thin upper spire is dark against the haze except the illuminated tip. Exact
# photographic texture is retained; manual silhouette is already narrow.
Image.fromarray(np.dstack((rect,al))).save(out/'pudong-night-photo.webp',quality=90,method=6)
# Actual hazy sky color approximated from open sky patches in the source, not
# the full photographed city (which would double the capture).
small=np.asarray(im.resize((SW,SH),Image.Resampling.LANCZOS))
samples=np.median(np.concatenate((small[:245,40:270],small[:245,350:740],small[:245,850:940]),axis=1),axis=1)
sky=np.empty((512,1024,3),dtype='uint8')
for i in range(512):
 t=np.clip((i/511-.21)/.39,0,1);c=samples[int(t*(len(samples)-1))];sky[i]=np.round(c).astype('uint8')
Image.fromarray(sky).save(out/'pudong-night-sky.webp',quality=90,method=6)
meta=dict(source='DvTor8303, Pudong skyline at night from Huangpu River 20260417 (2), CC0',source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),anchor=anchor.tolist(),f=float(f),heading=float(heading),fy=540.,baseY=348.,width=W,height=H,layers=desc,coverage=[int(np.where(rectlabels>0)[1].min()),int(np.where(rectlabels>0)[1].max()+1)],horizontal_fit_residual_degrees=np.degrees(np.arctan((x-480)/f)+heading-bearing).tolist(),rectification_vanishing_point=[cx,-vp],limitations='Manual perspective correction and visible-region masks, approximate geographic layer distances. LOD reduces wide-baseline parallax. Not multiview or survey geometry.')
Path('data/reconstruction/pudong-night-proxy.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps({k:v for k,v in meta.items() if k!='layers'},indent=2),'layers',len(desc))
