"""Training-only fixed photographic texture on source-constrained local raised deck extension."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-stone-parapet-1767';C=J/'signal-south-parapet-views-1769';O=J/'signal-south-parapet-deck-1771';O.mkdir(exist_ok=True)
join=json.load(open(D/'parapet-join-private.json'));assert len(join)==25 and all(x['status']=='found'for x in join)
a=json.load(open(C/'parapet-camera-public.json'));cam={q['row']:q for q in a['views']};train=[71,73,74,75,77]
# In source view, lower walkway surface polygons bounded by visible wall base, with people handled by color agreement.
polys={71:[(0,555),(350,605),(405,618),(650,655),(850,675),(1099,708),(1099,849),(0,849)],
73:[(0,570),(350,635),(520,674),(800,703),(1099,736),(1099,849),(0,849)],
74:[(0,593),(350,635),(650,707),(950,735),(1099,751),(1099,849),(0,849)],
75:[(0,650),(350,682),(850,728),(1099,762),(1099,849),(0,849)],
77:[(0,676),(350,689),(700,710),(1099,726),(1099,849),(0,849)]}
# row73 and others have walking people; robust color agreement, reject saturated and dark object colors.
imgs={};masks={}
for i in train:
 im=Image.open(C/f'source{i}-parapet-private.jpg').convert('RGB');imgs[i]=np.asarray(im,float);m=Image.new('L',im.size);ImageDraw.Draw(m).polygon(polys[i],fill=1);masks[i]=np.asarray(m,float)
edges=np.asarray([q['wallTopXYZ']for q in join]);edgeY=np.asarray([q['wallBaseY']for q in join]);inner=np.asarray([q['oldJoinXZ']for q in join]);innerY=np.asarray([q['oldDeckY']for q in join])
W,H=260,166;u=(np.arange(W)+.5)/W;t=(np.arange(H)+.5)/H;u,t=np.meshgrid(u,t)
# u runs along z, v from wall to existing deck edge.
z=np.interp(u,np.linspace(0,1,len(join)),edges[:,2]);x=np.interp(u,np.linspace(0,1,len(join)),edges[:,0]);y=np.interp(u,np.linspace(0,1,len(join)),edgeY)
ix=np.interp(u,np.linspace(0,1,len(join)),inner[:,0]);iz=np.interp(u,np.linspace(0,1,len(join)),inner[:,1]);iy=np.interp(u,np.linspace(0,1,len(join)),innerY)
V=np.stack([x*(1-t)+ix*t,y*(1-t)+iy*t,z*(1-t)+iz*t],-1)
def project(i,V):
 q=cam[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);v=np.cross(r,f);d=V-C;z=d@f;return(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@v)/z,z
samples=[];valid=[]
for i in train:
 x,y,z=project(i,V);im=imgs[i];m=map_coordinates(masks[i],(y,x),order=0,mode='constant',cval=0)>.5;c=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='constant',cval=0)for k in range(3)],-1)
 bright=c.mean(2);sat=c.max(2)-c.min(2);m&=(z>0)&(bright>45)&(bright<220)&(sat<45)
 samples.append(c);valid.append(m)
 # render projection of world grid on source only diagnostic
 img=Image.fromarray(im.astype('uint8'));dr=ImageDraw.Draw(img);q=np.zeros((len(join),2,3));q[:,0]=np.stack([edges[:,0],edgeY,edges[:,2]],-1);q[:,1]=np.stack([inner[:,0],innerY,inner[:,1]],-1)
 for k in range(2):
  X,Y,Z=project(i,q[:,k]);dr.line([tuple(v)for v in np.stack([X,Y],-1)],fill='cyan'if k==0 else'yellow',width=2)
 img.save(O/f'train-{i}-deck-overlay-private.jpg')
C0=np.stack(samples);M=np.stack(valid);X=np.where(M[...,None],C0,np.nan)
with np.errstate(invalid='ignore'):
 med=np.nanmedian(X,axis=0);dif=np.nanmean(np.abs(X-med),axis=-1)
agree=M&(dif<21);cnt=agree.sum(0);rgb=np.sum(np.where(agree[...,None],C0,0),axis=0)/np.maximum(cnt[...,None],1)
valid=cnt>=3;alpha=np.clip(gaussian_filter(valid.astype(float),.8),0,1)*valid;rgba=np.dstack([np.clip(rgb,0,255),alpha*255]).astype('uint8');rgba[~valid,:3]=0
Image.fromarray(rgba).save(O/'deck-atlas-private.png')
out={'limits':'Training-only fixed color projection on a conditional source-measured wall-to-existing-deck transition; require 3 agreeing source views, masked people by disagreement and saturation. No reserve colors. Gray stone fallback remains for unsupported surface.','trainingRows':train,'supportedTexels':int(valid.sum()),'totalTexels':int(valid.size),'uvConvention':'u longitudinal 565.0 to 572.55 z; v wall to existing deck edge; png top row v=0.','joinCount':len(join),'widthRangeM':[min(q['oldEdgeOffsetM']for q in join),max(q['oldEdgeOffsetM']for q in join)],'heightDifferenceRangeM':[min(q['heightDifferenceM']for q in join),max(q['heightDifferenceM']for q in join)]}
(O/'deck-atlas-public.json').write_text(json.dumps(out,indent=2));print(out)
