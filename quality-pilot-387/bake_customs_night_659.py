"""Rectify actual licensed 2025 night colors into fixed measured south/east
tower face UVs. Bright dial bloom removed; separate physical dial kept.
The north/west and lantern washes are treated as inferred lighting."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'customs-tower-native-614';im=np.asarray(Image.open(p/'commons-walk-572/night-bund-2025.jpg').convert('RGB'));h,w=im.shape[:2];scale=np.array([w/1200,h/800]);W,H=320,384
# Same face UV orientation as physical wall geometry 617, top-to-bottom atlas.
quad={
'clock-south':[[226,294],[190,295],[190,329],[225.8,330]],
'clock-east':[[244.2,297],[226,294],[225.8,330],[244.2,332.5]],
'shaft-south':[[227.5,348],[184,345],[183,375],[228.4,374]],
'shaft-east':[[251.5,350],[227.5,348],[228.4,374],[251.1,377]]}
rows={}
for k,v in quad.items():
 src=np.array(v,'f4')*scale.astype('f4');dst=np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],'f4')
 t=cv2.getPerspectiveTransform(src,dst);rgb=cv2.warpPerspective(im,t,(W,H),flags=cv2.INTER_CUBIC)
 y,x=np.mgrid[:H,:W];u=(x+.5)/W;vv=(y+.5)/H
 alpha=np.clip(np.minimum.reduce([u,1-u,vv,1-vv])/.05,0,1)
 if k.startswith('clock'):
  R=rgb.astype('f4')/255;light=((R[...,0]>.66)&(R[...,1]>.65)&(R[...,2]>.55)).astype('u1')
  light=cv2.dilate(light,np.ones((13,13),'u1'));alpha*=np.clip(cv2.distanceTransform(1-light,cv2.DIST_L2,3)/7,0,1)
 rgba=np.dstack([rgb,(alpha*255).astype('u1')]);Image.fromarray(rgba).save(d/(k+'-night-659.png'));q=rgb[alpha>.8]/255
 rows[k]={'observedPixels':int((alpha>.8).sum()),'stoneMedianSRGB':np.median(q,axis=0).tolist(),'sourceNativeAreaPx':float(cv2.contourArea(src)),'sourceCornersAt1200':v}
# Actual observed cornice and lantern illuminated stone medians. Avoid sky.
sm=Image.fromarray(im).resize((1200,800));a=np.asarray(sm)/255
patches={'upperLantern':(204,253,224,268),'brightCornice':(197,335,215,342),'pedestal':(204,388,230,395),'westSky':(300,120,390,185)}
stats={}
for k,(x,y,X,Y) in patches.items():
 q=a[y:Y,x:X].reshape(-1,3);stats[k]={'medianSRGB':np.median(q,axis=0).tolist(),'p80SRGB':np.percentile(q,80,axis=0).tolist()}
rep={'source':'Ernest Jourdier, Bund at night Shanghai.jpg, 2025, CC BY 4.0 https://commons.wikimedia.org/wiki/File:Bund_at_night_Shanghai.jpg','sourceResolution':[w,h],'faces':rows,'observedToneReferences':stats,'limits':'Single night source, local measured geometry face quad correction, not absolute measured reflectance or photometric lighting. Dial areas excluded, invisible north/west and upper lantern modeled.'}
(d/'night-tower-659-private.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
o=Image.new('RGB',(960,420),'#202020');dr=ImageDraw.Draw(o)
for i,k in enumerate(quad):
 pic=Image.open(d/(k+'-night-659.png'));pic.thumbnail((235,390));o.paste(pic,(i*240,23),pic);dr.text((i*240+4,5),k,fill='white')
o.save(d/'night-tower-659-preview-private.jpg',quality=94)
