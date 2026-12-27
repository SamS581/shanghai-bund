"""Source-native multi-view rear panel atlas for a fixed blue service cart.
Gates nonpanel colors and requires agreeing training camera samples; missing material
filled softly from observed blue color. No reserve fit or copied occupants."""
import json,numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates,distance_transform_edt
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-vendor-fixtures-1954';G=json.load(open(O/'blue-cart-rear-plane-public.json'));D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
P=np.array(G['pointsXYZ']);L=P[0];R=P[1];Y0=G['groundYApprox']+.12;Y1=L[1];W,H=128,144;x,y=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);xyz=L+(R-L)*x[...,None];xyz[...,1]=Y1-(Y1-Y0)*y
f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f);A=[];V=[]
for i,obs in G['rows'].items():
 i=int(i);v=xyz-D['C'][i];z=v@f;px=419.5+432*(v@r)/z;py=299.5-432*(v@u)/z;vr=v/np.linalg.norm(v,axis=-1)[...,None];loc=vr@D['R'][i]
 theta=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];sx=theta/(2*np.pi)*ww-.5;sy=(.5-el/np.pi)*hh-.5;a=np.stack([map_coordinates(im[:,:,k],(sy,sx),order=1,mode='wrap')for k in range(3)],-1)/255
 left,right,bottom=obs
 # Only visual panel interior and cool-blue/neutral pale markings, exclude unrelated warm skin/green.
 blue=(a[...,2]>a[...,0]+.025)&(a[...,2]>a[...,1]-.015)&(a.mean(-1)<.70)&(a.mean(-1)>.025)
 cool=(a.max(-1)-a.min(-1)<.125)&(a.mean(-1)>.42)&(a.mean(-1)<.90)
 good=((px>left[0]+.6)&(px<right[0]-.5)&(py>(left[1]+right[1])*.5+.6)&(py<bottom[1]-1.3))&(blue|cool)&(z>0)
 A.append(a);V.append(good)
A=np.array(A);V=np.array(V);M=np.nanmedian(np.where(V[...,None],A,np.nan),axis=0);D1=np.nanmean(abs(A-M[None]),axis=-1);K=V&(D1<.105);N=K.sum(0);M=np.nanmedian(np.where(K[...,None],A,np.nan),axis=0);ok=(N>=3)&np.isfinite(M).all(-1);assert ok.sum()>4000,ok.sum()
# Inferred unobserved material from robust blue median. No person resynthesis.
blue=ok&(M[...,2]>M[...,0]+.05)&(M.mean(-1)<.5);col=np.median(M[blue],axis=0);fill=np.broadcast_to(col,M.shape).copy();fill[ok]=M[ok]
Image.fromarray(np.uint8(np.clip(fill*255+.5,0,255))).save(O/'blue-cart-rear-atlas-private.png');Image.fromarray(np.uint8(ok)*255).save(O/'blue-cart-rear-support-private.png')
rep={'limits':'Projected cool blue/neutral pale rear panel prior from five original calibrated training views; at least three agreeing observations. Missing texels use observed median blue, not hallucinated lettering. Source-native detail oversampled, no people/branding reconstruction, no reserve fit.','actualAgree3Texels':int(ok.sum()),'texturePixels':int(ok.size),'supportFraction':float(ok.mean()),'medianBlueEncodedRGB':col.tolist(),'medianAgreeingCameras':float(np.median(N[ok])),'sourceRows':list(G['rows'])}
(O/'blue-cart-rear-bake-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
