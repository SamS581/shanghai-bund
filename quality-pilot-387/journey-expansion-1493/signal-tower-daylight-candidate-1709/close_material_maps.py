"""High-res source-informed physically shaded material candidates from actual 2024 Commons166.
Rectify small unobstructed actual red-brick, pale masonry and dark door-metal patches; preserve only high-frequency color variation; periodic seamless texture synthesized from reflected samples.
Bump is inferred microtexture, not measured depth.
"""
from pathlib import Path
import numpy as np,json,hashlib
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
O=Path(__file__).resolve().parent;S=O.parent/'signal-daylight-commons-1704'
I=np.array(Image.open(S/'commons-166-original.jpg').convert('RGB'),dtype=np.float32)/255
# Actual source quad corners in 1200x675 preview (native multiplier 3.36); chosen away from joints, clamps, plaques, glare and door relief.
# Clockwise [upper-left, upper-right, lower-right, lower-left].
patches={
'red-ceramic-brick':{'quad':[[1005,34],[1114,45],[1114,78],[1005,65]],'repeatM':[.34,.11],'roughness':.82,'bumpM':.0012,'materialIds':[1,10]},
'pale-masonry':{'quad':[[1066,89],[1176,101],[1176,134],[1066,121]],'repeatM':[.34,.11],'roughness':.80,'bumpM':.00085,'materialIds':[0]},
'pale-moulded-stone':{'quad':[[1054,518],[1168,516],[1168,548],[1054,550]],'repeatM':[.34,.12],'roughness':.75,'bumpM':.0008,'materialIds':[2,7]},
'dark-door-metal':{'quad':[[479,241],[504,242],[504,292],[479,291]],'repeatM':[.09,.16],'roughness':.59,'bumpM':.00025,'materialIds':[]}
}
def Hfit(src,dst):
 A=[];b=[]
 for (x,y),(u,v)in zip(src,dst):
  A.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]]);b.extend([u,v])
 return np.r_[np.linalg.solve(A,b),1].reshape(3,3)
def to_tile(q):
 q=np.array(q)*3.36;W,H=512,192
 M=Hfit([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],q)
 Y,X=np.mgrid[:H,:W];P=np.stack([X,Y,np.ones_like(X)],-1)@M.T;P=P[...,:2]/P[...,2:]
 return np.stack([map_coordinates(I[:,:,k],(P[...,1],P[...,0]),order=1,mode='nearest')for k in range(3)],-1)
def srgb2lin(q):return np.where(q<=.04045,q/12.92,((q+.055)/1.055)**2.4)
def lin2s(q):q=np.clip(q,0,1);return np.where(q<=.0031308,q*12.92,1.055*q**(1/2.4)-.055)
out=[]
for n,p in patches.items():
 t=to_tile(p['quad']);Image.fromarray(np.round(np.clip(t,0,1)*255).astype('uint8')).save(O/f'{n}-rectified-source-private.png')
 # Remove broad photo illumination variation (uncontrolled overcast), retain actual texture and color. 
 lin=srgb2lin(t);med=np.median(lin.reshape(-1,3),axis=0);low=gaussian_filter(lin,sigma=(18,44,0),mode='reflect')
 detail=np.clip(lin/np.maximum(low,.02),.65,1.45);col=np.clip(med*detail,0,1)
 # Reflected 2×2 tile ensures continuous value at borders; no seam through mortar or copied plaques.
 def seamless(q):return np.concatenate([np.concatenate([q,q[:,::-1]],axis=1),np.concatenate([q[::-1],q[::-1,::-1]],axis=1)],axis=0)
 base=seamless(col);Y=detail@np.array([.2126,.7152,.0722]);height=np.clip(.5+(Y-1)*.60,.15,.85);height=seamless(gaussian_filter(height,.75));rough=seamless(np.clip(p['roughness']+.10*(1-Y),.35,.95))
 Image.fromarray(np.uint8(np.round(lin2s(base)*255))).save(O/f'{n}-basecolor-private.png')
 Image.fromarray(np.uint16(np.round(height*65535))).save(O/f'{n}-height-private.png')
 Image.fromarray(np.uint8(np.round(rough*255)),mode='L').save(O/f'{n}-roughness-private.png')
 out.append({'name':n,'sourceQuadPreview1200':p['quad'],'sourceMedianEncodedSRGB':np.median(t.reshape(-1,3),axis=0).tolist(),'sourceMedianSceneLinearApproxFromJPEG':med.tolist(),'basecolor':n+'-basecolor-private.png','height':n+'-height-private.png','roughness':n+'-roughness-private.png','textureRepeatM':[p['repeatM'][0]*2,p['repeatM'][1]*2],'physicalBumpStrengthM':p['bumpM'],'materialIdsPriorCP763':p['materialIds'],'roughnessBaseInferred':p['roughness'],'limits':'Source-derived texture variation with broad illumination normalization and reflected seamless tiling; color approximate, height/roughness inferred, no measured relief.'})
 print(n,out[-1]['sourceMedianEncodedSRGB'],out[-1]['sourceMedianSceneLinearApproxFromJPEG'])
(O/'commons166-close-materials-public.json').write_text(json.dumps({'sourcePage':'https://commons.wikimedia.org/wiki/File:Shanghai,_30_June_2024_(166).jpg','creator':'メイド理世','license':'CC BY-SA 4.0','licenseURL':'https://creativecommons.org/licenses/by-sa/4.0','sourceSHA256':hashlib.sha256((S/'commons-166-original.jpg').read_bytes()).hexdigest(),'maps':out,'limits':'Use world-coordinate planar/local material UV with physical repeat, not photo projection. No source-derived pixels in public GitHub. Existing brick-band geometry retained, source door metal not automatically applied to nonmatching panels.'},indent=2))
