"""Use actual licensed 2025 nighttime east-body illumination; local face
rectification against real corner observations and measured 3D facade.
No lamp/sky pixels in the upper wall, and no night image used as day albedo.
This is source radiance, not absolute photometry or independent validation."""
from pathlib import Path
import cv2,numpy as np,json
from PIL import Image
p=Path('quality-pilot-387');d=p/'customs-side-672';b=json.load(open(p/'customs-front-661/main-body-corners-671-private.json'));im=np.asarray(Image.open(p/'commons-walk-572/night-bund-2025.jpg').convert('RGB'));H0,W0=im.shape[:2];scale=np.array([W0/1200,H0/800]);W,H=640,420
# Front masonry top/bottom lines observed in the actual night photograph.
# Source clock registration is locally corrected by these four visible face
# corners; near ground and foreground lamps deliberately omitted.
corners=np.array([[211.0,441.5],[310.5,449.0],[311.0,525.5],[211.0,527.0]],'f4');src=corners*scale;dst=np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],'f4')
t=cv2.getPerspectiveTransform(src.astype('f4'),dst);rgb=cv2.warpPerspective(im,t,(W,H),flags=cv2.INTER_CUBIC);y,x=np.mgrid[:H,:W];u=(x+.5)/W;v=(y+.5)/H;alpha=np.clip(np.minimum.reduce([u,1-u,v,1-v])/.025,0,1)
# Avoid source bright white lamp bloom/occluders; warm gold illumination stays.
F=rgb.astype('f4')/255.;white=((F[...,0]>.8)&(F[...,1]>.75)&(F[...,2]>.68)).astype('u1');white=cv2.dilate(white,np.ones((13,13),'u1'));alpha*=np.clip(cv2.distanceTransform(1-white,cv2.DIST_L2,3)/7,0,1)
# A small lower-right near lamp overlap is deliberately transparent.
alpha*=1-np.clip((u-.92)/.06,0,1)*np.clip((v-.90)/.06,0,1)
# Align source window centers to seven measured physical strip axes. This is
# local rectification of actual appearance, not modification of the geometry.
fit=json.load(open(p/'customs-front-661/window-axes-662-private.json'));cen=fit['alongCenterM']+np.array([-2*fit['internalBaySpacingM']-fit['outerBaySpacingM'],-2*fit['internalBaySpacingM'],-fit['internalBaySpacingM'],0,fit['internalBaySpacingM'],2*fit['internalBaySpacingM'],2*fit['internalBaySpacingM']+fit['outerBaySpacingM']]);target=(cen-b['alongRangeM'][0])/(b['alongRangeM'][1]-b['alongRangeM'][0])*(W-1)
source=np.array([125,210,268,326,385,444,551]);xx=np.interp(np.arange(W),np.r_[0,target,W-1],np.r_[0,source,W-1]).astype('f4')
topy=(b['heightRangeM'][1]-fit['topY'])/(b['heightRangeM'][1]-b['heightRangeM'][0])*(H-1);bottomy=(b['heightRangeM'][1]-fit['bottomY'])/(b['heightRangeM'][1]-b['heightRangeM'][0])*(H-1);yy=np.interp(np.arange(H),[0,topy,bottomy,H-1],[0,18,397,H-1]).astype('f4');U,V=np.meshgrid(xx,yy)
rgb=cv2.remap(rgb,U,V,cv2.INTER_CUBIC);alpha=cv2.remap(alpha.astype('f4'),U,V,cv2.INTER_LINEAR);F=rgb.astype('f4')/255
Image.fromarray(np.dstack([rgb,(alpha*255).astype('u1')]),'RGBA').save(d/'east-body-night-680-rgba.png')
q=F[alpha>.8];rep={'source':'Ernest Jourdier, Bund at night Shanghai.jpg, 2025, CC BY 4.0 https://commons.wikimedia.org/wiki/File:Bund_at_night_Shanghai.jpg','sourceCornersAt1200':corners.tolist(),'alongRangeM':b['alongRangeM'],'heightRangeM':b['heightRangeM'],'visualSourceTexels':int((alpha>.8).sum()),'observedMedianSRGB':np.median(q,axis=0).tolist(),'limits':'One actual source, visible front upper body only. Local face rectification, inferred alternate sides and excluded near foreground. No independent night holdout.'}
(d/'east-body-night-680-report-private.json').write_text(json.dumps(rep,indent=2));print(rep)
