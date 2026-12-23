"""Extract actual dark promenade decking from Greg Zaal's CC0 2018 panorama.
Rectify a ground patch and remove broad coloured night lighting; appearance
is an approximate neutralized diffuse map, not measured calibrated BRDF."""
import sys,cv2,numpy as np
from PIL import Image
im=cv2.imread(sys.argv[1]);h,w=im.shape[:2];W,H=768,1024
# Approximate camera height and heading inferred from the Pearl Tower.
# The physical patch is 1.6m across and 2.4m along the board strips.
theta=-.14;tx,tz=np.sin(theta),np.cos(theta);nx,nz=tz,-tx
u=np.linspace(-.8,.8,W);v=np.linspace(-1.2,1.2,H);U,V=np.meshgrid(u,v)
X=3.3+U*nx+V*tx;Z=-1.9+U*nz+V*tz
a=np.arctan2(Z,X);x=((a/(2*np.pi)+.585)%1)*w;y=(.5+np.arctan2(1.65,np.hypot(X,Z))/np.pi)*h
patch=cv2.remap(im,x.astype('float32'),y.astype('float32'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
# Remove low-frequency coloured illumination (wet 2018 night exposure).
l=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype(float)+5.;base=cv2.GaussianBlur(l,(0,0),45);relative=np.clip(l/np.maximum(base,8),.52,1.64)
# Preserve the source board joints and wood-grain relief, neutral warm grey.
rgb=np.clip(relative[:,:,None]*np.array([93,85,75])[None,None,:],0,255).astype('uint8')
Image.fromarray(rgb).save('public/materials/bund-photo-deck.webp',quality=93,method=6)
light=cv2.GaussianBlur(relative.astype('float32'),(0,0),.85)
dx=cv2.Sobel(light,cv2.CV_32F,1,0,ksize=3)*.65;dy=cv2.Sobel(light,cv2.CV_32F,0,1,ksize=3)*.65
N=np.stack([-dx,dy,np.ones_like(dx)],2);N/=np.linalg.norm(N,axis=2,keepdims=True)
Image.fromarray(np.uint8(np.clip((N*.5+.5)*255,0,255))).save('public/materials/bund-photo-deck-normal.webp',quality=94,method=6)
print('Actual photo-ground patch with estimated scale 1.6 x 2.4 m.')
