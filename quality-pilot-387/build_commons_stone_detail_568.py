"""Real high-resolution stone texture style from an unobstructed CC0 daytime
photo, rectified at 5mm/texel and cropped inside the light paving band. Not
a scene-location texture or a full photo backdrop. Preserve photo tonal
variation and actual grout lines; relative de-illumination and seamless
overlap remove low-frequency exposure gradients and discontinuities."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
cv2.setNumThreads(1);p=Path('quality-pilot-387/commons-day-568');r=json.load(open(p/'sample1-report.json'));L=json.load(open(p/'tile-lattice-568-report.json'))['samples'][0]['u'];a=L['pitchM'];phase=L['phase']
# Five measured-width columns, only light stone away from the broad dark band.
u0=(-2+phase)*a;extentU=5*a;v0=9.05;extentV=2.30;res=.005
W=int(round(extentU/res));H=int(round(extentV/res));u=u0+(np.arange(W)+.5)*extentU/W;v=v0+(np.arange(H)+.5)*extentV/H;U,V=np.meshgrid(u,v)
I=np.array(Image.open(p/'walkway-2019-1.jpg').convert('RGB'));h,w=I.shape[:2];c=np.array([w/2,h/2]);fx=w*24/36;N=np.asarray(r['planeNormal']);R=np.asarray(r['right']);F=np.asarray(r['forward']);P=N*1.60+U[...,None]*R+V[...,None]*F
uv=P[...,:2]/P[...,2:3]*fx+c;A=cv2.remap(I,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).astype(float)/255.
assert A.mean()>.42 and A.mean()<.76
# Linear reflectance ratio; broad overcast/exposure trend removed at ~1m.
lin=np.where(A<=.04045,A/12.92,((A+.055)/1.055)**2.4);g=lin@np.array([.2126,.7152,.0722]);base=gaussian_filter(lin,(H/9,W/9,0),mode='reflect');ratio=np.clip(lin/np.maximum(base,.08),.62,1.38)
# Overlap across tile boundaries. Blend opposite edges over only ~5cm on U,
# ~10cm on V so the real interior slabs and seam pattern are retained.
def seam(a,n,axis):
 b=np.swapaxes(a,axis,0).copy();N=len(b)
 # Both edges use the same cross-faded boundary pixel; inside fade to original.
 t=np.linspace(0,.5,n)
 for j,w in enumerate(t):
  x=b[j].copy();y=b[N-1-j].copy();b[j]=x*(.5+w)+y*(.5-w);b[N-1-j]=y*(.5+w)+x*(.5-w)
 return np.swapaxes(b,0,axis)
ratio=seam(seam(ratio,12,1),18,0)
# Physical seam bump: central groove around the independently confirmed
# vertical joints. Transverse texture evidence retained in albedo, but not
# invented as a regular geometric lattice. Shallow relative micrograin only.
dist=abs((U/a-phase+.5)%1-.5)*a;groove=np.exp(-.5*(dist/.0075)**2);ridge=np.clip((gaussian_filter(g,2.)-g)/.18,0,1)
height=np.clip(.5-.43*groove-.04*ridge,.0,1);height=seam(seam(height,12,1),18,0)
# Encoding with multiplier 2 in non-color linear texture: 0.5 = identity.
Image.fromarray(np.uint8(np.clip(ratio*.5,0,1)*255+.5)).save(p/'stone-relative-568.png');Image.fromarray(np.uint8(height*255+.5)).save(p/'stone-height-568.png');Image.fromarray(np.uint8(A*255+.5)).save(p/'actual-crop-568.jpg',quality=94)
rep={'extentM':[extentU,extentV],'textureSize':[W,H],'texelM':[extentU/W,extentV/H],'measuredRepeatWidthApproxM':a,'sourceCropUV':[u0,v0,u0+extentU,v0+extentV],'actualPhotoAreaM2':extentU*extentV,'linearRatioPercentiles':np.percentile(ratio,[1,10,50,90,99]).tolist(),'limits':'CC0 overcast source actual stone, relative reflectance and physical shallow vertical grout only. No measured transverse regularity assumed. Tileable material style, not exact position-specific reflectance.'};(p/'stone-detail-568-report.json').write_text(json.dumps(rep,indent=2));print(rep)
