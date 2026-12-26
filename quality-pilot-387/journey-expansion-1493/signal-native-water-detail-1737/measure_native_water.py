"""Native image-based estimates of apparent ripple scale on selected
approximate water datum; no claim of measured surface height/amplitude.
Water is nonrigid and individual wave phases must not be copied."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,gaussian_filter
O=Path(__file__).resolve().parent;J=O.parent;D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'))
f=np.array(cfg['targetXYZ'])-np.array(cfg['actualWalkingHeightCameraXYZ']);f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
waterY=-10.44;W,H,F=1800,1200,1200.;step=.05;N=160
# Visually unobstructed real training water only. No reserves or source fit to rendered candidates.
picks={63:[(170,850),(510,860),(650,900)],65:[(170,850),(500,850),(610,890)],67:[(170,965),(470,985),(655,1010)],69:[(160,970),(470,990),(650,1010)]}
def hit(i,x,y):
 v=f+(x+.5-W/2)/F*r+(H/2-y-.5)/F*u
 return C[i]+(waterY-C[i,1])/v[1]*v
def project(i,P):
 q=P-C[i];d=q@f
 return W/2+(q@r)/d*F-.5,H/2-(q@u)/d*F-.5
Xs,Ys=np.meshgrid((np.arange(N)+.5-N/2)*step,(np.arange(N)+.5-N/2)*step);rows=[]
for i,xy in picks.items():
 A=np.asarray(Image.open(O/f'native-water-source-{i}-private.jpg').convert('RGB'),np.float32)/255
 luma=A@np.array([.2126,.7152,.0722]);photo=Image.fromarray((A*255).astype('uint8'));dr=ImageDraw.Draw(photo)
 for x,y in xy:
  P=hit(i,x,y);forward=P-C[i];forward[1]=0;forward/=np.linalg.norm(forward);right=np.cross(forward,[0,1,0])
  V=P+Xs[...,None]*right+Ys[...,None]*forward;xx,yy=project(i,V)
  if (xx.min()<0 or xx.max()>=W-1 or yy.min()<0 or yy.max()>=H-1):continue
  # Each 8m crop remains in the left river region. Human/boat avoidance visually verified on full crop; 
  # reject a crop after projection if its bounding box approaches previously observed rails.
  maxY=950 if i in (63,65) else 1080
  if xx.min()<20 or xx.max()>800 or yy.min()<780 or yy.max()>maxY:continue
  im=map_coordinates(luma,(yy,xx),order=1,mode='nearest')
  px=np.linalg.norm(hit(i,x+1,y)-hit(i,x,y));py=np.linalg.norm(hit(i,x,y+1)-hit(i,x,y))
  # high-pass broad color and reflected vertical building streak; retain apparent fine wave contrast.
  hi=im-gaussian_filter(im,1.0/step)
  win=np.outer(np.hanning(N),np.hanning(N));S=np.abs(np.fft.fftshift(np.fft.fft2(hi*win)))**2
  fq=np.fft.fftshift(np.fft.fftfreq(N,step));fx,fy=np.meshgrid(fq,fq);rho=np.hypot(fx,fy)
  # avoid poorly sampled bands; practical 2.5-pixel limit, anisotropic resolution.
  good=(rho>=.45)&(rho<=6.)&(abs(fx)<=1/max(2.5*px,.2))&(abs(fy)<=1/max(2.5*py,.2))
  if not np.any(good) or S[good].sum()==0:continue
  weights=S[good];rr=rho[good];ord=np.argsort(rr);cum=np.cumsum(weights[ord])/weights.sum()
  med=float(np.interp(.5,cum,rr[ord]))
  angle=np.arctan2(fy[good],fx[good]);anis=abs(np.sum(weights*np.exp(2j*angle))/weights.sum())
  axis=float(np.angle(np.sum(weights*np.exp(2j*angle)))/2*180/np.pi)
  ss={'camera':i,'centerPixels':[x,y],'depthM':float(np.linalg.norm(P-C[i])),'crossSampleMPerImagePixel':float(px),'rangeSampleMPerImagePixel':float(py),'apparentMedianWavelengthM':1/med,'directionalConcentration':float(anis),'dominantLuminanceGradientAxisDegFromCameraCross':axis,'highPassLumaStdSRGB':float(np.std(hi)),'lumaMeanSRGB':float(im.mean()),'note':'Apparent luma texture, specular/reflection/geometry mixed; approximate plane and perspective sampling.'}
  rows.append(ss)
  dr.rectangle((int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())),outline=(255,200,0),width=4)
  Image.fromarray(np.uint8(np.clip((hi*.8+0.5)*255,0,255))).save(O/f'rectified-ripple-{i}-{x}-{y}-private.png')
 photo.resize((900,600)).save(O/f'water-patch-bounds-{i}-private.jpg',quality=92)
rep={'method':'8x8m approximate planar rectification, native perspective ray intersection with current inferred water datum; 5cm grid, view-dependent texture. All source photos are training-only. 2.5px sampling cutoff. 1m gaussian highpass suppresses broad reflection. Angular axis relative to each camera cross-direction, not actual wind.', 'waterDatumY':waterY,'patches':rows,'medianApparentWavelengthM':float(np.median([r['apparentMedianWavelengthM']for r in rows])) if rows else None,'medianLocalHighPassContrast':float(np.median([r['highPassLumaStdSRGB']for r in rows])) if rows else None,'limits':'Cannot separate actual waves from view-dependent reflected light. No amplitude, wind, fluid simulation or exact wave phase estimated. Use as qualitative spatial-scale and contrast check for newly authored procedural wave field.'}
(O/'native-water-ripple-aggregate-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
