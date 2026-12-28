"""Independent actual image evaluation on fixed ground-stripe/neighbor ROI
defined from training-only fitted world-plan shapes and the actual deck."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};D=json.load(open(R/'south-pavement-physical-stripes-private.json'));P0=json.load(open(R/'south-native-pavement-atlas-private.json'));center=np.asarray(D['center']);F=np.asarray(D['forward']);U=np.asarray(D['side']);plane=np.asarray(P0['plane'])
QH=np.load(R/'south-native-visible-deck-height-private.npz');Z=QH['height'];vis=QH['visible'];inds=distance_transform_edt(~vis,return_distances=False,return_indices=True);filled=Z[tuple(inds)];interp=RegularGridInterpolator((QH['y'],QH['x']),filled,bounds_error=False,fill_value=np.nan);sheet=Image.new('RGB',(960,440),'#222');draw=ImageDraw.Draw(sheet);out=[]
for j,i in enumerate((86,88)):
 q=cs[i];assert q['part']=='reserve';im=Image.open(R/f'{q["prefix"]}-reserve{i}-private.jpg').convert('RGB').resize((900,360));src=np.asarray(im).astype(float)/255;a=np.asarray(Image.open(R/f'south-pavement-stripes-{i}-prior-actual-private.png').convert('RGB')).astype(float)/255;b=np.asarray(Image.open(R/f'south-pavement-stripes-{i}-candidate-actual-private.png').convert('RGB')).astype(float)/255
 yy,xx=np.mgrid[:360,:900];ray=np.stack([((xx+.5)/.6-q['principal'][0])/q['focalPx'],((yy+.5)/.6-q['principal'][1])/q['focalPx'],np.ones_like(xx)],-1)@np.asarray(q['cameraFrame']);ray=ray[...,[0,2,1]]*[1,-1,1];c=C[i][[0,2,1]]*[1,-1,1];den=ray[...,2]-ray[...,:2]@plane[:2];num=(c[:2]-center)@plane[:2]+plane[2]-c[2];t=np.divide(num,den,out=np.zeros_like(den),where=abs(den)>1e-8);P=c+t[...,None]*ray
 for _ in range(5):
  along=(P[...,:2]-center)@F;side=(P[...,:2]-center)@U;z=interp(np.stack([side,along],-1));new_t=np.divide(z-c[2],ray[...,2],out=np.full_like(t,np.nan),where=abs(ray[...,2])>1e-8);t=np.where(np.isfinite(new_t),new_t,t);P=c+t[...,None]*ray
 along=(P[...,:2]-center)@F;side=(P[...,:2]-center)@U;ch=src.max(-1)-src.min(-1);lum=src.mean(-1);valid=(np.abs(side)<D['width']/2-.2)&(t>0)&(t<35)&(lum>.23)&(lum<.88)&(ch<.14)&(along>D['startAlong'])&(along<D['startAlong']+D['length']);strip=np.zeros(lum.shape,bool);flank=strip.copy()
 for band in D['stripes']:
  dist=np.abs(along-band['centerM']-band['slope']*side);strip|=dist<band['widthM']/2+.08;flank|=(dist>band['widthM']/2+.15)&(dist<band['widthM']/2+.65)
 o={'row':i}
 for key,M in [('bands',valid&strip),('nearby',valid&(strip|flank))]:
  if M.sum()<150:continue
  e0=float(np.mean(abs(a[M]-src[M])));e1=float(np.mean(abs(b[M]-src[M])));o[key]=dict(priorError=e0,afterError=e1,reduction=1-e1/e0,pixels=int(M.sum()))
 out.append(o);print(o,flush=True)
 M=valid&(strip|flank)
 if M.sum():
  Y,X=np.where(M);bbox=(max(X.min()-12,0),max(Y.min()-12,0),min(X.max()+13,900),min(Y.max()+13,360))
  for k,(lab,v0) in enumerate([('source',src),('prior',a),('physical bands candidate',b)]):
   x=Image.fromarray(np.uint8(np.clip(v0*255,0,255)));sheet.paste(x.crop(bbox).resize((320,190)),(k*320,j*220+20));draw.text((k*320+4,j*220+4),str(i)+' '+lab,fill='white')
sheet.save(R/'south-pavement-stripes-reserve-comparison-private.jpg',quality=93);(R/'south-pavement-stripes-reserve-metrics-private.json').write_text(json.dumps(out,indent=2))
