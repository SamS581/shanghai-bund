"""Fixed physical corrected-deck surface evaluation of actual reserve
renders, using the training-only gain coverage. No candidate tuning."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};D=json.load(open(R/'south-corrected-deck-spatial-albedo-private.json'));P0=json.load(open(R/'south-native-pavement-atlas-private.json'));center=np.asarray(D['center']);F=np.asarray(D['forward']);U=np.asarray(D['side']);plane=np.asarray(P0['plane'])
gain=np.asarray(Image.open(R/'south-corrected-deck-spatial-albedo-gain-private.png').convert('RGB')).astype(float)/255*D['encodingScale'];h,w=gain.shape[:2];sheet=Image.new('RGB',(960,440),'#222');draw=ImageDraw.Draw(sheet);out=[]
for j,i in enumerate((86,88)):
 q=cs[i];assert q['part']=='reserve';src=np.asarray(Image.open(R/f'{q["prefix"]}-reserve{i}-private.jpg').convert('RGB').resize((900,360))).astype(float)/255;a=np.asarray(Image.open(R/f'south-calibrated-stripes-{i}-prior-actual-private.png').convert('RGB')).astype(float)/255;b=np.asarray(Image.open(R/f'south-spatial-albedo-{i}-candidate-actual-private.png').convert('RGB')).astype(float)/255
 yy,xx=np.mgrid[:360,:900];ray=np.stack([((xx+.5)/.6-q['principal'][0])/q['focalPx'],((yy+.5)/.6-q['principal'][1])/q['focalPx'],np.ones_like(xx)],-1)@np.asarray(q['cameraFrame']);ray=ray[...,[0,2,1]]*[1,-1,1];c=C[i][[0,2,1]]*[1,-1,1];den=ray[...,2]-ray[...,:2]@plane[:2];num=(c[:2]-center)@plane[:2]+plane[2]+.07-c[2];t=np.divide(num,den,out=np.zeros_like(den),where=abs(den)>1e-8);P=c+t[...,None]*ray
 along=(P[...,:2]-center)@F;side=(P[...,:2]-center)@U;u=(along-D['startAlong'])/D['length']*w-.5;v=(side/D['width']+.5)*h-.5;gg=np.stack([map_coordinates(gain[:,:,k],[v,u],order=1,mode='constant',cval=1.)for k in range(3)],-1)
 valid=(t>0)&(t<35)&(u>0)&(u<w-1)&(v>0)&(v<h-1)&(abs(gg-1).mean(-1)>.035)
 # Exclude clearly saturated/nonstone source and prior pixels; remaining
 # neutral person pixels cannot be completely excluded.
 valid&=(src.mean(-1)>.23)&(src.mean(-1)<.86)&(src.max(-1)-src.min(-1)<.14)&(a.mean(-1)>.23)&(a.max(-1)-a.min(-1)<.18)
 assert valid.sum()>150
 e0=float(np.mean(abs(a[valid]-src[valid])));e1=float(np.mean(abs(b[valid]-src[valid])));o=dict(row=i,regionPixels=int(valid.sum()),priorError=e0,afterError=e1,reduction=1-e1/e0);out.append(o);print(o,flush=True)
 Y,X=np.where(valid);bbox=(max(X.min()-12,0),max(Y.min()-12,0),min(X.max()+13,900),min(Y.max()+13,360))
 for k,(lab,v0) in enumerate([('source',src),('prior',a),('physical spatial gain',b)]):
  x=Image.fromarray(np.uint8(np.clip(v0*255,0,255)));sheet.paste(x.crop(bbox).resize((320,190)),(k*320,j*220+20));draw.text((k*320+4,j*220+4),str(i)+' '+lab,fill='white')
sheet.save(R/'south-spatial-albedo-reserve-comparison-private.jpg',quality=93);(R/'south-spatial-albedo-reserve-metrics-private.json').write_text(json.dumps(out,indent=2))
