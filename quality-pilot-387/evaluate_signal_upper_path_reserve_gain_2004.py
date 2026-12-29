"""Fixed training-defined world gain coverage evaluated at exact independent
source cameras. Exclude clearly nonstone pixels; neutral people/occlusion
differences remain an acknowledged limit."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs=json.load(open(R/'upper-path-reserve-cameras-private.json'));A={d['row']:d for d in json.load(open(R/'connected-upper-path-section-audit-private.json'))['sections']};D=json.load(open(R/'upper-path-spatial-gain-atlas-private.json'));g=np.asarray(Image.open(R/'upper-path-spatial-gain-atlas-private.png').convert('RGB')).astype(float)/255*D['encodingScale'];gh,gw=g.shape[:2];lo=np.array(D['worldMin']);hi=np.array(D['worldMax']);out=[];sheet=Image.new('RGB',(960,len(cs)*215),'#222');draw=ImageDraw.Draw(sheet)
for j,q in enumerate(cs):
 assert q['part']=='reserve';key=q['key'];i=q['row'];d=A[q['section']];center=np.array(d['center']);F=np.array(d['forward']);U=np.array(d['side']);p=np.array(d['visiblePlane']);b0=np.asarray(Image.open(R/f'upper-path-reserve-{key}-source-private.jpg').convert('RGB')).astype(float)/255;a=np.asarray(Image.open(R/f'upper-path-reserve-{key}-prior-actual-private.png').convert('RGB')).astype(float)/255;b=np.asarray(Image.open(R/f'upper-path-reserve-{key}-candidate-actual-private.png').convert('RGB')).astype(float)/255;h,w=a.shape[:2];yy,xx=np.mgrid[:h,:w];local=np.stack([(xx+.5-q['principal'][0])/q['focalPx'],(yy+.5-q['principal'][1])/q['focalPx'],np.ones_like(xx)],-1);ray=(local@np.asarray(q['cameraFrame']))[...,[0,2,1]]*[1,-1,1];cam=C[i][[0,2,1]]*[1,-1,1];slope=p[0]*F+p[1]*U;den=ray[...,2]-ray[...,:2]@slope;num=(cam[:2]-center)@slope+p[2]-cam[2];t=np.divide(num,den,out=np.zeros_like(den),where=abs(den)>1e-8);P=cam+t[...,None]*ray;along=(P[...,:2]-center)@F;side=(P[...,:2]-center)@U
 uv=(P[...,:2]-lo)/(hi-lo);u=uv[...,0]*gw-.5;v=uv[...,1]*gh-.5;gg=np.stack([map_coordinates(g[:,:,k],[v,u],order=1,mode='constant',cval=1.)for k in range(3)],-1)
 valid=(t>0)&(t<35)&(abs(along)<6.5)&(abs(side)<4.2)&(abs(gg-1).mean(-1)>.035)&(b0.mean(-1)>.22)&(b0.mean(-1)<.86)&(b0.max(-1)-b0.min(-1)<.17)&(a.mean(-1)>.22)&(a.max(-1)-a.min(-1)<.20)
 if valid.sum()<100:out.append(dict(row=i,regionPixels=int(valid.sum()),qualified=False));continue
 e0=float(np.mean(abs(a[valid]-b0[valid])));e1=float(np.mean(abs(b[valid]-b0[valid])));o=dict(row=i,section=q['section'],regionPixels=int(valid.sum()),priorError=e0,afterError=e1,reduction=1-e1/e0,qualified=True);out.append(o);print(o,flush=True)
 Y,X=np.where(valid);bbox=(max(X.min()-12,0),max(Y.min()-12,0),min(X.max()+13,w),min(Y.max()+13,h))
 for k,(lab,col) in enumerate([('source',b0),('prior',a),('physical spatial gain',b)]):
  pic=Image.fromarray(np.uint8(np.clip(col*255,0,255)));sheet.paste(pic.crop(bbox).resize((320,190)),(k*320,j*215+20));draw.text((k*320+4,j*215+4),str(i)+' '+lab,fill='white')
sheet.save(R/'upper-path-spatial-gain-reserve-comparison-private.jpg',quality=93);(R/'upper-path-spatial-gain-reserve-metrics-private.json').write_text(json.dumps(out,indent=2))
