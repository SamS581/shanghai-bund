"""Fixed projected physical façade ROI in two wholly reserved views. Report
before/after raw and independently anchor-corrected source color error."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};D=json.load(open(R/'west-dual-anchor-differential-private.json'));corr={int(i):v for i,v in D['corrections'].items()};M=json.load(open(R/'northern-proxy-native-uv-atlas-private.json'))['faces'];out=[];sheet=Image.new('RGB',(960,440),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate((44,88)):
 q=cs[i];assert q['part']=='reserve';src=np.asarray(Image.open(R/f'{q["prefix"]}-reserve{i}-private.jpg').convert('RGB').resize((900,360))).astype(float)/255;a=np.asarray(Image.open(R/f'northern-proxy-native-uv-{i}-prior-actual-private.png').convert('RGB')).astype(float)/255;b=np.asarray(Image.open(R/f'northern-proxy-native-uv-{i}-candidate-actual-private.png').convert('RGB')).astype(float)/255
 roi=Image.new('L',(900,360));d=ImageDraw.Draw(roi)
 for k,f in M.items():
  vs=np.asarray(f['vertices'])[:,[0,2,1]]*[1,1,-1];vv=(vs-C[i])@np.array(q['cameraFrame']).T
  if np.any(vv[:,2]<2):continue
  uv=(np.array(q['principal'])+q['focalPx']*vv[:,:2]/vv[:,2,None])*.6;d.polygon([tuple(v)for v in uv],fill=255)
 M0=np.asarray(roi)>0;yy,xx=np.meshgrid(np.arange(360)+.5,np.arange(900)+.5,indexing='ij');raw=M0&(yy>85)&(yy<200)&(src.mean(-1)>.13)&(src.mean(-1)<.83)&~((src[...,0]>.64)&(src[...,0]-src[...,2]>.13));u=xx/.6+off[i][0];v=yy/.6+off[i][1];dd=corr[i];w=(dd['xMagnolia']-u)/(dd['xMagnolia']-dd['xClock']);u+=w*dd['relativeDx'];v+=w*dd['relativeDy'];u=.6*u-.5;v=.6*v-.5;shift=np.stack([map_coordinates(src[:,:,k],[v,u],order=1,mode='nearest')for k in range(3)],-1);mask=M0&(yy>85)&(yy<200)&(shift.mean(-1)>.13)&(shift.mean(-1)<.83)&~((shift[...,0]>.64)&(shift[...,0]-shift[...,2]>.13));assert mask.sum()>100
 def err(im,ref,ms):return float(np.mean(abs(im[ms]-ref[ms])))
 e0,e1=err(a,src,raw),err(b,src,raw);c0,c1=err(a,shift,mask),err(b,shift,mask);val=dict(row=i,rawBefore=e0,rawAfter=e1,rawReduction=1-e1/e0,correctedBefore=c0,correctedAfter=c1,correctedReduction=1-c1/c0,pixels=int(mask.sum()));out.append(val);print(val,flush=True)
 Y,X=np.where(mask);bbox=(max(X.min()-14,0),max(Y.min()-15,0),min(X.max()+15,900),min(Y.max()+16,360))
 for k,(lab,im) in enumerate([('source (anchor correction)',shift),('prior',a),('physical façade candidate',b)]):
  enc=Image.fromarray(np.uint8(np.clip(im*255,0,255)));sheet.paste(enc.crop(bbox).resize((320,190)),(k*320,j*220+20));draw.text((k*320+4,j*220+4),str(i)+' '+lab,fill='white')
sheet.save(R/'northern-proxy-native-uv-actual-reserve-comparison-private.jpg',quality=94);(R/'northern-proxy-native-uv-actual-reserve-metrics-private.json').write_text(json.dumps(out,indent=2))

