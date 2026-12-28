"""Actual physical source-matched test of the probable CITIC tower. Training
and reserved source observations stay separate. Report raw and independent
two-landmark source registration corrections; not an exact building survey."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));M={int(i):v for i,v in Q['marks'].items()};off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};D=json.load(open(R/'west-dual-anchor-differential-private.json'));corr={int(i):v for i,v in D['corrections'].items()}
S=json.load(open(R/'west-lower-roof-shoulder-marks-private.json'));out=[];sheet=Image.new('RGB',(960,440),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate((44,88)):
 q=cs[i];assert q['part']=='reserve'
 src=np.asarray(Image.open(R/f"{q['prefix']}-{q['part']}{i}-private.jpg").convert('RGB').resize((900,360),Image.Resampling.LANCZOS)).astype(float)/255
 a=np.asarray(Image.open(R/f'western-citic-lower-{i}-prior-actual-private.png').convert('RGB')).astype(float)/255;b=np.asarray(Image.open(R/f'western-citic-lower-{i}-candidate-actual-private.png').convert('RGB')).astype(float)/255
 yy,xx=np.meshgrid(np.arange(360)+.5,np.arange(900)+.5,indexing='ij')
 # Forward calibrated source map: actual render nominal pixel locations
 # receive the corresponding independently registered source appearance.
 u=xx/.6+off[i][0];v=yy/.6+off[i][1];d=corr[i];w=(d['xMagnolia']-u)/(d['xMagnolia']-d['xClock']);u+=w*d['relativeDx'];v+=w*d['relativeDy'];u=.6*u-.5;v=.6*v-.5
 shift=np.stack([map_coordinates(src[:,:,k],[v,u],order=1,mode='nearest')for k in range(3)],-1)
 l,r,t=np.array(S[str(i)]['mark']);ul,ur,_=M[i][1];h=t+23
 mask=(u>.6*(l-2))&(u<.6*(r+2))&(v>.6*(t-4))&(v<.6*h)&((u<.6*(ul-1))|(u>.6*(ur+1)))
 raw=(xx>.6*(l-2))&(xx<.6*(r+2))&(yy>.6*(t-4))&(yy<.6*h)&((xx<.6*(ul-1))|(xx>.6*(ur+1)))
 def err(im,ref,ms):return float(np.mean(abs(im[ms]-ref[ms])))
 e0,e1=err(a,src,raw),err(b,src,raw);c0,c1=err(a,shift,mask),err(b,shift,mask)
 val=dict(row=i,part=q['part'],rawBefore=e0,rawAfter=e1,rawReduction=1-e1/e0,correctedBefore=c0,correctedAfter=c1,correctedReduction=1-c1/c0,pixels=int(mask.sum()))
 out.append(val);print(val,flush=True)
 x0,x1=int(.6*(l-80)),int(.6*(r+80));y0,y1=int(.6*(t-22)),int(.6*(t+100))
 for k,(lab,im) in enumerate([('source (independent anchor correction)',shift),('prior',a),('lower shoulder candidate',b)]):
  enc=Image.fromarray(np.uint8(np.clip(im*255,0,255)));sheet.paste(enc.crop((x0,y0,x1,y1)).resize((320,190)),(k*320,j*220+20));draw.text((k*320+4,j*220+4),str(i)+' '+lab,fill='white')
sheet.save(R/'western-citic-lower-actual-reserve-comparison-private.jpg',quality=94)
(R/'western-citic-lower-actual-reserve-metrics-private.json').write_text(json.dumps(out,indent=2))
