"""Uncalibrated night photography appearance evidence, not a photometric calibration.
Four training photos and two entire local reserve photos. Independently chosen stone/sky ROIs.
Pixel coordinates in 500x375 review thumbnail; native pixels sampled at equivalent coordinates.
"""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-day-night-source-audit-1689/acquired-lighting-private';O=J/'signal-night-reference-ranges-1821';O.mkdir(exist_ok=True)
rows=[
('1103424258337184','train',(242,290,318,332),(165,330,228,365),(205,40,285,95),(290,135,345,155)),
('1195599919340007','train',(147,271,218,301),(200,335,270,365),(190,38,270,95),(330,135,375,156)),
('1356157619574529','train',(224,290,280,322),(94,317,145,345),(190,38,266,95),(305,130,352,153)),
('812503328459109','train',(250,260,326,286),(165,328,220,360),(190,38,270,95),(315,132,355,155)),
('1114101040567092','reserve',(222,247,272,269),(150,312,237,349),(200,38,270,95),(305,128,353,150)),
('1383524103208155','reserve',(344,315,407,357),(119,327,173,352),(192,38,265,95),(318,136,365,155)),
]
def stats(a):
 y=a@np.array([.2126,.7152,.0722]);return {'medianY8':float(np.median(y)),'Y8p10p90':np.percentile(y,[10,90]).tolist(),'medianRGB8':np.median(a,axis=0).tolist(),'n':len(a)}
def run(f,box,neutral=False):
 im=Image.open(f).convert('RGB');W,H=im.size;q=[round(v*(W/500 if i%2==0 else H/375)) for i,v in enumerate(box)];x=np.asarray(im.crop(q),float).reshape(-1,3)
 if neutral:
  x=x[(x.max(1)-x.min(1)<44)&(x.mean(1)<200)]
 return stats(x)
allout=[];mont=Image.new('RGB',(1500,812),'#222222');d=ImageDraw.Draw(mont)
for i,(id,role,lit,shadow,sky,horizon) in enumerate(rows):
 f=A/f'night-{id}.jpg';img=Image.open(f).convert('RGB');im=img.resize((500,375));x=i%3*500;y=i//3*406;mont.paste(im,(x,y+25));d.text((x+5,y+5),f'{role} {i}',fill='white');records={}
 for box,name,col in [(lit,'litPaving','#f9d648'),(shadow,'darkerPaving','#4bb7ff'),(sky,'upperSky','#ff80c7'),(horizon,'lowerSky','#83ff8d')]:
  d.rectangle((x+box[0],y+25+box[1],x+box[2],y+25+box[3]),outline=col,width=2)
  records[name]=run(f,box,'Paving'in name)
 allout.append({'role':role,'index':i,'samples':records})
mont.save(O/'night-roi-review-private.jpg',quality=91)
def ranges(role):
 a=[x for x in allout if x['role']==role];out={}
 for k in ['litPaving','darkerPaving','upperSky','lowerSky']:
  v=[q['samples'][k]['medianY8']for q in a];out[k]={'range': [float(min(v)),float(max(v))],'median':float(np.median(v))}
 return out
report={'limits':'Nearby 2025 photos approximately 44–48m from pilot; unknown camera exposure and tone curve; independent local image-role partition, not geometrically registered, no absolute lux or radiometric measurements. Handpicked fixed stone and unobstructed sky regions; possible residual shadows/moving objects. Relative appearance guidance only.','trainingRanges':ranges('train'),'reserveRanges':ranges('reserve'),'rows':allout}
(O/'night-photometric-ranges-public.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
