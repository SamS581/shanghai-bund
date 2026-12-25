"""Project mapped endpoint context onto calibrated training panoramas.
Shows actual map/capture alignment and where visual-only corridor begins.
No observed rail or unobserved ground claimed by map lines."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent;d=p/'endpoint-map-1039';f=p/'longitudinal-far-hires-1003';M=json.load(open(d/'endpoint-map-1039-public.json'));E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);poses=[x for x in json.load(open('capture/poses.json'))['poses'] if x['role']=='train'];Pav=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
def ground(x,z):
 zz=np.clip(z,E[0,0],E[-1,0]);a,b,c=Pav['planeYXZ'];y=a*x+b*zz+c
 for q in Pav['planeBands']:
  lo,hi=q['blendZ'];t=np.clip((zz-lo)/(hi-lo),0,1);t=t*t*(3-2*t);a,b,c=q['planeYXZ'];y=y*(1-t)+(a*x+b*zz+c)*t
 return y
def choose(z):return min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z))
cases=[('north',-185),('north',-150),('north',-100),('south',190),('south',235),('south',285)]
W,H=1280,640;F=W/(2*np.tan(np.deg2rad(49)));font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17);grid=Image.new('RGB',(W*2,H*3))
records=[]
for i,(direction,z0) in enumerate(cases):
 q=choose(z0);C=np.array(q['cameraLocalM']);sgn=-1 if direction=='north' else 1;fw=np.array([.42,.065,sgn*.905]);fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);I=Image.open(f/(direction+'-'+q['id']+'-crop-private.jpg')).convert('RGB');dr=ImageDraw.Draw(I)
 def project(seq,color,width=3):
  a=(np.asarray(seq)-C)@R.T;uv=a[:,:2]/np.maximum(a[:,2,None],.01)*F+[W/2,H/2]
  valid=(a[:,2]>4)&(uv[:,0]>=-100)&(uv[:,0]<=W+100)&(uv[:,1]>=-100)&(uv[:,1]<=H+100)
  for j in range(len(uv)-1):
   if valid[j] and valid[j+1]:dr.line([tuple(uv[j]),tuple(uv[j+1])],fill=color,width=width)
  return int(((a[:,2]>4)&(uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=0)&(uv[:,1]<H)).sum())
 st=[q for q in M['visualOnlyStations'] if q['direction']==direction];st=sorted(st,key=lambda q:q['stationM'])
 foot=np.array([[q['mappedPedestrianX'],ground(q['mappedPedestrianX'],q['stationM']),q['stationM']] for q in st]);bank=np.array([[q['mappedWaterEdgeX'],ground(q['mappedWaterEdgeX'],q['stationM']),q['stationM']] for q in st])
 countfoot=project(foot,'#ff9c35');countbank=project(bank,'#45d9ff')
 E2=E[::8];walk=np.array([[x,ground(x,z),z] for z,x,_,_ in E2]);project(walk,'#eeeeee',2)
 # Only proposed rail height, not calibrated rail location; offset relative bank
 # interpolated from the last two measured lamps on that end.
 offs=[r['lampMinusMappedBankM'] for r in M['endpointLampMapComparison'] if (r['stationM']<0)==(direction=='north')];offset=float(np.median(offs));rail=bank.copy();rail[:,0]+=offset;rail[:,1]+=1.2;project(rail,'#fa61c0',2)
 dr.text((6,6),f'{direction} training {C[2]:.1f}m | orange map footway / cyan bank / pink proposed rail / white captured path',font=font,fill='white',stroke_width=2,stroke_fill='black')
 grid.paste(I,(W*(i%2),H*(i//2)));records.append({'heading':direction,'cameraStationM':float(C[2]),'visibleMappedFootwayStations':countfoot,'visibleMappedBankStations':countbank,'illustrativeRailMapOffsetM':offset})
grid.save(d/'endpoint-projection-1041-private.jpg',quality=92)
(d/'endpoint-projection-1041-public.json').write_text(json.dumps({'views':records,'limits':'Calibrated training panorama projections only; endpoint grade held at approximate observed value. Pink is illustrative mapped rail height+offset, not measured extension geometry. No inferred walkability.'},indent=2));print(records)
