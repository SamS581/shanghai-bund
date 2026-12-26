"""Identify missing intermediate skyline candidates using mapped footprints,
known camera registrations and visible roof bands. No images or holdout
pixels used to fit heights. Unknown height stays explicitly unknown."""
from pathlib import Path
import xml.etree.ElementTree as ET,json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227');r=ET.parse('recovery/queue-680/raffles-context-1246.osm').getroot();N={q.attrib['id']:(float(q.attrib['lon']),float(q.attrib['lat'])) for q in r.findall('node')};Q=json.load(open(p/'registration-1247-private.json'))['trainingViews'];rows=[]
def project(q,P):
 C=np.asarray(q['C']);R=np.asarray(q['R']);H,W=q['shape'];z=(P-C)@R.T
 return z[:,:2]/z[:,2,None]*q['F']+[W/2,H/2]
def fl(s):
 try:return float(str(s).replace('m','').strip())
 except:return None
for way in r.findall('way'):
 t={x.attrib['k']:x.attrib['v'] for x in way.findall('tag')};id=way.attrib['id']
 if not ('building' in t or 'building:part' in t):continue
 if not all(a.attrib['ref'] in N for a in way.findall('nd')):continue
 ll=np.array([N[a.attrib['ref']] for a in way.findall('nd')]);V=np.column_stack(((ll[:,0]-121.48613468)*95183.2,(31.23969986-ll[:,1])*111324.7));center=V.mean(0);area=abs(cv2.contourArea(V.astype('f4')))
 if area<250 or center[1]>-1150 or center[1]<-2100:continue
 if center[0]<1000 or center[0]>1750:continue
 # Height/levels are metadata, not direct measurements.
 h=fl(t.get('height'));levels=fl(t.get('building:levels'));guess=h if h is not None else levels*3.6 if levels is not None else None
 P=np.column_stack((V[:,0],np.full(len(V),0.),V[:,1]));uv=project(Q[0],P);x=float(np.median(uv[:,0]))
 if not 430<=x<=640:continue
 row={'way':id,'centerXZ':center.tolist(),'areaM2':area,'mappedHeightM':h,'mappedLevels':levels,'projectedXCenter':x,'candidateName':t.get('name:en') or t.get('name'),'heightGuessM':guess,'footprint':V.tolist()}
 if guess:
  top=P.copy();top[:,1]=guess-3.4;row['projectedRoofTraining']=[project(q,top).tolist() for q in Q]
 rows.append(row)
rows.sort(key=lambda x:(-(x['heightGuessM'] or 0),-x['areaM2']))
(p/'intermediate-masses-1258-private.json').write_text(json.dumps(rows,indent=2));print('candidates',len(rows))
for z in rows[:22]:print({k:v for k,v in z.items() if k not in ['footprint','projectedRoofTraining']})
# Overlay only known/level-informed roof candidates for training source inspection.
out=Image.open(p/(Q[0]['name']+'-private.png')).convert('RGB');dr=ImageDraw.Draw(out)
colors=['lime','yellow','cyan','magenta','orange','white']
for i,z in enumerate(rows[:14]):
 if 'projectedRoofTraining' not in z:continue
 uv=np.asarray(z['projectedRoofTraining'][0]);color=colors[i%len(colors)];dr.line([tuple(x) for x in uv],fill=color,width=2);cx,cy=uv.mean(0);dr.text((cx+2,cy-13),z['way'][-5:]+' '+str(round(z['heightGuessM'])),fill=color)
out.save(p/'intermediate-masses-1258-proof-private.jpg',quality=94)
