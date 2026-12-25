"""Extract real OSM shoreline and pedestrian paths outside walk limits.
Use actual geographic traces (not straight extrapolation), compare known
camera/lamp positions, identify visual-only context extension. No new
walkable space or scene geometry is asserted."""
from pathlib import Path
import xml.etree.ElementTree as ET,json,numpy as np
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parent;d=p/'endpoint-map-1039';nodes={};ways={}
for f in d.glob('*.osm'):
 root=ET.parse(f).getroot()
 for n in root.findall('node'):nodes[n.attrib['id']]=[(float(n.attrib['lon'])-121.48613468143118)*95183.2,(31.239699856274573-float(n.attrib['lat']))*111324.7]
 for w in root.findall('way'):ways[w.attrib['id']]=w
chosen=['71118583','909213000','909084827','745201533','178411796','744515516','744515517','744515518','1154862076','906417852','906417854']
rows=[]
for k in chosen:
 w=ways.get(k)
 if w is None:continue
 t={x.attrib['k']:x.attrib['v'] for x in w.findall('tag')};P=[nodes[n.attrib['ref']] for n in w.findall('nd') if n.attrib['ref'] in nodes]
 if len(P)<2:continue
 rows.append({'id':k,'tags':{k:v for k,v in t.items() if k in ('highway','surface','natural','leisure','name','area')},'xz':P})
water=np.array(next(q['xz'] for q in rows if q['id']=='71118583'));# only actual west-bank mapped vertices
# Determine the western shoreline crossing at a given z on polygon edges.
def shore(z):
 vals=[]
 for a,b in zip(water[:-1],water[1:]):
  if (a[1]<=z<b[1]) or (b[1]<=z<a[1]):vals.append(float(a[0]+(b[0]-a[0])*(z-a[1])/(b[1]-a[1])))
 return min(vals) if vals else float('nan')
paths=[np.array(next(q['xz'] for q in rows if q['id']==id)) for id in ['909213000','909084827','745201533']]
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);lamps=json.load(open(p/'rail-lamp-anchors-497.json'));L=[]
for a in lamps:
 if not a['name'].startswith('lamp pole'):continue
 c=(np.array(a['lo'])+a['hi'])/2;L.append([float(c[0]),float(-c[1])])
L=np.array(L);res=[]
for x,z in L:
 if z<E[0,0]+35 or z>E[-1,0]-35:res.append({'stationM':float(z),'measuredLampX':float(x),'mapWaterEdgeX':shore(z),'lampMinusMappedBankM':float(x-shore(z))})
bands=[]
for name,zs in [('north',np.arange(-386,E[0,0]+.1,2.)),('south',np.arange(E[-1,0],447,2.))]:
 for z in zs:
  edge=shore(z)
  if not np.isfinite(edge):continue
  vals=[]
  for P in paths:
   for a,b in zip(P[:-1],P[1:]):
    if min(a[1],b[1])<=z<max(a[1],b[1]):vals.append(float(a[0]+(b[0]-a[0])*(z-a[1])/(b[1]-a[1])))
  # Choose mapped pedestrian route closest to but on land west of water.
  # Some mapped center points encroach into water due data/date mismatch;
  # reject instead of inventing an exact path or forcing the bank.
  candidates=[x for x in vals if x<=edge+1.0 and edge-x<35]
  if not candidates:continue
  bands.append({'direction':name,'stationM':float(z),'mappedWaterEdgeX':edge,'mappedPedestrianX':max(candidates),'mapSetbackM':edge-max(candidates)})
out={'mapAttribution':'© OpenStreetMap contributors, ODbL 1.0, API 0.6 tiles Dec25 2026','wayGeometry':rows,'endpointLampMapComparison':res,'visualOnlyStations':bands,'limits':'Actual mapped traces with possible map/capture registration errors. No inferred walkable extension or exact rail/lamp locations; requires render and existing geometry audit before drawing.'}
(d/'endpoint-map-1039-public.json').write_text(json.dumps(out,indent=2));print('visual stations',len(bands),'lamp offsets',res)
# Map diagram with true equal scales; north at top.
W,H=570,1400;scale=1.55;X0=-80;Z0=-410;im=Image.new('RGB',(W,H),'#21313e');g=ImageDraw.Draw(im)
def pos(a):return ((a[0]-X0)*scale,(a[1]-Z0)*scale)
for q in rows:
 P=np.array(q['xz']);pts=[pos(a) for a in P];col='#50bff0' if q['id']=='71118583' else ('#32905c' if q['tags'].get('natural')=='wood' or q['tags'].get('leisure')=='park' else '#ecc86a')
 g.line(pts,fill=col,width=2)
g.line([pos((x,z)) for z,x,_,_ in E],fill='white',width=4)
for q in bands:g.ellipse((*[v-2 for v in pos((q['mappedPedestrianX'],q['stationM']))],*[v+2 for v in pos((q['mappedPedestrianX'],q['stationM']))]),fill='#f28e60')
g.text((7,8),'White: verified walk / orange: mapped visual-only continuation / blue: mapped water / yellow: OSM footpaths',fill='white');im.save(d/'endpoint-map-1039-proof-public.png')
