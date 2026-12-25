"""Extend missing north-Bund (Hongkou) context using bounded official OSM
map exports and official CC BY4.0 CNBH 10m height raster. Preserve named
OSM height/levels and fit only corroborated multi-reference stereo candidates
with reserved-reference checks. No invented exact building survey."""
import hashlib,json,math,re,xml.etree.ElementTree as ET,cv2,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt
p=Path('quality-pilot-387');d=p/'osm-north-461';la,lo=json.load(open('bund-repo/data/bund-osm.json'))['origin'];e=111320*math.cos(math.radians(la));n=111125
def xy(a,b):return [(b-lo)*e,(la-a)*n]
def tags(w):return {a.attrib['k']:a.attrib['v'] for a in w.findall('tag')}
def num(v):
 try:return float(re.match(r'^([0-9]+(?:\.[0-9]+)?)',v).group(1))
 except Exception:return None
nodes={};ways={};counts=[]
for f in sorted(d.glob('box*.osm')):
 root=ET.parse(f).getroot();nodes.update({x.attrib['id']:xy(float(x.attrib['lat']),float(x.attrib['lon'])) for x in root.findall('node')})
 for w in root.findall('way'):ways[w.attrib['id']]=(tags(w),[q.attrib['ref'] for q in w.findall('nd')])
 for rel in root.findall('relation'):
  t=tags(rel)
  if not (t.get('building') or t.get('building:part') or t.get('natural')=='water'):continue
  for mem in rel.findall('member'):
   key=mem.attrib.get('ref')
   if mem.attrib.get('role')=='outer' and key in ways:
    a,b=ways[key];ways[key]=({**a,**t},b)
 counts.append({'file':f.name,'nodes':len(root.findall('node')),'ways':len(root.findall('way')),'sha256':hashlib.file_digest(open(f,'rb'),'sha256').hexdigest()})
assert len(counts)==2
old=json.load(open(p/'context-406.json'))['buildings']+json.load(open(p/'osm-extent-432/buildings-433.json'))['buildings'];known={b['id'] for b in old};step=2.;origin=np.array([-500.,-2300.]);shape=(901,1401);prior=np.zeros(shape,'u1');water=np.zeros(shape,'u1')
def poly(r):return np.rint((np.asarray(r)-origin)/step).astype('i4')
for b in old:
 cv2.fillPoly(prior,[poly(b['ring'])],1)
# Exact previous official Huangpu polygon plus actual local OSM water shapes.
root=ET.parse(p/'shoreline-430/river-way-71118583.osm').getroot();dn={q.attrib['id']:xy(float(q.attrib['lat']),float(q.attrib['lon'])) for q in root.findall('node')};r0=[dn[q.attrib['ref']] for q in root.find('way').findall('nd')];cv2.fillPoly(water,[poly(r0)],1)
raw=[]
for key,(t,nd) in ways.items():
 if len(nd)<4 or nd[0]!=nd[-1] or any(q not in nodes for q in nd[:-1]):continue
 r=np.asarray([nodes[q] for q in nd[:-1]]);mid=r.mean(0);x,z=mid
 if t.get('natural')=='water' or t.get('waterway')=='riverbank' or t.get('water') in ('river','canal','lake','pond','reservoir'):cv2.fillPoly(water,[poly(r)],1)
 if not (t.get('building') not in ('no',None) or t.get('building:part') not in ('no',None)):continue
 if key in known or not (-275<x<2075 and -2075<z<-690):continue
 area=float(abs(np.dot(r[:,0],np.roll(r[:,1],-1))-np.dot(r[:,1],np.roll(r[:,0],-1)))*.5)
 if not 30<area<100000:continue
 h=num(t.get('height'));lev=num(t.get('building:levels'));source='OSM mapped height' if h else 'OSM levels estimate' if lev else 'conservative unmeasured default'
 h=h or (lev*3.4 if lev else 12.);raw.append({'id':key,'ring':np.round(r,2).tolist(),'height':float(np.clip(h,3,450)),'heightSource':source,'source':source,'name':t.get('name:en',t.get('name','')),'areaM2':round(area,1)})
rows=[];occ=prior.copy();rejected={'duplicate':0,'water':0}
for b in sorted(raw,key=lambda q:(q['heightSource']!='OSM mapped height',-q['height'])):
 a=poly(b['ring']);lo0=a.min(0);hi=a.max(0);x0,y0=lo0;x1,y1=hi+1
 if x0<0 or x1>shape[1] or y0<0 or y1>shape[0]:continue
 m=np.zeros((y1-y0,x1-x0),'u1');cv2.fillPoly(m,[a-lo0],1);N=max(int(m.sum()),1)
 if (water[y0:y1,x0:x1]&m).sum()/N>.65:rejected['water']+=1;continue
 if (occ[y0:y1,x0:x1]&m).sum()/N>.90:rejected['duplicate']+=1;continue
 occ[y0:y1,x0:x1]|=m;rows.append(b)
# Independent raster estimate for unknown low/midrise.
f=d/'height.xyz';rasterCells=0;rasterValid=0;maxRaster=0
if f.exists() and f.stat().st_size>1000:
 a=np.loadtxt(f);X=np.stack([(a[:,0]-lo)*e,(la-a[:,1])*n],-1);V=a[:,2];rasterCells=len(V);g=np.isfinite(V)&(V>0)&(V<255);X=X[g];V=V[g];rasterValid=len(V);maxRaster=float(V.max());tree=cKDTree(X)
 for b in rows:
  if b['heightSource']!='conservative unmeasured default':continue
  r=np.asarray(b['ring']);mid=r.mean(0);rad=np.max(np.linalg.norm(r-mid,axis=1))+5;ix=tree.query_ball_point(mid,rad);inside=[i for i in ix if cv2.pointPolygonTest(r.astype('f4'),tuple(X[i]),False)>=0]
  if not inside:
   dis,i=tree.query(mid)
   if dis<8:inside=[i]
  if inside:b['height']=round(max(3,float(np.median(V[inside]))),1);b['heightSource']=b['source']='CNBH-10m 2020 estimate'
# Cross-supported direct north stereo, reserve deterministic subset of
# independent original reference cameras, candidate threshold conservative.
im=np.zeros(shape,'i4')
for i,b in enumerate(rows,1):cv2.fillPoly(im,[poly(b['ring'])],i)
di,nearidx=distance_transform_edt(im==0,return_indices=True);near=im[tuple(nearidx)]
P=[];cams=[];held=[]
D=p/'dense-north-460';meta=json.load(open(D/'metrics.json'))
for k,b in enumerate(meta['referenceViews']):
 q=np.load(D/(b['id']+'-east.npz'));a=q['world'][q['valid']&(q['agree']>=2)];P.append(a);cams.append(np.full(len(a),k,'i2'));held.append(np.full(len(a),k%4==1))
P=np.concatenate(P);cams=np.concatenate(cams);held=np.concatenate(held);xy0=np.rint((P[:,[0,2]]-origin)/step).astype('i4');g=(xy0[:,0]>=0)&(xy0[:,0]<shape[1])&(xy0[:,1]>=0)&(xy0[:,1]<shape[0]);P=P[g];cams=cams[g];held=held[g];xy0=xy0[g];ids=near[xy0[:,1],xy0[:,0]];dist=di[xy0[:,1],xy0[:,0]]*step;changes=[]
for i,b in enumerate(rows,1):
 if b['heightSource']=='OSM mapped height':continue
 flag=(ids==i)&(dist<12)&(P[:,1]>8)&(P[:,1]<450);tr=flag&~held;te=flag&held
 if tr.sum()<35 or te.sum()<10 or len(np.unique(cams[tr]))<3 or len(np.unique(cams[te]))<2:continue
 h0=float(np.percentile(P[tr,1],90));h1=float(np.percentile(P[te,1],90));h=min(h0,h1)+3.4
 if abs(h0-h1)>max(12,.15*h) or h<b['height']+8:continue
 changes.append({'id':b['id'],'oldHeightM':b['height'],'heightM':round(h,1),'fitPoints':int(tr.sum()),'reservedPoints':int(te.sum()),'fitViews':int(len(np.unique(cams[tr]))),'reservedViews':int(len(np.unique(cams[te])))})
 b['height']=round(h,1);b['heightSource']=b['source']='multireference northern stereo candidate'
# Ground cells follow exact OSM water polygons, then merge land run rectangles
# in requested extract. Source geometry not inferred beyond acquisition box.
land=[];stride=5
for z in np.arange(-2050,-700,stride):
 xs=np.arange(-250,2050,stride);ij=np.rint((np.stack([xs,np.full_like(xs,z)],1)+stride/2-origin)/step).astype(int);g=water[ij[:,1],ij[:,0]]==0
 q=np.flatnonzero(np.diff(np.r_[False,g,False].astype('i1')))
 for j,k in zip(q[::2],q[1::2]):land.append([float(xs[j]),float(z),float(xs[k-1]+stride),float(z+stride)])
cnt={k:sum(b['heightSource']==k for b in rows) for k in sorted(set(b['heightSource'] for b in rows))}
rep={'source':'OpenStreetMap contributors ODbL 1.0 official map endpoint; CNBH-10m Wanben Wu CC BY4.0 DOI 10.5281/zenodo.7923866','sourceURLs':['https://api.openstreetmap.org/api/0.6/map?bbox='+f.read_text().strip() for f in sorted(d.glob('box*.txt'))],'extracts':counts,'mappedFootprints':len(rows),'heightSourceCounts':cnt,'topTaggedHeights':[{'name':b['name'],'heightM':b['height']} for b in rows if b['heightSource']=='OSM mapped height' and b['height']>100],'stereoCandidateHeights':changes,'rasterCells':rasterCells,'rasterValidCells':rasterValid,'rasterValidMaxM':maxRaster,'landRunRectangles':len(land),'rejected':rejected,'limits':'Actual OSM outlines and tagged heights, 2020 ML low/midrise estimate or explicitly approximate defaults; reserved-reference stereo height estimates tentative. Terrain derived from fetched OSM water polygon at 5m grid, approximate elevation and dock details.'}
(d/'buildings.json').write_text(json.dumps({'buildings':rows,'landRectangles':land,'report':rep},indent=2));(d/'report.json').write_text(json.dumps(rep,indent=2));print(rep)
