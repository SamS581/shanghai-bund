"""Integrate three bounded official OSM API map extracts beyond the old
central skyline. Preserve actual mapped footprints, tags/provenance; reject
duplicate/in-water footprints. Fit height only when frozen stereo and
reserved reference maps agree. Missing height remains explicit estimate."""
import json,xml.etree.ElementTree as ET,math,re,numpy as np,cv2
from scipy.ndimage import distance_transform_edt
from pathlib import Path
p=Path('quality-pilot-387');d=p/'osm-extent-432';origin=np.array(json.load(open('bund-repo/data/bund-osm.json'))['origin']);la,lo=origin;e=111320*math.cos(math.radians(la));n=111125
def xy(a,b):return [(b-lo)*e,(la-a)*n]
def num(v):
 if not v:return None
 try:return float(re.match(r'^([0-9]+(?:\.[0-9]+)?)',v).group(1))
 except Exception:return None
def tags(x):return {a.attrib['k']:a.attrib['v'] for a in x.findall('tag')}
existing=json.load(open(p/'context-406.json'))['buildings'];known={q['id'] for q in existing};rb=np.asarray(json.load(open(p/'shoreline-430/banks.json'))['rows']);worldOrigin=np.array([200.,-1800.]);step=2.;shape=(1801,1601)
def poly(r):return np.rint((np.asarray(r)-worldOrigin)/step).astype('i4')
mask=np.zeros(shape,'u1')
for q in existing:
 if q['bank']=='east':cv2.fillPoly(mask,[poly(q['ring'])],1)
ways={};nodes={};counts=[]
for f in sorted(d.glob('*.osm')):
 root=ET.parse(f).getroot();nodes.update({q.attrib['id']:xy(float(q.attrib['lat']),float(q.attrib['lon'])) for q in root.findall('node')})
 for w in root.findall('way'):ways[w.attrib['id']]=(tags(w),[q.attrib['ref'] for q in w.findall('nd')])
 for rel in root.findall('relation'):
  t=tags(rel)
  if not t.get('building'):continue
  for mem in rel.findall('member'):
   if mem.attrib.get('role')=='outer' and mem.attrib.get('ref') in ways:
    old,nd=ways[mem.attrib['ref']];ways[mem.attrib['ref']]=({**old,**t},nd)
 counts.append({'file':f.name,'nodes':len(root.findall('node')),'ways':len(root.findall('way'))})
rows=[];rejected={'knownId':0,'duplicateFootprint':0,'insideRiver':0,'invalid':0}
for key,(t,nd) in ways.items():
 if not t.get('building') or t.get('building')=='no':continue
 if key in known:rejected['knownId']+=1;continue
 if len(nd)<4 or nd[0]!=nd[-1] or any(x not in nodes for x in nd):rejected['invalid']+=1;continue
 r=np.asarray([nodes[x] for x in nd[:-1]]);center=r.mean(0);x,z=center;area=float(abs(np.dot(r[:,0],np.roll(r[:,1],-1))-np.dot(r[:,1],np.roll(r[:,0],-1)))*.5)
 # Only actual mapped east-bank land in these bounded regions.
 if not (700<x<3250 and -1350<z<1550 and 28<area<100000):continue
 if x<np.interp(z,rb[:,0],rb[:,2])+2:rejected['insideRiver']+=1;continue
 a=poly(r);lo0=a.min(0);hi=a.max(0);W,H=(hi-lo0+1).tolist()
 if min(W,H)<1:continue
 local=np.zeros((H,W),'u1');cv2.fillPoly(local,[a-lo0],1);x0,y0=lo0;x1,y1=hi+1
 if x0<0 or y0<0 or x1>shape[1] or y1>shape[0]:continue
 before=mask[y0:y1,x0:x1];overlap=(before&local).sum()/max(local.sum(),1)
 if overlap>.20:rejected['duplicateFootprint']+=1;continue
 cv2.fillPoly(mask,[a],1)
 h=num(t.get('height'));levels=num(t.get('building:levels'));source='OSM mapped height' if h else 'OSM levels estimate' if levels else 'default low context estimate'
 h=h or (levels*3.4 if levels else 12.);h=float(np.clip(h,3,450))
 rows.append({'id':key,'bank':'east','ring':np.round(r,2).tolist(),'height':h,'heightSource':source,'source':source,'name':t.get('name:en',t.get('name','')),'building':t.get('building'),'areaM2':round(area,1)})
# Assign unambiguous depth-supported heights only on newly mapped footprint
# and nearby (<6m) points, each fifth reference map reserved.
im=np.zeros(shape,'i4')
for i,b in enumerate(rows,1):cv2.fillPoly(im,[poly(b['ring'])],i)
dist,idx=distance_transform_edt(im==0,return_indices=True);nearest=im[tuple(idx)];D=p/'dense-city-410';meta=json.load(open(D/'metrics.json'));P=[];cam=[]
for k,q in enumerate(meta['referenceViews']):
 f=np.load(D/(q['id']+'-east.npz'));ok=f['valid']&(f['agree']>=2);a=f['world'][ok];P.append(a);cam.append(np.full(len(a),k,'i2'))
P=np.concatenate(P);cam=np.concatenate(cam);q=np.rint((P[:,[0,2]]-worldOrigin)/step).astype('i4');ok=(q[:,0]>=0)&(q[:,0]<shape[1])&(q[:,1]>=0)&(q[:,1]<shape[0]);P=P[ok];cam=cam[ok];q=q[ok];b=nearest[q[:,1],q[:,0]];di=dist[q[:,1],q[:,0]]*step;hold=cam%5==2;changed=[]
for i,a in enumerate(rows,1):
 if a['heightSource']!='default low context estimate':continue
 flag=(b==i)&(di<6)&(P[:,1]>8)&(P[:,1]<450);fit=flag&~hold;test=flag&hold
 if fit.sum()<55 or test.sum()<12 or len(np.unique(cam[fit]))<4 or len(np.unique(cam[test]))<2:continue
 h0=float(np.percentile(P[fit,1],88));h1=float(np.percentile(P[test,1],88))
 if abs(h0-h1)>15 or min(h0,h1)<14:continue
 h=round(min(h0,h1)+3,1);a['height']=h;a['source']=a['heightSource']='independent multiview stereo height estimate';changed.append({'id':a['id'],'heightM':h,'fitPoints':int(fit.sum()),'reservedPoints':int(test.sum())})
sourceCounts={k:sum(a['heightSource']==k for a in rows) for k in sorted({a['heightSource'] for a in rows})};report={'source':'OpenStreetMap contributors ODbL 1.0, official API map three bounded extracts','sourceURLs':['https://api.openstreetmap.org/api/0.6/map?bbox=121.494010,31.245819,121.509770,31.251399','https://api.openstreetmap.org/api/0.6/map?bbox=121.494010,31.226202,121.513447,31.233851','https://api.openstreetmap.org/api/0.6/map?bbox=121.504516,31.233401,121.517650,31.245999'],'extractCounts':counts,'addedFootprints':len(rows),'heightSourceCounts':sourceCounts,'reservedStereoHeightFits':changed,'rejected':rejected,'limits':'Actual mapped geographic footprints. Height tags as mapped, levels approximate, missing heights conservative defaults or verified multi-reference stereo estimates. No exact building survey.'};(d/'buildings.json').write_text(json.dumps({'buildings':rows,'report':report},indent=2));print(report,flush=True)
