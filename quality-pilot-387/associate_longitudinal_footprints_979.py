"""Associate independently corroborated far longitudinal points with official
OSM mapped footprints. Do not infer an unseen building from a point cloud
alone. Conservative point-to-edge distances, independent anchor diversity
and actual footprint identity. OSM copyright contributors/ODbL 1.0."""
from pathlib import Path
import json,re,numpy as np
from scipy.spatial import cKDTree
from matplotlib.path import Path as PolygonPath
p=Path('quality-pilot-387');d=p/'longitudinal-map-979';a=p/'longitudinal-far-976'
elements={}
for f in sorted(d.glob('*-public.json')):
 if f.name.startswith('association'):continue
 m=json.load(open(f))
 for e in m.get('elements',[]):elements[e['type'],e['id']]=e
nodes={k[1]:v for k,v in elements.items() if k[0]=='node'};rows=[]
for (kind,i),e in elements.items():
 tags=e.get('tags',{})
 if kind!='way' or ('building' not in tags and 'building:part' not in tags) or tags.get('building') in ['no','roof','construction','shed','garage']:continue
 try:P=np.array([[(nodes[j]['lon']-121.48613468143118)*95183.2,(31.239699856274573-nodes[j]['lat'])*111324.7] for j in e['nodes']])
 except KeyError:continue
 if len(P)<4 or np.linalg.norm(P[0]-P[-1])>.2:continue
 P=P[:-1];area=.5*abs(np.sum(P[:,0]*np.roll(P[:,1],-1)-P[:,1]*np.roll(P[:,0],-1)))
 if area<50:continue
 def number(key):
  try:return float(re.match(r'^[0-9.]+',tags[key]).group())
  except:return None
 height=number('height');levels=number('building:levels')
 rows.append({'id':i,'name':tags.get('name:en') or tags.get('name'),'building':tags.get('building',tags.get('building:part')),'footprintXZ':P.tolist(),'areaM2':float(area),'heightTagM':height,'levelsTag':levels,'isPart':'building:part' in tags,'center':P.mean(0).tolist(),'radius':float(np.max(np.linalg.norm(P-P.mean(0),axis=1)))})
X=[];K=[];COL=[]
for j,f in enumerate(sorted(a.glob('*-depth-private.npz'))):
 z=np.load(f);mask=z['crossSupported'];yy,xx=np.where(mask);dep=z['depth'][yy,xx];C=z['C'];R=z['R'];F=float(z['F']);H,W=mask.shape;ray=np.stack(((xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)),axis=-1)
 X.append(C+(ray@R)*dep[:,None]);K.extend([j]*len(dep))
X=np.concatenate(X);K=np.array(K);pos=X[:,[0,2]];Z=np.array([r['center'] for r in rows]);tree=cKDTree(Z);dist,idx=tree.query(pos,k=min(len(rows),8))
best=np.full(len(X),np.inf);ID=np.full(len(X),-1,int)
for i,r in enumerate(rows):
 q=np.flatnonzero((idx==i).any(axis=1));P=np.asarray(r['footprintXZ']);v=pos[q]
 if not len(q):continue
 inside=PolygonPath(np.vstack((P,P[0])),closed=True).contains_points(v)
 A=P;B=np.roll(P,-1,axis=0);e=B-A;D=v[:,None,:]-A[None,:,:];t=np.clip(np.einsum('nki,ki->nk',D,e)/np.maximum(1e-9,np.sum(e*e,axis=1)),0,1);edgeD=np.linalg.norm(D-t[:,:,None]*e[None,:,:],axis=-1).min(1)
 # If inside, point-to-edge still meaningful because the samples describe
 # exposed surfaces. For inner building parts, match actual nearest facade.
 dd=edgeD+np.where(inside,0.,2.0);better=dd<best[q];best[q[better]]=dd[better];ID[q[better]]=i
names=(d/'packed-scene-building-names-private.txt').read_text() if (d/'packed-scene-building-names-private.txt').is_file() else ''
assert 'OBsolid' in names and len(names.splitlines())>1000, 'Packed inventory not ready'
candidate=[]
for i,r in enumerate(rows):
 q=(ID==i)&(best<12.)&(X[:,1]>5);tight=(ID==i)&(best<5.)&(X[:,1]>5)
 if q.sum()<8:continue
 yy=X[q,1];anchors=np.unique(K[q]);hi=float(np.percentile(yy,90));median=float(np.median(yy));top=(r['heightTagM'] or 0)-3.4 if r['heightTagM'] else None
 marker=re.search(r'\b'+str(r['id'])+r'\b',names) is not None
 q0={**r,'pointsWithin12m':int(q.sum()),'pointsWithin5m':int(tight.sum()),'anchorCount':len(anchors),'medianEdgeDistanceM':float(np.median(best[q])),'sampleHeight10_50_90M':[float(v) for v in np.percentile(yy,[10,50,90])],'existingPackedObjectNameHit':marker,'nominalTopM':top}
 q0['supportPerAnchor']=[int((q&(K==k)).sum()) for k in anchors]
 q0['strictMappedAssociation']=bool(q.sum()>=20 and tight.sum()>=8 and sum(x>=5 for x in q0['supportPerAnchor'])>=2 and median>12 and (top is None or hi<top+20) and (r['levelsTag'] is None or hi<r['levelsTag']*4.8+10));candidate.append(q0)
candidate.sort(key=lambda r:r['pointsWithin12m'],reverse=True)
out={'mapFootprints':len(rows),'crossSupportedSamples':len(X),'matchedWithin12m':int(((ID>=0)&(best<12.)&(X[:,1]>5)).sum()),'strictAssociations':sum(r['strictMappedAssociation'] for r in candidate),'strictPotentiallyMissing':sum(r['strictMappedAssociation'] and not r['existingPackedObjectNameHit'] for r in candidate),'rows':candidate,'limits':'Conservative geographic association, not verified height/top or absence from rendered world. Packed name scan is a hint only; check actual Blender scene overlap before any new model; OSM copyright contributors, ODbL 1.0.'}
(d/'association-979-public.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='rows'});print([(r['id'],r['name'],r['pointsWithin12m'],r['anchorCount'],r['existingPackedObjectNameHit'],r['heightTagM'],r['levelsTag'],r['sampleHeight10_50_90M'],r['strictMappedAssociation']) for r in candidate[:20]])
