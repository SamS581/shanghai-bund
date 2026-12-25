"""Check nested mapped twin tower footprints vs surrounding complex mass.
Train-only exact subset raster, sweep lower wrapper cap and paired roof
height within independent sparse stereo height range; no reserve used."""
import numpy as np,json,subprocess,struct
from pathlib import Path
p=Path(__file__).resolve().parent/'north-context-1016';d=p/'geometry-audit-1061';out=d/'twin-1075';out.mkdir(exist_ok=True)
G=json.load(open(p/'actual-north-context-1029-private.json'));V=[q for q in json.load(open(p/'views-1016-private.json')) if q['role']=='train'];H,W=V[0]['shape'];F=V[0]['F']
ids={k:next(i for i,q in enumerate(G) if k in q['object']) for k in ('189037696','446937834','446937836')}
static=[];targets=[]
for i,o in enumerate(G):
 v=np.asarray(o['V'],np.float32);F0=[]
 for f in o['F']:
  for j in range(1,len(f)-1):F0.append((f[0],f[j],f[j+1]))
 if i in ids.values():targets.append((i,v,F0))
 else:
  for a,b,c in F0:static.append(v[a].tobytes()+v[b].tobytes()+v[c].tobytes()+struct.pack('i',i))
cameras=b''.join(np.array(q['C'],np.float32).tobytes()+np.array(q['R'],np.float32).tobytes() for q in V)
rawStatic=b''.join(static)
masks=[]
for q in V:
 a=np.load(d/(q['name']+'-raster-1061-private.npz'));masks.append((a['ids'],a['sky'],a['building']))
def raster(wrapperTop,twinTop):
 tri=[]
 for i,v,faces in targets:
  a=v.copy()
  if i==ids['189037696']:a[:,1]=np.minimum(a[:,1],wrapperTop)
  else:
   top=a[:,1].max();a[a[:,1]>top-.1,1]=twinTop
  for x,y,z in faces:tri.append(a[x].tobytes()+a[y].tobytes()+a[z].tobytes()+struct.pack('i',i))
 f1=out/'sweep-input-private.bin';f2=out/'sweep-output-private.bin'
 f1.write_bytes(struct.pack('iiiif',len(static)+len(tri),len(V),W,H,F)+rawStatic+b''.join(tri)+cameras)
 subprocess.run(['/tmp/raster-city-975',str(f1),str(f2)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
 rows=[]
 with open(f2,'rb') as f:
  for q,(base,sky,build) in zip(V,masks):
   ID=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);dep=f.read(W*H*4)
   region=np.isin(base,list(ids.values()))|np.isin(ID,list(ids.values()))
   old=base>=0;new=ID>=0
   rows.append({'case':q['name'],'oldSkyFalse':int((region&sky&old).sum()),'newSkyFalse':int((region&sky&new).sum()),'oldBuildingOverlap':int((region&build&old).sum()),'newBuildingOverlap':int((region&build&new).sum())})
 sky0=sum(r['oldSkyFalse'] for r in rows);sky=sum(r['newSkyFalse'] for r in rows);b0=sum(r['oldBuildingOverlap'] for r in rows);b=sum(r['newBuildingOverlap'] for r in rows)
 score=2*(sky-sky0)+(b0-b)
 return {'wrapperTopM':wrapperTop,'twinTopM':twinTop,'score':score,'skyChange':sky-sky0,'buildingOverlapChange':b-b0,'rows':rows}
results=[]
for wt in [35.,55.,85.,118.4]:
 for tt in [105.4,115.,120.,124.]:
  r=raster(wt,tt);results.append(r);print(wt,tt,r['score'],r['skyChange'],r['buildingOverlapChange'],flush=True)
best=min(results,key=lambda q:q['score']);rep={'objects':{k:G[i]['object'] for k,i in ids.items()},'testedCandidates':len(results),'bestTrainingCandidate':best,'limits':'Subset exact raster on frozen training geometry. Nested footprints may describe complex and towers, sparse stereo heights approximate. No reserve evaluation or actual scene change yet.'}
(out/'twin-sweep-1075-public.json').write_text(json.dumps(rep,indent=2));(out/'all-candidates-1075-private.json').write_text(json.dumps(results,indent=2));print('BEST',best,flush=True)
