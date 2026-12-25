"""Rebuild 463 depth/identity only where corrected actual north joint geometry
changes visible nearest surface. Exact original source-camera shader constants,
actual mesh pass indexes, preserve unaffected original depth/ID bytes. No
held-out photo input. Subset geometry only; actual trial required."""
import json,numpy as np,struct,subprocess
from pathlib import Path
from PIL import Image
p=Path(__file__).resolve().parent/'north-context-1016';d=p/'joint-bank-1091';out=d/'updated-visibility-1100';out.mkdir(exist_ok=True);G=json.load(open(p/'actual-north-context-1029-private.json'));C=json.load(open(d/'geometry-1091-private.json'));I=json.load(open(d/'actual-pass-indices-1100-private.json'));nodes=json.load(open(p/'active-projector-1090/indexed-graph-1092-private.json'))['nodes'];source=p/'active-projector-1090';tri=[];cameras=[];changed=set(int(k) for k in C)
for id,o in enumerate(G):
 z=C.get(str(id),o);V=np.asarray(z['V'],np.float32)
 for f in z['F']:
  for j in range(1,len(f)-1):tri.append((V[f[0]],V[f[j]],V[f[j+1]],id))
for j,n in enumerate(nodes):
 name=n.get('image','')
 if name.startswith('north-city-') and '-depth' not in name and '-id' not in name:
  val=lambda q:q['inputs'][1]['default'];O=np.asarray(val(nodes[j-13]),dtype='f4')[[0,2,1]]*[1,1,-1];R=np.asarray([val(nodes[j-k]) for k in (12,11,10)],dtype='f4')[:,[0,2,1]]*[1,1,-1];f=float(val(nodes[j-7]))*640;cameras.append((O.astype('f4'),R.astype('f4'),f))
H=W=640;F=cameras[0][2];ip=out/'raster.in';op=out/'raster.out'
with open(ip,'wb') as f:
 f.write(struct.pack('iiiif',len(tri),len(cameras),W,H,F))
 for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
 for O,R,_ in cameras:f.write(O.tobytes()+R.tobytes())
subprocess.run(['/tmp/raster-city-975',str(ip),str(op)],check=True);yy,xx=np.mgrid[:H,:W];factor=np.sqrt(1+((xx+.5-W/2)/F)**2+((yy+.5-H/2)/F)**2);ids=np.array([I.get(x['object'],0) for x in G],dtype='i4');changedPass=ids[list(changed)];assert np.all(changedPass>0) and len(set(changedPass))==len(changedPass),changedPass;rows=[]
with open(op,'rb') as f:
 for k in range(len(cameras)):
  j=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);z=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W);newDist=z*factor;valid=(j>=0)&(z<1e10);newId=np.where(valid,ids[np.maximum(j,0)],0);a=np.asarray(Image.open(source/f'north-city-{k}-depth.png-private.bin').convert('RGB')).copy();b=np.asarray(Image.open(source/f'north-city-{k}-id.png-private.bin').convert('RGB')).copy();oldD=(a[...,0].astype('i4')*256+a[...,1])*3500/65535;oldId=b[...,0].astype('i4')*256+b[...,1];oldAffected=np.isin(oldId,changedPass);newAffected=np.isin(j,list(changed));replace=oldAffected|(newAffected&((newDist<oldD+2)|(oldId==0)));q=np.uint16(np.clip(np.round(newDist/3500*65535),0,65535));q=np.where(valid,q,0).astype('u2');a[...,0]=np.where(replace,q>>8,a[...,0]);a[...,1]=np.where(replace,q&255,a[...,1]);b[...,0]=np.where(replace,newId>>8,b[...,0]);b[...,1]=np.where(replace,newId&255,b[...,1]);Image.fromarray(a).save(out/f'north-city-{k}-1100-depth.png');Image.fromarray(b).save(out/f'north-city-{k}-1100-id.png');rows.append({'sourceIndex':k,'replacedPixels':int(replace.sum()),'oldChangedId':int(oldAffected.sum()),'newChangedObject':int(newAffected.sum()),'unaffectedBytesPreserved':True})
(out/'report-1100-public.json').write_text(json.dumps({'rows':rows,'limits':'Source visibility recomputation for corrected geometry subset; outside changed visibility original bytes retained. Actual source semantic alpha gate still separate. Not a measured depth survey.'},indent=2));print(rows,flush=True)
