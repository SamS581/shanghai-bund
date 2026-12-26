"""Multi-source approximate terminal facade identification. Exact projected
visibility of current mapped building faces under four 1171 camera estimates.
Only opt-in candidate surfaces with repeat support, not a reconstructed scan.
Special source morphology is curved glazed walls with whole luminous mullions."""
import json,numpy as np,struct,subprocess
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-night-context-1158';G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'));Q=json.load(open(d/'terminal-1171-pose-private.json'))['rows'];ids=[188,189,190,191,193,194];tri=[];faces={}
for i,o in enumerate(G):
 P=np.array(o['V'],'f4')
 for j,f in enumerate(o['F']):
  fid=i*1000+j
  for k in range(1,len(f)-1):tri.append((P[f[0]],P[f[k]],P[f[k+1]],fid))
  if i in ids:
   A=P[f];L=np.max(np.linalg.norm(A[:,None,[0,2]]-A[None,:,[0,2]],axis=2));height=np.ptp(A[:,1])
   if len(f)==4 and height>10 and L>7:
    # Frontier candidate fixed vertex indices and measured vertical plane.
    faces[fid]={'objectId':i,'object':o['object'],'face':j,'widthM':float(L),'heightM':float(height),'cornersWorld':A.tolist(),'vertexIndices':f,'views':[]}
ip=d/'terminal-1173-face.in';op=d/'terminal-1173-face.out'
with ip.open('wb') as f:
 f.write(struct.pack('ii',len(tri),len(Q)))
 for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
 for q in Q:f.write(np.array(q['C'],'f4').tobytes()+np.array(q['R'],'f4').tobytes()+struct.pack('iiffff',q['W'],q['H'],q['focal'],q['focal'],q['W']/2,q['H']/2))
subprocess.run(['/tmp/raster-calibrated-1107',str(ip),str(op)],check=True)
with op.open('rb') as f:
 for q in Q:
  W,H=q['W'],q['H'];idmap=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);f.read(W*H*4);mask=Image.new('L',(W,H));dr=ImageDraw.Draw(mask)
  for poly in q['brightPolys']:dr.polygon(poly,fill=255)
  M=np.asarray(mask)>0
  for k,r in faces.items():
   visible=(idmap==k);v=int(visible.sum());a=int((M&visible).sum())
   if v>12:r['views'].append({'source':q['index'],'visiblePx':v,'overlapPx':a,'fraction':a/v})
rows=[]
for k,r in faces.items():
 valid=[q for q in r['views'] if q['overlapPx']>=25 and q['fraction']>=.20]
 if len(valid)<2:continue
 r['supportViews']=len(valid);r['totalOverlapPx']=sum(q['overlapPx'] for q in valid);r['meanSupportFraction']=float(np.mean([q['fraction'] for q in valid]));rows.append(r)
rows.sort(key=lambda r:(r['supportViews'],r['totalOverlapPx']),reverse=True)
# 192 is an OSM upper-storey connection: min_level7 of 8. Old generic
# geometry incorrectly extrudes it to grade; keep this separate, don't
# add luminous facade until independently validated.
rep={'faces':rows,'limits':'Approximate source camera fit and manual bright region masks; repeated overlap indicates candidate river-facing surfaces, not exact geometric registration. Exclude uncertain structures and roof/base occlusion. Curvature/pitch/lighting estimated from photos.'}
(d/'terminal-1173-surface-private.json').write_text(json.dumps(rep,indent=2));pub={'faces':[{k:q[k] for k in ('objectId','object','face','widthM','heightM','supportViews','totalOverlapPx','meanSupportFraction')} for q in rows],'limits':rep['limits']};(d/'terminal-1173-surface-public.json').write_text(json.dumps(pub,indent=2));print(json.dumps(pub,indent=2))
