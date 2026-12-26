"""Audit nine current 4032px perspective source candidates against mapped
Raffles/AIA fixed geometry. No held-out colors sampled; raw provider poses
may need independent calibration. Overlay identifies visible lower tower
faces suitable for daytime material, not a new photoreal render."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214');d=p/'aia-raffles-day-1287';Q=json.load(open(d/'manifest-private.json'));q=p/'lot91-1227';R=json.load(open(q/'raffles-1246-private.json'));A=json.load(open(q/'intermediate-tower-1260-private.json'));models={'AIA':(A['footprint'],A['roofY']),'East':(R['east'],R['topY']),'West':(R['west'],R['topY'])};colors={'AIA':'lime','East':'cyan','West':'orange'};rows=[];proof=Image.new('RGB',(1500,400*3),'#222')
for i,q0 in enumerate(Q):
 m=q0['metadata'];lon,lat=m['computed_geometry']['coordinates'];C=np.array([(lon-121.48613468)*95183.2,m.get('computed_altitude',1.6),(31.23969986-lat)*111324.7]);rot=cv2.Rodrigues(np.array(m['computed_rotation']))[0]@np.array([[1,0,0],[0,0,-1],[0,1,0]]);intr=m['camera_parameters'];f,k1,k2=intr;im=Image.open(d/q0['file']).convert('RGB');im.thumbnail((500,375));W,H=im.size;g=ImageDraw.Draw(im)
 def project(V,y):
  V=np.array(V);P=np.column_stack([V[:,0],np.full(len(V),y),V[:,1]]);A=(P-C)@rot.T;good=A[:,2]>4;xy=A[...,:2]/np.maximum(A[:,2,None],1);r=(xy*xy).sum(-1);xy*=1+(k1*r+k2*r*r)[:,None];return xy*f*W+[W/2,H/2],good
 for name,(V,top) in models.items():
  rings=[]
  for h in [-3.4,40,85,130,top]:rings.append(project(V,h))
  for k,(u,good) in enumerate(rings):
   for j in range(len(u)):
    l=(j+1)%len(u)
    if good[j] and good[l] and np.max(abs(u[[j,l]]))<5000:g.line([tuple(u[j]),tuple(u[l])],fill=colors[name],width=1)
   if k and all(good):
    j=len(u)//2;z=u.mean(0);g.text(tuple(z),name+' '+str(round([-3.4,40,85,130,top][k])),fill=colors[name])
  u,ok=rings[1];v,ok2=rings[-1]
  for j in range(len(u)):
   if ok[j] and ok2[j] and max(np.max(abs(u[j])),np.max(abs(v[j])))<5000:g.line([tuple(u[j]),tuple(v[j])],fill=colors[name],width=1)
 rows.append({'id':q0['id'],'role':q0['role'],'target':q0['target'],'cameraWorldM':C.tolist(),'R':rot.tolist(),'cameraParameters':intr,'size':[m['width'],m['height']]})
 x=i%3*500;y=i//3*400;proof.paste(im,(x,y));ImageDraw.Draw(proof).text((x+4,y+377),q0['id']+' '+q0['role'],fill='white')
proof.save(d/'projection-audit-1288-private.jpg',quality=94);(d/'projection-views-1288-private.json').write_text(json.dumps(rows,indent=2));print(len(rows))
