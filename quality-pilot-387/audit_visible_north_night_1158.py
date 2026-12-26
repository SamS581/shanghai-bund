"""Identify actual modeled north-bank objects visible from the two virtual
night walking directions. Export prior 1029 fixed geometry to exact CPU
rasterizer, no photo inference. Compare to actual framebuffer, but raster
does not include nearer scene occluders; labels are candidate identity only.
"""
from pathlib import Path
import numpy as np,json,struct,subprocess
from PIL import Image,ImageDraw,ImageFont
p=Path('quality-pilot-387');d=p/'north-night-context-1158';d.mkdir(exist_ok=True);G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'));tri=[]
for i,o in enumerate(G):
 P=np.array(o['V'],'f4')
 for f in o['F']:
  for j in range(1,len(f)-1):tri.append((P[f[0]],P[f[j]],P[f[j+1]],i))
cases=[('magnolia-eye-night',[710,130,-1289]),('central-north-night',[110,9,-620]),('north-eye-night',[110,9,-620])];V=[];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);M=json.load(open('release382/Full-scene/scene-manifest.json'))
def gy(x,z):
 a,b,c=M['pavement']['planeYXZ'];g=a*x+b*z+c
 for q in M['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);g=g*(1-t)+(a*x+b*z+c)*t
 return g
for k,T in cases:
 z=55. if k.startswith('central') else -175.;x=float(np.interp(z,E[:,0],E[:,1]))+.6;C=np.array([x,gy(x,z)+1.65,z]);fw=np.array(T)-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);W=768;H=512;f=W/(2*np.tan(np.deg2rad(35)));V.append({'case':k,'C':C,'R':R,'W':W,'H':H,'f':f})
ip=d/'raster.in';op=d/'raster.out'
with ip.open('wb') as f:
 f.write(struct.pack('ii',len(tri),len(V)))
 for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
 for q in V:f.write(q['C'].astype('f4').tobytes()+q['R'].astype('f4').tobytes()+struct.pack('iiffff',q['W'],q['H'],q['f'],q['f'],q['W']/2,q['H']/2))
subprocess.run(['/tmp/raster-calibrated-1107',str(ip),str(op)],check=True);rows=[];proof=Image.new('RGB',(768*2,len(V)*540),'#222');dr=ImageDraw.Draw(proof);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',16)
with op.open('rb') as f:
 for j,q in enumerate(V):
  W,H=q['W'],q['H'];ids=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);z=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W);vis=ids>=0;counts=np.bincount(ids[vis],minlength=len(G));top=np.argsort(counts)[::-1][:22];canvas=np.zeros((H,W,3),'u1');RNG=np.random.default_rng(1158);colors=RNG.integers(60,240,(len(G),3),'u1');canvas[vis]=colors[ids[vis]];img=Image.fromarray(canvas);D=ImageDraw.Draw(img);objects=[]
  for i in top:
   if counts[i]<40:continue
   y,x=np.where(ids==i);cx,cy=np.median(x),np.median(y);text=str(i);D.text((cx,cy),text,fill='white',stroke_width=2,stroke_fill='black',font=font);o=G[i];P=np.array(o['V']);objects.append({'objectId':int(i),'object':o['object'],'visiblePixelsModeledNorthOnly':int(counts[i]),'centerWorldM':np.mean(P,0).tolist(),'boundsM':[P.min(0).tolist(),P.max(0).tolist()],'pixelBBox':[int(x.min()),int(y.min()),int(x.max()),int(y.max())]})
  image=p/'magnolia-night-1135-actual/base'/(q['case']+'-oidn.png')
  if not image.is_file() and q['case']=='north-eye-night':image=p/'joint-day-1110-actual/base/north-eye-night-oidn.png'
  if image.is_file():proof.paste(Image.open(image).convert('RGB').resize((W,H)),(0,j*540))
  proof.paste(img,(W,j*540));dr.text((4,j*540+515),q['case']+' actual baseline (if available)',fill='white',font=font);dr.text((W+4,j*540+515),'Modeled northern bank only, ID labels',fill='white',font=font);rows.append({'case':q['case'],'objects':objects})
proof.save(d/'night-object-1158-proof-private.jpg',quality=94);(d/'night-object-1158-public.json').write_text(json.dumps({'cases':rows,'limits':'Model-only north geometry visibility, not exact integrated scene depth. IDs are candidate visible building identities; no actual real-world photo matching asserted.'},indent=2));print([(q['case'],[(x['objectId'],x['object'],x['visiblePixelsModeledNorthOnly']) for x in q['objects'][:10]]) for q in rows])
