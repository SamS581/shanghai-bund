"""Native source-only rectilinear preview from original 360 photos.
No rendered 3D claim. Train-only samples; never access reserved colors
for preview/fit. Image projection uses camera local panorama directions.
"""
import numpy as np,json,math
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/journey-expansion-1493');d=p/'original-panoramas-1497';out=p/'capture-proof-1503';out.mkdir(exist_ok=True)
T=json.load(open(d/'predeclared-roles-1497-private.json'));seqs=sorted({q['sequence']for q in T});w,h=360,240
u,v=np.meshgrid((np.arange(w)+.5-w/2)/(w/2),(np.arange(h)+.5-h/2)/(w/2));ray=np.stack([u,-v,-np.ones_like(u)],-1);ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
proof=Image.new('RGB',(4*w,6*(h+23)),'#20282c');g=ImageDraw.Draw(proof);rows=[];i=0
for seq in seqs:
 q=sorted([x for x in T if x['sequence']==seq and x['role']=='train-candidate'],key=lambda x:x['sourceIndex'])
 for a in (q[len(q)//4],q[3*len(q)//4]):
  f=d/(a['id']+'.jpg')
  if not f.exists():continue
  with Image.open(f)as im:
   im=im.convert('RGB');im.thumbnail((3840,1920));I=np.asarray(im);H,W=I.shape[:2]
  for j in range(4):
   ang=j*math.pi/2;c=math.cos(ang);s=math.sin(ang);x=ray[...,0]*c-ray[...,2]*s;z=ray[...,0]*s+ray[...,2]*c;y=ray[...,1];sx=np.rint((np.arctan2(x,-z)%(2*math.pi))*W/(2*math.pi)-.5).astype(int)%W;sy=np.clip(np.rint((.5-np.arcsin(y)/math.pi)*H-.5).astype(int),0,H-1);proof.paste(Image.fromarray(I[sy,sx]),(j*w,i*(h+23)))
  g.text((5,i*(h+23)+h+4),f"Native source {seq[:5]} frame {a['sourceIndex']} | four local views | November 2026 | Mapillary CC BY-SA 4.0",fill='white');rows.append({'sequence':seq,'sourceIndex':a['sourceIndex'],'role':a['role'],'id':a['id']});i+=1
proof=proof.crop((0,0,4*w,i*(h+23)));proof.save(out/'journey-native-sources-1503-private.jpg',quality=93);(out/'preview-1503-public.json').write_text(json.dumps({'sourceTrainCameraCount':i,'sourceRectilinearViewCount':i*4,'limits':'Actual independently acquired source photos rectilinearly reprojected; not an actual 3D render. No withheld photo used.'},indent=2))
