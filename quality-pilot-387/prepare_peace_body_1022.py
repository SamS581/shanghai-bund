"""Native calibrated training crops and actual scene wire overlays for the
Peace Hotel main mass, to establish which façade planes require rebuilding."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parent;out=p/'peace-body-1022';out.mkdir(exist_ok=True);poses=json.load(open('capture/poses.json'))['poses'];G=[x for x in json.load(open(p/'west-context-959-faces-private.json')) if '177998986' in x['object']]
T=np.array([-84.,27.,-154.]);W,H=1200,1000;F=1140.;Y,X=np.mgrid[:H,:W].astype('f4');rays=np.stack(((X+.5-W/2)/F,(Y+.5-H/2)/F,np.ones_like(X)),axis=-1)
rows=[]
for role,zs in [('train',[-195,-175,-155,-135,-115,-95,-75]),('holdout',[-182,-143,-83])]:
 grid=Image.new('RGB',(W*2,H*((len(zs)+1)//2)),'#222');overlay=grid.copy()
 for i,z in enumerate(zs):
  q=min([q for q in poses if (q['role']=='train')==(role=='train')],key=lambda q:abs(q['cameraLocalM'][2]-z));C=np.array(q['cameraLocalM']);fw=T-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);ray=rays@R@np.array(q['rotationCameraToWorld']);ray/=np.linalg.norm(ray,axis=-1,keepdims=True);u=np.mod(np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi
  sid=q['id'];im=np.array(Image.open(Path('native-route-'+role)/(sid+'.jpg')).convert('RGB'));h,w=im.shape[:2];a=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);name=f'{role}-{round(C[2])}';I=Image.fromarray(a);I.save(out/(name+'-private.png'));xy=(i%2*W,i//2*H);grid.paste(I,xy);d=ImageDraw.Draw(I);d.text((6,6),name,fill='white',stroke_width=2,stroke_fill='black')
  for g in G:
   if not (g['object'].startswith('solid') or g['object'].endswith(('part 0','part 2','part 3'))):continue
   P=np.array(g['verticesWorldM']);Q=(P-C)@R.T;uv=Q[:,:2]/np.maximum(Q[:,2:3],.01)*F+[W/2,H/2];col='red' if g['object'].startswith('solid') else 'lime' if g['object'].endswith(('part 0','part 2')) else 'yellow'
   for f in g['faces']:
    if np.any(Q[f,2]<=0):continue
    pts=[tuple(uv[j]) for j in f];d.line(pts+[pts[0]],fill=col,width=2)
  overlay.paste(I,xy);rows.append({'name':name,'role':role,'C':C.tolist(),'R':R.tolist(),'F':F,'shape':[H,W]})
 grid.thumbnail((1800,4000));overlay.thumbnail((1800,4000));grid.save(out/(role+'-grid-private.jpg'),quality=92);overlay.save(out/(role+'-wire-private.jpg'),quality=92)
(out/'views-1022-private.json').write_text(json.dumps(rows,indent=2));print([(q['name'],q['role']) for q in rows],flush=True)
