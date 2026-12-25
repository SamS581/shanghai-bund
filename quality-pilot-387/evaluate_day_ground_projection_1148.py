"""Direct diagnostic of fixed local day ground patch versus independently
registered public reference. Not a Blender render. Source colors were
never used in ground training; camera geometry controls were used in 1138.
Use actual reference ground-only lower image and baseline actual up-normal
mask, and restrict to native source-consensus supported ground.
"""
import json,numpy as np,cv2,os,sys
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'public-day-ground-1146/local-consensus-1147';ref=p/'north-day-holdout-473';base=p/'joint-day-1139-actual/base';M=json.load(open('release382/Full-scene/scene-manifest.json'));poses=json.load(open(p/'day-pose-1138/poses-1138-private.json'));manifest=json.load(open('private-day-holdout/manifest.json'))['views'];rep=json.load(open(d/'report-1147-public.json'));variant=sys.argv[1] if len(sys.argv)>1 else 'combined';assert variant in ('combined','A','B');filename='observed-local-day-ground-1147-private.png' if variant=='combined' else f'station-{variant}-1147-private.png';atlas=np.asarray(Image.open(d/filename).convert('RGBA'),dtype='f4')/255.;x0,z0,x1,z1=rep['boundsXZ'];step=rep['gridM']
def gy(x,z):
 a,b,c=M['pavement']['planeYXZ'];g=a*x+b*z+c
 for q in M['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);g=g*(1-t)+(a*x+b*z+c)*t
 return g
grid=Image.new('RGB',(640*4,2*510),'#222');D=ImageDraw.Draw(grid);rows=[]
for i,k in enumerate((0,3)):
 q=poses[str(k)];C=np.asarray(q['cameraWorldM']);w,x,y,z=q['quatWXYZ'];R=Rotation.from_quat([x,y,z,w]).as_matrix();B=np.asarray(Image.open(base/f'held-{k}-oidn.png').convert('RGB'),dtype='f4')/255;H,W=B.shape[:2];a=manifest[k];K=np.asarray(a['K']);K[0]*=W/a['size'][0];K[1]*=H/a['size'][1];yy,xx=np.mgrid[:H,:W];ray=np.stack([(xx+.5-K[0,2])/K[0,0],(yy+.5-K[1,2])/K[1,1],np.ones_like(xx)],-1)@R
 den=ray[...,1];t=np.clip((gy(C[0],C[2])-C[1])/np.minimum(den,-1e-5),0,40)
 for j in range(8):
  X=C[0]+ray[...,0]*t;Z=C[2]+ray[...,2]*t;t=np.clip((gy(X,Z)-C[1])/np.minimum(den,-1e-5),0,40)
 X=C[0]+ray[...,0]*t;Z=C[2]+ray[...,2]*t;u=((X-x0)/step-.5).astype('f4');v=((Z-z0)/step-.5).astype('f4')
 tex=cv2.remap(atlas,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);F=np.asarray(Image.open(ref/f'day-held-{k:02d}-ref.png').convert('RGB').resize((W,H),Image.Resampling.LANCZOS),dtype='f4')/255
 # Predefined conservative lower source pavement; the up-normal is from
 # actual baseline. Reserve texture exclusion is geometric, not color-based.
 os.environ['OPENCV_IO_ENABLE_OPENEXR']='1';normal=cv2.imread(str(base/f'held-{k}'/'normal-0001.exr'),cv2.IMREAD_UNCHANGED);assert normal.shape==(H,W),normal.shape
 mask=(yy>H*.70)&(den<-.02)&(t>1)&(t<25)&(normal>.96)&(tex[...,3]>.93)
 # Explicitly remove the model crowd boot region in held-3, determined from
 # baseline only. Source photograph lower foreground has no visible people.
 if k==3:mask&=~((xx>W*.39)&(xx<W*.61))
 e0=abs(B-F).mean(-1);e1=abs(tex[...,:3]-F).mean(-1);n=mask.sum()
 rows.append({'sourceIndex':k,'supportedStaticGroundPixels':int(n),'baselineActualRGBMAE':float(e0[mask].mean()) if n else None,'projectedSourceRGBMAE':float(e1[mask].mean()) if n else None,'diagnosticReduction':float(1-e1[mask].mean()/e0[mask].mean()) if n else None})
 overlay=np.where(mask[...,None],tex[...,:3],B);mark=np.where(mask[...,None],F*.62+np.array([.1,.8,.65])*.38,F)
 for j,(lab,im) in enumerate([('Public source',F),('Actual baseline',B),('Projection diagnostic (not render)',overlay),('Scored source pavement',mark)]):
  I=Image.fromarray(np.uint8(np.clip(im*255+.5,0,255)));grid.paste(I.resize((640,480)),(j*640,i*510));D.text((j*640+3,i*510+485),f'{k} | {lab}',fill='white')
grid.save(d/f'projection-1148-{variant}-proof-private.jpg',quality=94)
(d/f'projection-1148-{variant}-report-public.json').write_text(json.dumps({'variant':variant,'rows':rows,'limits':'Direct source-color projection diagnostic, not actual Blender render. Same-station registered planar support tested against public appearance reserve, fixed source lower pavement and actual baseline upward normal, excluded model crowd boots; unmeasured camera/plane uncertainty remains. No color fitting from reserve.'},indent=2));print(rows)
