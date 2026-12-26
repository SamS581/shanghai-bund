"""Remove isolated and low-density cross-station source atlas fragments.
No holes filled. Use a smooth internal coverage gate so the existing
physical material remains visible outside cohesive measured islands.
Predeclare fixed evaluation support on public reserve ground geometry."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104/day-coverage-1342/sfm-1349/native-ground-atlas-1362';o=d/'coherent-1366';o.mkdir(exist_ok=True);q=json.load(open(d/'atlas-1362-public.json'));im=np.asarray(Image.open(d/'day-native-ground-atlas-1362-private.png').convert('RGBA')).copy();m=im[...,3]>0
# Require local observed majority in a 20cm neighborhood. Do not invent
# holes or feather into unsupported surface. Keep meaningful connected cells.
cov=cv2.blur(m.astype('f4'),(11,11));clean=m&(cov>.63);n,L,stats,_=cv2.connectedComponentsWithStats(clean.astype('u1'),8);keep=np.zeros_like(clean)
for j in range(1,n):
 if stats[j,cv2.CC_STAT_AREA]*q['gridM']**2>=.12:keep|=L==j
alpha=(im[...,3]/255)*np.clip((cov-.60)/.25,0,1)*keep;im[...,3]=np.uint8(alpha*255+.5);im[~keep]=0;Image.fromarray(im).save(o/'coherent-ground-1366-private.png');x0,z0,x1,z1=q['boundsXZ'];H,W=keep.shape;step=q['gridM']
# Fixed geometry-defined projection into the old 2 independent public
# appearance reserves, original camera registration 1138. No source color
# fit. Crop masks strictly exclude moving visitors/river edge.
G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];V=json.load(open('private-day-holdout/manifest.json'))['views'];F=json.load(open(p/'day-pose-1138/poses-1138-private.json'));from scipy.spatial.transform import Rotation
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for k in G['planeBands']:
  a,b,c=k['planeYXZ'];lo,hi=k['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
# 768 x576 image coordinates. Evaluation only, source people excluded.
polys={0:([(0,314),(160,316),(280,311),(430,315),(580,310),(768,324),(768,576),(0,576)],[(211,250,253,344),(274,253,305,362),(319,247,375,350),(418,258,451,338),(471,250,518,337),(565,250,608,330),(640,250,690,330)]),
3:([(0,330),(160,326),(330,323),(490,323),(640,331),(768,345),(768,576),(0,576)],[(25,250,73,375),(90,240,150,375),(190,250,256,354),(292,250,350,341),(477,255,520,334),(631,250,674,342),(704,250,753,340)])}
rows=[];canvas=Image.new('RGB',(3*768,2*610),'#222');dr=ImageDraw.Draw(canvas);texture=im[...,:3]
for j,i in enumerate([0,3]):
 r=V[i];pose=F[str(i)];w,h=768,576;K=np.asarray(r['K'],'f8').copy();K[0]*=w/r['size'][0];K[1]*=h/r['size'][1];C=np.asarray(pose['cameraWorldM']);qw,qx,qy,qz=pose['quatWXYZ'];R=Rotation.from_quat([qx,qy,qz,qw]).as_matrix();Y,X=np.mgrid[:h,:w];ray=np.stack([(X+.5-K[0,2])/K[0,0],(Y+.5-K[1,2])/K[1,1],np.ones((h,w))],-1)@R;t=(gy(C[0],C[2])-C[1])/np.minimum(ray[...,1],-1e-6)
 for _ in range(4):
  P=C+ray*t[...,None];t=(gy(P[...,0],P[...,2])-C[1])/np.minimum(ray[...,1],-1e-6)
 P=C+ray*t[...,None];u=((P[...,0]-x0)/step-.5).astype('f4');v=((P[...,2]-z0)/step-.5).astype('f4');a=cv2.remap(alpha.astype('f4'),u,v,cv2.INTER_LINEAR);col=cv2.remap(texture,u,v,cv2.INTER_LINEAR).astype('f4')/255;mask=np.asarray(Image.open(o/f'held-{i:02d}-atlas-mask.png').convert('L'))>0;ref=np.asarray(Image.open(o/f'held-{i:02d}-ref.png').convert('RGB'),'f4')/255;base=np.asarray(Image.open(p/'native-cloud-1326-actual/nativeCloud'/f'held-{i:02d}-oidn.png').convert('RGB').resize((w,h),Image.Resampling.LANCZOS),'f4')/255
 # Diagnostic source radiance projection only; do not present as actual
 # rendered geometry. Model baseline is actual physical render.
 e0=float(abs(base[mask]-ref[mask]).mean());e1=float(abs(col[mask]-ref[mask]).mean());row={'sourceIndex':i,'fixedPixels':int(mask.sum()),'priorActualMAE':e0,'projectedSourceRadianceMAE':e1,'diagnosticReductionPct':100*(1-e1/max(e0,1e-8))};rows.append(row);print(row,flush=True);blend=base.copy();blend[mask]=col[mask]
 for k,(z,label) in enumerate([(ref,'independent photo'),(base,'prior actual render'),(blend,'projected source diagnostic only')]):canvas.paste(Image.fromarray(np.uint8(np.clip(z,0,1)*255+.5)),(k*768,j*610));dr.text((k*768+4,j*610+579),label,fill='white')
canvas.thumbnail((1536,1000));canvas.save(o/'diagnostic-1367-private.jpg',quality=94);(o/'diagnostic-1367-public.json').write_text(json.dumps({'rows':rows,'limits':'Direct ground-color projection diagnostic, NOT actual new Blender rendering. Actual prior native cloud render as baseline. Same geometry-defined mask, no reserve color fitting.'},indent=2))
