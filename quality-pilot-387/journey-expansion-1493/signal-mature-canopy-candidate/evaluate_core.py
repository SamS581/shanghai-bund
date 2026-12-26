from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
from scipy.ndimage import label
D=Path(__file__).resolve().parent;J=D.parent;P=J/'signal-tower-daylight-candidate-1709/geometry-recovery-private'
Q=np.load(D/'mature-canopy-supported-voxels-private.npz');pts=Q['P'];dx=float(Q['spacingM']);patch=Q['patchPoints'];C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];train=[55,58,62,65,68]
def unit(a):return a/np.linalg.norm(a)
def basis(c):
 f=unit(np.array([153.,16.,500.])-c);r=unit(np.cross(f,[0,1.,0]));u=np.cross(r,f);return f,r,u
def project(c,q,W=750,H=550,F=430):
 f,r,u=basis(c);a=np.asarray(q)-c;return np.stack([W/2-.5+F*a@r/(a@f),H/2-.5-F*a@u/(a@f)],-1)
masks={i:np.asarray(Image.open(D/f'crown-mask-{i}-private.png'))>0 for i in train+[69]}
rows={x['id']:x for x in json.load(open(P/'journey-registered-poses-1505-private.json'))};C2=np.array(rows['2248926842645933']['candidateCameraLocalM'])
rp=[[535,414],[545,407],[556,413],[568,400],[580,395],[592,399],[604,395],[615,399],[628,395],[640,402],[651,408],[663,410],[674,415],[685,417],[696,412],[708,409],[720,415],[730,419],[742,425],[753,434],[755,440],[747,446],[733,445],[718,448],[705,446],[690,444],[675,445],[660,447],[645,445],[629,443],[613,447],[597,444],[581,444],[566,439],[553,435],[541,428]]
im=Image.new('L',(800,650));ImageDraw.Draw(im).polygon([tuple(q)for q in rp],fill=255);m2=np.asarray(im)>0;src=np.asarray(Image.open(P/'reserve-2-private.jpg').convert('RGB'));R,G,B=src.transpose(2,0,1).astype(float);m2&=(G<105)&(R<90)&(B<85)&(G>=B*.84)&(G>=R*.87)
def render(c,W,H,F):
 im=Image.new('L',(W,H));draw=ImageDraw.Draw(im)
 for i in [1,2]:
  a=np.load(D/f'mature-canopy-smooth-core-component{i}-unselected.npz');v=a['V'];f=a['F'];uv=project(c,v,W,H,F);q=uv[f]
  # preserve projected silhouette at native pixel resolution
  for tr in q:draw.polygon([tuple(p)for p in tr],fill=255)
 return np.asarray(im)>0
def metric(m,p):
 x=m&p
 return {'pixels':int(p.sum()),'overlap':int(x.sum()),'precision':float(x.sum()/max(p.sum(),1)),'recall':float(x.sum()/m.sum()),'IoU':float(x.sum()/(m|p).sum())}
r={}
for name,c,W,H,F,m in [('69',C[69],750,550,430,masks[69]),('reserve2',C2,800,650,410,m2)]:
 pred=render(c,W,H,F);r[name]=metric(m,pred)
 src2=np.asarray(Image.open(P/('reserve-2-private.jpg'if name=='reserve2'else'capture-69-private.jpg')).convert('RGB')).copy();src2[m]=(.6*src2[m]+.4*np.array([32,230,32])).astype(np.uint8);src2[pred]=(.55*src2[pred]+.45*np.array([255,128,0])).astype(np.uint8);Image.fromarray(src2).save(D/f'{name}-smooth-core-overlay-private.jpg')
print('core validation',r)
# Lower-support test only: old grid + 0.7 steps down from existing lowest cells.
lo=pts.min(0);idx=np.rint((pts-lo)/dx).astype(int);old=set(map(tuple,idx.tolist()))
# Existing columns with lowest occupied row; allow at most two steps below per column.
cols={}
for x,y,z in idx:cols[(x,z)]=min(cols.get((x,z),999),y)
cand=np.array([[x,y-step,z]for (x,z),y in cols.items() for step in [1,2]])
q=lo+cand*dx;dist=cKDTree(patch).query(q)[0];votes=np.zeros(len(q),int)
for i in train:
 xy=np.rint(project(C[i],q)).astype(int);x,y=xy.T;valid=np.flatnonzero((x>=0)&(x<750)&(y>=0)&(y<550));votes[valid]+=masks[i][y[valid],x[valid]]
ok=(dist<=3.3)&(votes>=3)
# Require direct vertical continuity: second cell supported only if first is as well.
allowed=set(map(tuple,cand[ok].tolist()));keep=[]
for a,b in zip(cand,ok):
 keep.append(b and (tuple(a+[0,1,0])in old or tuple(a+[0,1,0])in allowed))
q=q[keep];cand=cand[keep];dist=dist[keep];votes=votes[keep]
print('lower potential',len(q),'bounds',q.min(0).tolist()if len(q)else None,q.max(0).tolist()if len(q)else None, 'votes',np.unique(votes,return_counts=True))
# Conservative source-only: evaluate whether cells add precision recall (no selection by reserve).
from scipy.spatial import ConvexHull
def projvox(c,W,H,F,points):
 im=Image.new('L',(W,H));d=ImageDraw.Draw(im);corn=np.array([[a,b,c]for a in [-.5,.5]for b in [-.5,.5]for c in [-.5,.5]])*dx
 for p in points:
  uv=project(c,p+corn,W,H,F);d.polygon([tuple(v)for v in uv[ConvexHull(uv).vertices]],fill=255)
 return np.asarray(im)>0
lower={}
for name,c,W,H,F,m in [('69',C[69],750,550,430,masks[69]),('reserve2',C2,800,650,410,m2)]:
 baseline=projvox(c,W,H,F,pts);extra=projvox(c,W,H,F,q);new=extra&~baseline
 lower[name]={'baseline':metric(m,baseline),'withExtra':metric(m,baseline|extra),'newPixels':int(new.sum()),'newPrecision':float((m&new).sum()/max(new.sum(),1))}
print('lower validation',lower)
rep=json.load(open(D/'mature-canopy-smooth-core-public.json'));rep['independentProjectedSilhouette']=r;rep['lowerExtensionTest']={'candidateVoxelCount':len(q),'boundsXYZ':[q.min(0).tolist(),q.max(0).tolist()]if len(q)else None,'votes':{str(k):int((votes==k).sum())for k in [3,4,5]},'depthDistanceMedianM':float(np.median(dist))if len(q)else None,'validation':lower,'limits':'Only two directly downward steps (≤1.4m), within 3.3m patch support and ≥3 training masks. No terrain connection or trunk. If coverage gain weak or false positive large, reject.'}
(D/'mature-canopy-smooth-core-public.json').write_text(json.dumps(rep,indent=2))
np.savez_compressed(D/'lower-bounded-inference-diagnostic-private.npz',P=q,spacingM=dx,votes=votes,distanceToPatch=dist)
