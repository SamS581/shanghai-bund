"""Conservative geometry-only model-space correction; no renderer.
Fit lateral camera-plane translation, optional bounded horizontal width/vertical height scale.
Depth unchanged by translation; actual model vertices from existing mesh export.
"""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from PIL import Image,ImageDraw
O=Path(__file__).resolve().parent;J=O.parent
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];f=np.array([-25.,-2.,5.]);f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
def project(i,p):
 q=np.asarray(p)-C[i];de=q@f
 return np.stack([449.5+600*(q@r)/de,299.5-600*(q@u)/de],axis=-1)
def edge_errors(i,p,l):
 v=np.array([p,p+[0,100,0]]);z=project(i,v);d=z[1]-z[0]
 return np.array([(d[0]*(q[1]-z[0,1])-d[1]*(q[0]-z[0,0]))/np.linalg.norm(d)for q in l])
D=np.load(J/'signal-landmark-photographic-1687/landmark-triangles-private.npz');v={}
for k in range(3):
 v[k]=D['vertices'+str(k)][:,[0,2,1]].copy();v[k][:,2]*=-1
obs=json.load(open(O/'manual-feature-observations-private.json'));pt=obs['points'];ln=obs['lines'];tr=[63,65,67,69];rs=[62,70]
def upper(k,level):
 a=np.unique(v[k][abs(v[k][:,1]-level)<.01],axis=0);return a[ConvexHull(a[:,[0,2]]).vertices]
W=upper(2,74.91889);U=upper(1,96.15156);B=upper(0,151.5)
# Match exact current projected roof corner to actual named model feature in source65 rendered crop. Correspondence identified on unmodified actual render.
def pick(V,xy):
 return V[np.argmin(np.linalg.norm(project(65,V)-xy,axis=1))]
model={
'Waldorf':{'v':v[2],'point':{'Waldorf_left_eave':pick(W,[713,81]),'Waldorf_near_eave':pick(W,[743,64]),'Waldorf_right_eave':pick(W,[834,66])},'line':{}},
'Union':{'v':v[1],'point':{'Union_left_top':pick(U,[575,40])},'line':{'Union_left_shaft':pick(U,[575,40]),'Union_near_shaft':pick(U,[603,14]),'Union_right_shaft':pick(U,[673,19])}},
'Bund':{'v':v[0],'point':{'Bund_center_left_shoulder':pick(B,[483,72]),'Bund_center_right_shoulder':pick(B,[581,59])},'line':{}}
}
def setup(m):
 # Fix center and base from existing geometry; transform on projected lateral world axis, depth axis unchanged.
 c=(m['v'].min(0)+m['v'].max(0))/2;base=float(m['v'][:,1].min())
 def trans(p,a):
  p=np.array(p,dtype=float);x=p-c
  p+=((x@r)*(a[1]-1)+a[0])[...,None]*r
  p[...,1]=base+(p[...,1]-base)*a[2]
  return p
 return c,base,trans
def res(m,a,ids):
 c,base,trans=setup(m);rr=[]
 for i in ids:
  for name,p in m['point'].items():rr.extend(project(i,trans(p,a))-np.array(pt[name][str(i)]))
  for name,p in m['line'].items():rr.extend(edge_errors(i,trans(p,a),ln[name][str(i)]))
 return np.array(rr)
def err(m,a,ids):
 c,b,tran=setup(m);rr=[]
 for i in ids:
  for n,p in m['point'].items():rr.append(float(np.linalg.norm(project(i,tran(p,a))-pt[n][str(i)])))
  for n,p in m['line'].items():rr.extend(abs(edge_errors(i,tran(p,a),ln[n][str(i)])).tolist())
 return np.array(rr)
out={}
for k,m in model.items():
 c,base,trans=setup(m);a0=np.array([0.,1.,1.])
 # Two alternatives: no horizontal scaling vs limited horizontal scale. Prefer smaller complexity if reserve gain is similar.
 rows=[]
 for scaling in [False,True]:
  lo=np.array([-26.,.88 if scaling else .99999,.85]);hi=np.array([26.,1.12 if scaling else 1.00001,1.18])
  if k=='Bund':lo[0]=-12;hi[0]=12;lo[2]=.98;hi[2]=1.02
  def residual(a,ids):
   # Modest regularization; no free depth-fitting or camera perturbation.
   return np.r_[res(m,a,ids), (a[1]-1)*15,(a[2]-1)*12]
  fit=least_squares(lambda z:residual(z,tr),a0,bounds=(lo,hi),loss='soft_l1',f_scale=3).x
  r0,r1=err(m,a0,rs),err(m,fit,rs);t0,t1=err(m,a0,tr),err(m,fit,tr)
  row={'scheme':'lateral translation + vertical height scale'+(' + bounded horizontal width scale' if scaling else ''),'params':[float(x)for x in fit],'lateralTranslationM':float(fit[0]),'worldTranslationXYZlocal':(r*fit[0]).tolist(),'horizontalWidthScale':float(fit[1]),'verticalHeightScaleFromBase':float(fit[2]),'trainingMedianBeforeAfterPx':[float(np.median(t0)),float(np.median(t1))],'trainingMeanBeforeAfterPx':[float(t0.mean()),float(t1.mean())],'reserveMedianBeforeAfterPx':[float(np.median(r0)),float(np.median(r1))],'reserveMeanBeforeAfterPx':[float(r0.mean()),float(r1.mean())],'perReserve':{str(i):[float(err(m,a0,[i]).mean()),float(err(m,fit,[i]).mean())]for i in rs}}
  rows.append(row)
 out[k]={'pivotXYZlocal':c.tolist(),'baseY':base,'lateralAxisXYZlocal':r.tolist(),'actualModelFeatureVerticesXYZlocal':{n:q.tolist()for n,q in {**m['point'],**m['line']}.items()},'alternatives':rows}
 # conservative first alternative unless large gain unique to affine. Bund reject: two partial shoulder points do not establish drum/crown/whole silhouette shape.
 choose=0 if rows[0]['reserveMeanBeforeAfterPx'][1] <= rows[1]['reserveMeanBeforeAfterPx'][1]*1.15 else 1
 selected=rows[choose]
 out[k]['recommendation']='reject global correction: shaft shoulders not representative of full crown/footprint; old center adequate and prescribed bounds cannot match true asymmetric profile' if k=='Bund' else 'trial only: transform entire named object group as one coherent physical model, then gate actual render and source projection; retain existing depth assignment'
 out[k]['suggestedAlternativeIndex']=None if k in ('Bund','Waldorf') else 0
 if k=='Waldorf':out[k]['recommendation']='REJECT IDENTITY MISMATCH: source eaves actually identify Gaodeng Financial Building; do not shift Waldorf.'
 if k=='Union':out[k]['recommendation']='Trial width-fixed alternative 0, preserve shape, evaluate actual renders.'
 print(k,json.dumps(out[k],indent=2))
 for i in tr+rs:
  im=Image.open(J/'signal-west-native-facade-1674'/f'source{i}-west-photo-private.jpg').convert('RGB');dr=ImageDraw.Draw(im);sel=np.array(selected['params'])
  for n,p in m['point'].items():
   x,y=pt[n][str(i)];dr.ellipse((x-3,y-3,x+3,y+3),outline='yellow',width=2)
   for a,col in [(a0,'red'),(sel,'lime')]:
    x,y=project(i,trans(p,a));dr.ellipse((x-3,y-3,x+3,y+3),outline=col,width=2)
  for n,p in m['line'].items():
   for a,col in [(a0,'red'),(sel,'lime')]:
    q=trans(p,a);z=project(i,np.array([q,q+[0,-75,0]]));dr.line([tuple(x)for x in z],fill=col,width=2)
  im.crop((450,0,900,270)).save(O/f'{k}-source{i}-model-alignment-private.jpg',quality=93)
(O/'existing-model-alignment-public.json').write_text(json.dumps(out,indent=2))
