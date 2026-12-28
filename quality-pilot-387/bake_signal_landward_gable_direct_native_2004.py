"""Baked original panorama appearance on existing first-visible physical
heritage wall/cloth faces. Use sparse actual scene ray support plus neutral
source masks and separated-view color agreement; no source reserve colors,
no synthetic windows or geometric remapping."""
from pathlib import Path
import numpy as np,cv2,json,warnings,collections,os
from scipy.ndimage import distance_transform_edt
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';G=json.loads((R/'landward-gable-facade-geometry-private.json').read_text());V=np.array(G['vertices'])[:,[0,2,1]];V[:,2]*=-1;F=G['faces'];Z=np.load(R/'landward-gable-facade-visible-rays-private.npz')['rays'];Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];D=np.load(R/'northern-landward-vegetation-class-mask-private.npz');ms={int(i):m for i,m in zip(D['rows'],D['masks'])};rot=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['R'];cams=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text());rows=[int(x)for x in Q['training']];per=collections.defaultdict(set);hits=collections.Counter();
for row in Z:per[int(row[3])].add(int(row[0]));hits[int(row[3])]+=1
# Model wall faces only, preserve actual existing dark recesses and trim. Limit
# to the most supported 60 faces (not just large unseen back wall triangles).
broad=os.environ.get('BUND_GABLE_OBJECT_GATE')=='1';kinds=('warm historic ashlar','gray observed scaffold fabric','limestone trim','dark historic recess')if broad else ('warm historic ashlar','gray observed scaffold fabric');selected=[f for f in F if f['areaM2']>=(.25 if broad else .8) and any(k in f['material']for k in kinds) and len(per[f['faceIndex']])>=2 and hits[f['faceIndex']] >=(3 if broad else 5)];selected.sort(key=lambda f:-hits[f['faceIndex']]);selected=selected[:350 if broad else 60];panels={}
for f in selected:
 j=f['faceIndex'];p=V[f['indices']];o=p[0];u=p[1]-o;u/=np.linalg.norm(u);n=np.cross(p[1]-o,p[2]-o);n/=max(np.linalg.norm(n),1.e-9);v=np.cross(n,u);coords=np.c_[(p-o)@u,(p-o)@v];lo=coords.min(0);hi=coords.max(0);span=hi-lo
 if min(span)<.005:continue
 w,h=np.minimum(512,np.maximum(12,np.ceil(span/.08).astype(int)));U,T=np.meshgrid((np.arange(w)+.5)/w,(np.arange(h)+.5)/h);X=o+(lo[0]+U*span[0])[...,None]*u+(lo[1]+T*span[1])[...,None]*v;poly=((coords-lo)/span)*[w-1,h-1];inside=np.zeros((h,w),np.uint8);cv2.fillPoly(inside,[np.rint(poly).astype(np.int32)],1);panels[j]={'X':X,'inside':inside>0,'UV':((coords-lo)/span).tolist(),'W':int(w),'H':int(h),'r':[],'valid':[]}
print('candidate actual visible planes',len(panels),flush=True)
# Source panorama ray direction sampled directly; source mask plus nearest
# sparse actual same-face ray gates occlusions. No interpolation between
# different face IDs and no inferred photo fill.
for i in rows:
 im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));assert im is not None;pan=im[...,::-1];rowsI=Z[Z[:,0]==i];mask=ms[i];objMask=np.zeros(mask.shape,np.uint8);xx,yy=rowsI[:,1:3].astype(int).T;objMask[yy,xx]=1;objMask=cv2.dilate(objMask,np.ones((13,13),np.uint8))
 for j,p in panels.items():
  X=p['X'];d=X-C[i];q=d@A.T;uv=q[...,:2]/np.maximum(q[...,2,None],1e-6)*K[0,0]+K[:2,2];x,y=uv.transpose(2,0,1);x=x.astype(np.float32);y=y.astype(np.float32);seen=rowsI[rowsI[:,3]==j]
  visible=np.zeros(mask.shape,np.uint8)
  if len(seen):
   xx,yy=seen[:,1:3].astype(int).T;visible[yy,xx]=1;visible=cv2.dilate(visible,np.ones((13,13),np.uint8))
  gate=objMask if broad and len(seen) else visible;ok=(cv2.remap(gate,x,y,cv2.INTER_NEAREST)>0)&(cv2.remap(mask,x,y,cv2.INTER_NEAREST)==2)&(q[...,2]>0)&p['inside'];
  d/=np.linalg.norm(d,axis=-1,keepdims=True);loc=d@rot[i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));xx=((theta/(2*np.pi)+.5)*pan.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*pan.shape[0]-.5).astype(np.float32);rgb=cv2.remap(pan,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)/255;ok&=(np.ptp(rgb,axis=-1)<.25)&(rgb.mean(-1)>.15)&(rgb.mean(-1)<.9);p['r'].append(rgb);p['valid'].append(ok)
 del im,pan
O=R/('landward-gable-direct-native-broad-textures-private'if broad else'landward-gable-direct-native-textures-private');O.mkdir(exist_ok=True);records={};report=[]
for j,p in panels.items():
 rs=np.asarray(p['r']);vv=np.asarray(p['valid']);agree=np.zeros(vv.shape,bool)
 for a in range(len(rows)):
  for b in range(a+1,len(rows)):
   if np.linalg.norm(C[rows[a]]-C[rows[b]])<1.3:continue
   ok=vv[a]&vv[b]&(abs(rs[a]-rs[b]).mean(-1)<.075);agree[a]|=ok;agree[b]|=ok
 cons=agree.sum(0)>=2;cons=cv2.morphologyEx(cons.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0;cons&=agree.sum(0)>=2
 if cons.sum()<24:continue
 with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);rgb=np.nanmedian(np.where(agree[...,None],rs,np.nan),axis=0)
 idx=distance_transform_edt(~cons,return_distances=False,return_indices=True);fill=np.nan_to_num(rgb[idx[0],idx[1]],nan=.5);alpha=np.clip(cv2.distanceTransform(cons.astype(np.uint8),cv2.DIST_L2,5)/3,0,1);rgba=np.dstack((fill,alpha));cv2.imwrite(str(O/f'face{j}.png'),np.uint8(np.clip(rgba[::-1,:,[2,1,0,3]]*255+.5,0,255)));records[str(j)]={'uv':p['UV'],'texture':f'face{j}.png'};report.append({'faceOrdinal':len(report)+1,'textureDimensions':[p['W'],p['H']],'corroboratedTexels':int(cons.sum())})
rep={'selectedFaces':len(records),'corroboratedTexels':sum(x['corroboratedTexels']for x in report),'textureFaces':report,'objectLevelVisibilityVariant':broad,'limits':'Existing exact physical facade faces; six source masks, original panoramas, sparse actual object/face visibility and two separated camera color agreement. Unknown photo exposure and masonry relief. No reserve color or newly generated detail.'};print(rep,flush=True);(R/('landward-gable-direct-native-broad-material-map-private.json' if broad else 'landward-gable-direct-native-material-map-private.json')).write_text(json.dumps(records));(R/('landward-gable-direct-native-broad-bake-public.json' if broad else 'landward-gable-direct-native-bake-public.json')).write_text(json.dumps(rep,indent=2))
