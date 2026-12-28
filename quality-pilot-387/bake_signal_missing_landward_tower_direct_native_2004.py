"""Rebake the same physical source-fit tower panels directly from original
7680×3840 calibrated spherical images, avoiding intermediate perspective JPEG
resampling. Source mask gate still uses six original training polygons; no
reserve source colors used and all geometry exactly retained."""
import numpy as np,cv2,json,warnings,math
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];rot=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['R'];cams=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text());D=json.loads((R/'missing-landward-tower-training-marks-private.json').read_text());M=json.loads((R/'missing-landward-tower-polygon-masks-private.json').read_text());G=json.loads((R/'missing-landward-tower-geometric-panels-private.json').read_text());rows=list(map(int,D));panels={}
for j,(face,role) in enumerate(zip(G['faces'],G['roles'])):
 if role!='visible':continue
 f=np.array(face);W=max(24,int(np.ceil(np.linalg.norm(f[1]-f[0])/.22)));H=max(24,int(np.ceil((f[3,1]-f[0,1])/.22)));u,v=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);X=f[0]+u[...,None]*(f[1]-f[0])+v[...,None]*(f[3]-f[0]);panels[j]={'X':X,'r':[],'v':[],'W':W,'H':H}
for i in rows:
 im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));assert im is not None and im.shape[:2]==(3840,7680);pano=im[...,::-1];mask=np.zeros((1125,1500),np.uint8);poly=np.asarray(M[str(i)])/2+np.array(D[str(i)]['crop'][:2]);cv2.fillPoly(mask,[np.rint(poly).astype(np.int32)],1);mask=cv2.erode(mask,np.ones((3,3),np.uint8))
 for p in panels.values():
  X=p['X'];dd=X-C[i];q=dd@A.T;uv=q[...,:2]/np.maximum(q[...,2,None],1e-6)*K[0,0]+K[:2,2];x,y=uv.transpose(2,0,1);ok=(cv2.remap(mask,x.astype(np.float32),y.astype(np.float32),cv2.INTER_NEAREST)>0)&(q[...,2]>0);dd/=np.linalg.norm(dd,axis=-1,keepdims=True);loc=dd@rot[i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));xx=((theta/(2*np.pi)+.5)*pano.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*pano.shape[0]-.5).astype(np.float32);rgb=cv2.remap(pano,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)/255;p['r'].append(rgb);p['v'].append(ok)
 del im,pano
O=R/'missing-landward-tower-direct-native-textures-private';O.mkdir(exist_ok=True);rep=[]
for j,p in panels.items():
 rs=np.asarray(p['r']);vv=np.asarray(p['v']);agree=np.zeros(vv.shape,bool)
 for a in range(len(rows)):
  for b in range(a+1,len(rows)):
   ok=vv[a]&vv[b]&(abs(rs[a]-rs[b]).mean(-1)<.11);agree[a]|=ok;agree[b]|=ok
 cons=agree.sum(0)>=2;cons=cv2.morphologyEx(cons.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8))>0;cons&=agree.sum(0)>=2
 with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);rgb=np.nanmedian(np.where(agree[...,None],rs,np.nan),axis=0)
 rgba=np.zeros((p['H'],p['W'],4),np.float32);rgba[...,:3]=np.nan_to_num(rgb,nan=.47);rgba[...,3]=cons;cv2.imwrite(str(O/f'panel{j}.png'),np.uint8(np.clip(rgba[::-1,:,[2,1,0,3]]*255+.5,0,255)));rep.append({'panel':j,'dimensions':[p['W'],p['H']],'twoViewTexels':int(cons.sum()),'threePlusViewTexels':int((cons&(agree.sum(0)>=3)).sum())})
report={'originalSourceDimensions':[7680,3840],'trainingSources':len(rows),'directSampleM':.22,'observedTexels':sum(q['twoViewTexels']for q in rep),'panels':rep,'limits':'Exact same physical geometry and source training visibility gate; direct original panorama resampling rather than intermediate projected JPEG. Atlas sample density not independent stereo count; true source angular detail remains limited.'};print(report,flush=True);(R/'missing-landward-tower-direct-native-public.json').write_text(json.dumps(report,indent=2))
