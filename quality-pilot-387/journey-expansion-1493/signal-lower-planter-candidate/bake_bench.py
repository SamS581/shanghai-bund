import warnings,cv2,numpy as np,json
from crop_context import *
warnings.filterwarnings('ignore',message='All-NaN slice encountered');cv2.setNumThreads(1)
r=json.load(open(O/'bench-regular-fit-private.json'));a=np.array(r['points']['outer_elbow_top']);b=np.array(r['points']['outer_far_end_top']);c=np.array(r['points']['outer_short_tip_top']);x,y,z,t,L,S,wl,ws=r['parameters'];u=unit(b-a);v=unit(c-a)
surfs=[('long',a,u*L,v*wl),('short',a+v*wl,v*(S-wl),u*ws)]
train=[64,65,66,68,69,70,71];hold=[63,67,72]
maskpath=P/'west-full-masks-1564'
def proj(q,i,h,w):
 q=(q-C[i])@R[i];d=np.linalg.norm(q,axis=-1);mx=(np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*w/(2*np.pi)-.5).astype('f4');my=((.5-np.arcsin(q[...,1]/d)/np.pi)*h-.5).astype('f4');return mx,my
def read(i,q):
 im=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_COLOR);h,w=im.shape[:2];mx,my=proj(q,i,h,w);rgb=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1].astype('f4')/255.
 labels=cv2.imread(str(maskpath/f'camera-{i:02d}-labels.png'),0);mh,mw=labels.shape
 # SegFormer Cityscapes dynamic classes 11+; conservative dilation. Also avoid vegetation/sky.
 bad=(labels>=11)|(labels==8)|(labels==10)|(labels==255);bad=cv2.dilate(bad.astype('u1'),np.ones((3,3),'u1'))
 mx,my=proj(q,i,mh,mw);invalid=cv2.remap(bad,mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
 # Wood reddish appearance, avoid stone and human-shaped dark objects or highlights. 
 # Mandatory color agreement across multiple views, & don't use the occupied far end even if stable.
 rr,gg,bb=rgb[...,0],rgb[...,1],rgb[...,2]
 invalid|=(rr<.12)|(rr>.82)|(rr<gg*1.055)|(rr<bb*1.065)
 rgb[invalid]=np.nan;return rgb
rows=[]
for name,p,d,e in surfs:
 ww=max(3,int(np.linalg.norm(d)/.012));hh=max(3,int(np.linalg.norm(e)/.012));U=(np.arange(ww)+.5)/ww;V=(np.arange(hh)+.5)/hh
 q=p[None,None,:]+U[None,:,None]*d+(1-V[:,None,None])*e
 arr=np.array([read(i,q)for i in train]);med=np.nanmedian(arr,axis=0);err=np.mean(abs(arr-med[None]),axis=-1);good=err<.09;cnt=good.sum(0);avg=np.nansum(np.where(good,err,np.nan),axis=0)/np.maximum(1,cnt)
 # Long far end visibly occupied by same seated person; geometrically exclude 30% at far end.
 ok=(cnt>=3)&(avg<.055)
 if name=='long':ok&=U[None,:]<.68
 # Require rays span several metres, not adjacent identical views.
 st=C[train,2];span=np.nanmax(np.where(good,st[:,None,None],np.nan),axis=0)-np.nanmin(np.where(good,st[:,None,None],np.nan),axis=0);ok&=span>=5.
 # Pick a single sharp corroborated color and retain observed gaps explicitly.
 idx=np.where(good,err,999.).argmin(0);yy,xx=np.indices(ok.shape);rgb=np.nan_to_num(.7*arr[idx,yy,xx]+.3*med)
 rgba=np.concatenate([(np.clip(rgb,0,1)*255).astype('u1'),np.where(ok,255,0).astype('u1')[...,None]],axis=-1)
 out=f'bench-{name}-dusk-private.png';cv2.imwrite(str(O/out),rgba[..., [2,1,0,3]])
 checks=[]
 for i in hold:
  v0=read(i,q);joint=ok&np.isfinite(v0[...,0]);
  if joint.sum()>10:checks.append({'index':i,'samples':int(joint.sum()),'MAE':float(np.mean(abs(rgb-v0)[joint]))})
 rows.append(dict(name=name,originXYZ=p.tolist(),dXYZ=d.tolist(),eXYZ=e.tolist(),atlas=out,supportedTexels=int(ok.sum()),supportedAreaM2=float(ok.mean()*np.linalg.norm(d)*np.linalg.norm(e)),totalAreaM2=float(np.linalg.norm(d)*np.linalg.norm(e)),appearanceValidation=checks))
 print(rows[-1],flush=True)
(O/'bench-texture-public.json').write_text(json.dumps({'faces':rows,'limits':'Photo-derived dusk appearance only; all training crops masked and compared. Far end of the long bench excluded explicitly because human occupies it. No claim of actual day/night albedo; unobserved alpha uses opaque authored timber fallback. Geometry fit did not use appearance validation indices 63,67,72.'},indent=2))
