"""Manually gate only unoccupied visible wood, in training source crops.
Geometric intersections from original panorama, no learned class on narrow wood.
"""
import cv2,numpy as np,json,warnings
import crop_context as cc
from crop_context import *
from make_planter import target
cc.F=850;cv2.setNumThreads(1);warnings.filterwarnings('ignore',message='All-NaN slice encountered')
r=json.load(open(O/'bench-regular-fit-private.json'));a=np.array(r['points']['outer_elbow_top']);b=np.array(r['points']['outer_far_end_top']);c=np.array(r['points']['outer_short_tip_top']);x,y,z,t,L,S,wl,ws=r['parameters'];u=unit(b-a);v=unit(c-a)
# Manually selected unoccluded wood regions only, excluding seated person and stone background.
wood={
64:[[(607,360),(620,360),(628,387),(611,397)],[(612,397),(666,397),(660,390),(630,390)]],
65:[[(600,350),(614,348),(632,378),(621,391)],[(622,391),(676,389),(666,382),(633,380)]],
66:[[(578,352),(590,350),(622,371),(619,383)],[(620,383),(667,378),(659,371),(624,374)]],
68:[[(554,354),(563,352),(600,363),(607,372)],[(607,372),(634,362),(626,360),(601,365)]],
69:[[(554,360),(564,357),(594,367),(599,372)],[(599,372),(620,362),(613,361),(594,367)]],
70:[[(550,360),(558,358),(588,368),(590,372)],[(590,372),(602,362),(598,361),(586,365)]],
}
surfs=[('long',a,u*L,v*wl),('short',a+v*wl,v*(S-wl),u*ws)]
for i,polys in wood.items():
 im=Image.open(O/f'bench-view-{i}-private.jpg');dr=ImageDraw.Draw(im)
 for p in polys:dr.line([tuple(q)for q in p]+[p[0]],fill='magenta',width=1)
 im.save(O/f'bench-wood-gated-{i}-private.jpg')
def proj(q,i,h,w):
 q=(q-C[i])@R[i];d=np.linalg.norm(q,axis=-1);mx=(np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*w/(2*np.pi)-.5).astype('f4');my=((.5-np.arcsin(q[...,1]/d)/np.pi)*h-.5).astype('f4');return mx,my
def read(i,q):
 im=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_COLOR);h,w=im.shape[:2];mx,my=proj(q,i,h,w);rgb=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1].astype('f4')/255.
 f,rr,uu=basis(C[i],target);d=q-C[i];px=(850*(d@rr)/(d@f)+W/2-.5).astype('f4');py=(H/2-850*(d@uu)/(d@f)-.5).astype('f4')
 mask=np.zeros((H,W),'u1')
 for p in wood[i]:cv2.fillPoly(mask,[np.array(p,'i4')],1)
 valid=cv2.remap(mask,px,py,cv2.INTER_NEAREST)>0
 rgb[~valid]=np.nan;return rgb
rows=[];palette=[]
for name,p,d,e in surfs:
 ww=max(3,int(np.linalg.norm(d)/.009));hh=max(3,int(np.linalg.norm(e)/.009));U=(np.arange(ww)+.5)/ww;V=(np.arange(hh)+.5)/hh;q=p[None,None,:]+U[None,:,None]*d+(1-V[:,None,None])*e
 arr=np.array([read(i,q)for i in wood]);med=np.nanmedian(arr,axis=0);err=np.mean(abs(arr-med[None]),axis=-1);good=err<.095;cnt=good.sum(0);avg=np.nansum(np.where(good,err,np.nan),axis=0)/np.maximum(1,cnt)
 st=C[list(wood),2];span=np.nanmax(np.where(good,st[:,None,None],np.nan),axis=0)-np.nanmin(np.where(good,st[:,None,None],np.nan),axis=0);ok=(cnt>=3)&(avg<.045)&(span>=3.)
 if name=='long':ok&=U[None,:]<.68
 idx=np.where(good,err,999.).argmin(0);yy,xx=np.indices(ok.shape);rgb=np.nan_to_num(.7*arr[idx,yy,xx]+.3*med)
 rgba=np.concatenate([(np.clip(rgb,0,1)*255).astype('u1'),np.where(ok,255,0).astype('u1')[...,None]],axis=-1)
 out=f'bench-{name}-manual-dusk-private.png';cv2.imwrite(str(O/out),rgba[..., [2,1,0,3]])
 palette.extend(rgb[ok].tolist())
 rows.append(dict(name=name,originXYZ=p.tolist(),dXYZ=d.tolist(),eXYZ=e.tolist(),atlas=out,supportedTexels=int(ok.sum()),supportedAreaM2=float(ok.mean()*np.linalg.norm(d)*np.linalg.norm(e)),totalAreaM2=float(np.linalg.norm(d)*np.linalg.norm(e))))
 print(rows[-1],flush=True)
pal=np.array(palette);pal=np.median(pal,axis=0).tolist()if len(pal) else None
(O/'bench-manual-texture-public.json').write_text(json.dumps({'faces':rows,'woodObservedMedianSRGB':pal,'sourceGate':'Manually outlined visible unoccupied wood polygons, six training frames. Multi-view RGB/support span threshold. No reserved colors used. This corrects semantic mask over-rejection of narrow bench wood; source gate may remain incomplete. No actual day/night albedo.'},indent=2))
