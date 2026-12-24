"""Evaluate measured-depth owner night color reprojection on two entirety
withheld images. Each fragment must agree in depth and color in at least
two distinct original training photos. Learned target geometry only."""
import argparse,json,functools
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
from scipy.spatial.transform import Rotation
import train_photoreal_adaptive as base
import photoreal_depth_detail as mod
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('model',type=Path);p.add_argument('assets',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1);torch.set_num_threads(4);S=768;bg=np.array([.42,.44,.47],np.float32)
 m=json.load(open(a.dataset/'manifest.json'));O=np.array(m['worldOriginM']);sources=json.load(open(a.assets/'owner-night-detail-manifest.json'))['sources'];field,_=base.load(a.model,'cpu');D={k:v.detach().numpy() for k,v in field.items()};held=[v for v in m['views'] if v['role']=='holdout'];assert len(held)==2
 @functools.lru_cache(maxsize=7)
 def get(i):
  q=sources[i];rgb=np.asarray(Image.open(a.assets/q['colorFile']).convert('RGBA'),np.float32)/255;d=np.asarray(Image.open(a.assets/q['depthFile']).convert('RGBA'));depth=((d[...,0].astype(np.uint16)<<8)+d[...,1].astype(np.uint16))/65535*2048.;sigma=d[...,2].astype(np.float32)/255*128;alpha=d[...,3].astype(np.float32)/255;return rgb,depth.astype(np.float32),sigma,alpha
 res=[];yy,xx=np.meshgrid(np.arange(S,dtype=np.float32),np.arange(S,dtype=np.float32),indexing='ij')
 for v in held:
  w,h=v['size'];K0=np.array(v['K']);K=np.array([[K0[0,0]*S/w,0,(K0[0,2]+.5)*S/w-.5],[0,K0[1,1]*S/h,(K0[1,2]+.5)*S/h-.5],[0,0,1]],np.float32);V=np.eye(4,dtype=np.float32);R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();V[:3,:3]=R;V[:3,3]=v['translation'];C=np.array(v['cameraWorldM'])-O;row=(v['name'],V,K,a.dataset/'holdout/images'/v['name'],a.dataset/'holdout/masks'/(v['name']+'.png'),v)
  d,sigma,alpha=mod.raster_depth(D,row,S);cam=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1);P=(cam*d[...,None])@R+C;pred=[];ws=[]
  for i,q in enumerate(sources):
   rgb,dep,sig,op=get(i);R0=np.array(q['rotationWorldToCamera']);t=np.array(q['translationLocal']);pc=P@R0.T+t;z=pc[...,2];k=q['intrinsicsNormalized'];xy=pc[...,:2]/np.maximum(z[...,None],.01);uv=xy*np.array(k[:2])+np.array(k[2:]);dv=uv*[dep.shape[1],dep.shape[0]]-.5;uv0=uv*[rgb.shape[1],rgb.shape[0]]-.5
   col=mod.remap(rgb,uv0);D0=mod.remap(dep,dv);S0=mod.remap(sig,dv);A0=mod.remap(op,dv);tol=np.maximum(10,z*.028);agree=1-mod.smooth(abs(z-D0),tol*.4,tol);uncert=(1-mod.smooth(S0,np.maximum(10,z*.025),np.maximum(22,z*.07)))*(1-mod.smooth(sigma,np.maximum(10,d*.03),np.maximum(22,d*.065)));valid=(z>150)&(z<2048)&(col[...,3]>.99)&(A0>.7)&(alpha>.65);dist=np.linalg.norm(np.array(q['cameraWorldM'])-np.array(v['cameraWorldM']));weight=valid*agree*uncert/(.5+dist/80);pred.append(col[...,:3]);ws.append(weight)
  A=np.stack(pred);B=np.stack(ws);tot=np.zeros_like(B)
  for i in range(len(B)):
   for j in range(i+1,len(B)):
    wt=np.minimum(B[i],B[j])*(1-mod.smooth(np.max(abs(A[i]-A[j]),axis=-1),.06,.20));tot[i]+=wt;tot[j]+=wt
  den=tot.sum(0);actual=(A*tot[...,None]).sum(0)/np.maximum(den[...,None],1e-6);blend=mod.smooth(den,.05,.35)*mod.smooth(alpha,.55,.9)
  with torch.no_grad():im,t,_=base.render(field,row,S,'cpu','cpu',2)
  baseRGB=im.numpy();t=t.numpy();straight=np.clip((baseRGB-t[...,None]*bg)/np.maximum(1-t[...,None],1e-6),0,1);refined=straight*(1-blend[...,None])+actual*blend[...,None];out=refined*(1-t[...,None])+t[...,None]*bg;target,mask=base.get_image(row,S,'cpu');target=target.numpy();eligible=mask.numpy()&(alpha>.65);changed=eligible&(blend>.25);mae=lambda x,k:float(np.mean(abs(x-target)[k])) if k.any() else None
  r={'id':v['photoId'],'eligible':int(eligible.sum()),'changed':int(changed.sum()),'baselineMAE':mae(straight,eligible),'refinedMAE':mae(refined,eligible),'baselineChangedMAE':mae(straight,changed),'refinedChangedMAE':mae(refined,changed)};res.append(r);print(r,flush=True)
  for tag,a0 in [('reference',target),('base',baseRGB),('refined',out),('blend',np.repeat(blend[...,None],3,-1))]:Image.fromarray(np.uint8(np.clip(a0,0,1)*255+.5)).resize((S,S*3//4),Image.Resampling.LANCZOS).save(a.out/(v['photoId']+'-'+tag+'.jpg'),quality=94)
 agg={k:float(np.average([r[k] for r in res],weights=[r['eligible'] if 'Changed' not in k else r['changed'] for r in res])) for k in ['baselineMAE','refinedMAE','baselineChangedMAE','refinedChangedMAE']};(a.out/'report.json').write_text(json.dumps({'views':res,'aggregate':agg,'limits':'Seven actual training photo textures and independently measured source stereo, two completely withheld owner color photos. Target depth from learned field. Pose SfM previously calibrated all frames; this is color/novel-view validation, not surveyed geometry.'},indent=2));print(agg,flush=True)
if __name__=='__main__':main()
