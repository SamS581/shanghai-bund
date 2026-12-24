"""Independent withheld photograph evaluation of actual photo-surface meshes,
rasterized at calibrated camera pose. Same frozen target mask as learned
baseline; no heldout colors select geometry. Surfaces contain measured and
explicitly inferred depth; not a full surveyed model."""
import argparse,json,ctypes,struct
from pathlib import Path
import numpy as np,cv2,torch
from PIL import Image
from scipy.spatial.transform import Rotation
import train_photoreal_adaptive as base
import photoreal_depth_detail as mod
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('assets',type=Path);p.add_argument('baseline',type=Path);p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=768);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1);torch.set_num_threads(3);m=json.load(open(a.assets/'manifest.json'));O=np.array(m['worldOriginM']);S=a.side;bg=np.array([.42,.44,.47],np.float32);lib=ctypes.CDLL('/tmp/bund-raster-photo-mesh.so');lib.render_depth.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p];sources=m['sources'];field,_=base.load(a.baseline,'cpu')
 v=next(v for v in json.load(open(a.dataset/'manifest.json'))['views'] if v['role']=='holdout');C=np.array(v['cameraWorldM'])-O;R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();w,h=v['size'];K0=np.array(v['K']);K=np.array([[K0[0,0]*S/w,0,(K0[0,2]+.5)*S/w-.5],[0,K0[1,1]*S/h,(K0[1,2]+.5)*S/h-.5],[0,0,1]],np.float32);V=np.eye(4,dtype=np.float32);V[:3,:3]=R;V[:3,3]=-R@C;row=(v['name'],V,K,a.dataset/'holdout/images'/v['name'],a.dataset/'holdout/masks'/(v['name']+'.png'),v)
 with torch.no_grad():im,tr,_=base.render(field,row,S,'cpu','cpu',2)
 baseline=im.numpy();t=tr.numpy();baselinealpha=1-t;target,mask=base.get_image(row,S,'cpu');target=target.numpy();mask=mask.numpy();fixed=mask&(baselinealpha>.65);yy,xx=np.meshgrid(np.arange(S,dtype=np.float32),np.arange(S,dtype=np.float32),indexing='ij');rays=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1)@R;loaded=[]
 for q in sources:
  b=(a.assets/q['meshFile']).read_bytes();nv,ni=struct.unpack_from('<II',b);verts=np.frombuffer(b,dtype='<f4',count=nv*3,offset=8).reshape(-1,3);faces=np.frombuffer(b,dtype='<u4',count=ni,offset=8+nv*12).copy()
  pc=(verts-C)@R.T;z=pc[:,2];uv=pc[:,:2]/np.maximum(z[:,None],.001)*[K[0,0],K[1,1]]+[K[0,2],K[1,2]];p=np.ascontiguousarray(np.column_stack([uv,z]),np.float32);depth=np.full((S,S),np.inf,np.float32);lib.render_depth(p.ctypes.data,faces.ctypes.data,len(faces)//3,S,S,depth.ctypes.data)
  rgb=np.array(Image.open(a.assets/q['colorFile']).convert('RGBA'),np.float32)/255;d=np.array(Image.open(a.assets/q['depthFile']).convert('RGBA'));dp=((d[:,:,0].astype(np.uint16)<<8)+d[:,:,1].astype(np.uint16))/65535*2048.;sigma=d[:,:,2].astype(np.float32)/255*128;op=d[:,:,3].astype(np.float32)/255;loaded.append((q,depth,rgb,dp.astype(np.float32),sigma,op))
 def sample(P,q,rgb,dep,sigma,op):
  R0=np.array(q['rotationWorldToCamera']);t0=np.array(q['translationLocal']);pc=P@R0.T+t0;z=pc[...,2];k=q['intrinsicsNormalized'];uv=pc[...,:2]/np.maximum(z[...,None],.01)*np.array(k[:2])+np.array(k[2:]);dv=uv*[dep.shape[1],dep.shape[0]]-.5;uv0=uv*[rgb.shape[1],rgb.shape[0]]-.5
  col=mod.remap(rgb,uv0);D0=mod.remap(dep,dv);S0=mod.remap(sigma,dv);A0=mod.remap(op,dv);tol=np.maximum(10,z*.022);agree=1-mod.smooth(abs(z-D0),tol*.4,tol);uncert=1-mod.smooth(S0,np.maximum(10,z*.03),np.maximum(22,z*.065));dist=np.linalg.norm(np.array(q['cameraWorldM'])-(C+O));w=(z>120)&(z<2048)&(col[...,3]>.99)&(A0>.6);return col[...,:3],w*agree*uncert*mod.smooth(A0,.6,.8)/(.5+dist/12),dist
 # Stencil-like nearest-source order. A fragment can be admitted by multiple
 # distinct views, or a bounded near-source texture when geometry agrees.
 order=sorted(range(len(loaded)),key=lambda i:np.linalg.norm(np.asarray(loaded[i][0]['cameraWorldM'])-(C+O)))
 output=baseline.copy();coverage=np.zeros((S,S),bool);bothCoverage=np.zeros_like(coverage);modeDetails=[]
 for i in order:
  q,dep,*_=loaded[i];hit=np.isfinite(dep)&~coverage;P=C+rays*np.where(hit,dep,0)[...,None]
  A=[];B=[];ds=[]
  for q0,_,rgb,dp,sigma,op in loaded:
   c,w,dist=sample(P,q0,rgb,dp,sigma,op);A.append(c);B.append(w);ds.append(dist)
  A=np.stack(A);B=np.stack(B);weights=np.zeros_like(B)
  for j in range(len(B)):
   for k in range(j+1,len(B)):
    wt=np.minimum(B[j],B[k])*(1-mod.smooth(np.max(abs(A[j]-A[k]),axis=-1),.05,.18));weights[j]+=wt;weights[k]+=wt
  den=weights.sum(0);two=(den>=.19)&hit;rgb=(A*weights[...,None]).sum(0)/np.maximum(den[...,None],1e-6);strength=mod.smooth(den,.10,.55)*.92
  output[two]=(rgb*strength[...,None]+output*(1-strength[...,None]))[two];coverage|=two;bothCoverage|=two
  ix=B.argmax(0);selected=np.take_along_axis(A,ix[None,...,None],axis=0)[0];best=np.take_along_axis(B,ix[None,...],axis=0)[0];ds0=np.array(ds)[ix];single=hit&~coverage&(best>.09)&(ds0<95)
  strength=.70+.25*(1-mod.smooth(ds0,8,95));output[single]=(selected*strength[...,None]+output*(1-strength[...,None]))[single];coverage|=single
  modeDetails.append({'sourceOrdinal':i,'two':int(two.sum()),'single':int(single.sum())})
 score=lambda x,k:float(np.mean(abs(x-target)[k]))
 changed=mask&coverage;report={'fixedPixels':int(fixed.sum()),'eligiblePixels':int(mask.sum()),'coveredByPhotoMesh':int(changed.sum()),'twoViewPixels':int((bothCoverage&mask).sum()),'baselineFixedMAE':score(baseline,fixed),'meshFixedMAE':score(output,fixed),'baselineAllStaticMAE':score(baseline,mask),'meshAllStaticMAE':score(output,mask),'baselineChangedMAE':score(baseline,changed),'meshChangedMAE':score(output,changed),'sourceVotes':modeDetails,'limits':'Direct geometry raster, same independent color holdout and prior calibrated pose. Inferred depth remains; static mask manually traced. Single source bounded to 95 m, multi-view support elsewhere.'}
 for label,im in [('reference',target),('baseline',baseline),('mesh',output)]:Image.fromarray(np.uint8(np.clip(im,0,1)*255+.5)).resize((S,S*3//4),Image.Resampling.LANCZOS).save(a.out/(label+'.jpg'),quality=95)
 (a.out/'report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':main()
