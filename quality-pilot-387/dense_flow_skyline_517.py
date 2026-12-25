"""Training-only dense flow triangulation for independently supported skyline depth.
Parallel world-facing calibrated cameras; bidirectional flow, epipolar and
multi-baseline consistency filters. No holdout input or synthesized colors."""
import json, numpy as np, cv2, time, sys
from pathlib import Path
from PIL import Image
cv2.setNumThreads(2)
p=Path('quality-pilot-387');src=p/'skyline-sweep-502';out=p/'skyline-flow-517';out.mkdir(exist_ok=True)
views=json.load(open(src/'views-private.json'));targets=[-130,55,220]
def read(q):
 a=np.asarray(Image.open(src/(q['id']+'.jpg')).convert('RGB'));l=np.asarray(Image.open(src/(q['id']+'-label.png')))
 g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
 return a,l,g
def project(X,C,Cj,u,v,f,cx,cy):
 d=X-C[0];dj=X-Cj[0];return (f*(C[2]-Cj[2]+d*u)/dj+cx-.5).astype('f4'),(cy-.5-f*(C[1]-Cj[1]+d*v)/dj).astype('f4')
def remap(a,x,y,mode=cv2.INTER_LINEAR,border=0):
 return cv2.remap(a,x.astype('f4'),y.astype('f4'),mode,borderMode=cv2.BORDER_CONSTANT,borderValue=border)
rows=[]
for target,depthname in zip(targets,['skyline-sweep-south-511','skyline-sweep-503','skyline-sweep-north-511']):
 q=min(views,key=lambda q:abs(q['z']-target));C=np.array(q['C']);H,W=q['shape'];f=q['f'];cx=W/2;cy=q['cy'];Y,X=np.mgrid[:H,:W].astype('f4');u=(X+.5-cx)/f;v=(cy-Y-.5)/f
 old=np.load(p/depthname/'depth-private.npz');alpha=old['alpha'];A,L,G=read(q);D0=np.nan_to_num(old['depthX'],nan=850).astype('f4')
 ds=[];scores=[];pair=[]
 refs=[r for r in views if 40<abs(r['z']-q['z'])<180];refs=sorted(refs,key=lambda r:abs(abs(r['z']-q['z'])-95))[:6]
 for r in refs:
  T=np.array(r['C']);B,BL,BG=read(r)
  # Forward DIS with prior global depth, inverse with constant 850m.
  x0,y0=project(D0,C,T,u,v,f,cx,cy);init=np.stack([x0-X,y0-Y],-1).astype('f4');dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);dis.setFinestScale(0);flow=dis.calc(G,BG,init)
  rx,ry=project(np.full((H,W),850,'f4'),T,C,u,v,f,cx,cy);rev=dis.calc(BG,G,np.stack([rx-X,ry-Y],-1).astype('f4'))
  bx=X+flow[...,0];by=Y+flow[...,1];ba=remap(rev,bx,by);fb=np.linalg.norm(flow+ba,axis=-1)
  ub=(bx+.5-cx)/f;vb=(cy-by-.5)/f;au=u-ub;av=v-vb;bu=T[2]-C[2]+u*C[0]-ub*T[0];bv=T[1]-C[1]+v*C[0]-vb*T[0];d=(au*bu+av*bv)/np.maximum(au**2+av**2,1e-8)
  px,py=project(d,C,T,u,v,f,cx,cy);epi=np.hypot(px-bx,py-by)
  bcolor=remap(B,bx,by).astype('f4');color=np.abs(A.astype('f4')-bcolor).mean(-1)/255
  valid=alpha&(bx>2)&(bx<W-3)&(by>2)&(by<H-3)&(fb<1.2)&(epi<.85)&(color<.13)&(d>370)&(d<2000)&np.isin(remap(BL,bx,by,cv2.INTER_NEAREST,255),[2,3,4,5,6,7,8,9])
  # Dissimilar patches can yield accidental FB checks in repetitive buildings;
  # require contrast as well as cross-baseline metric agreement.
  contrast=cv2.GaussianBlur(G.astype('f4')**2,(0,0),2)-cv2.GaussianBlur(G.astype('f4'),(0,0),2)**2
  valid&=contrast>10.
  ds.append(np.where(valid,d,np.nan).astype('f4'));scores.append(np.where(valid,fb+epi+color*4,np.inf).astype('f4'));pair.append({'referenceId':r['id'],'baselineM':float(abs(r['z']-q['z'])),'accepted':int(valid.sum()),'medianFB':float(np.median(fb[valid])) if valid.any() else None,'medianEpipolar':float(np.median(epi[valid])) if valid.any() else None})
  print(target,pair[-1],flush=True)
 D=np.stack(ds);S=np.stack(scores);# choose max metric agreement across refs, then best sum of errors
 valid=np.isfinite(D);counts=[];err=[]
 for k in range(len(D)):
  delta=np.abs(D-D[k]);ok=valid&valid[k]&(delta<np.maximum(17,.035*D[k]));counts.append(ok.sum(0));err.append(np.sum(np.where(ok,S,0),axis=0)/np.maximum(ok.sum(0),1))
 counts=np.stack(counts);err=np.stack(err);idx=np.argmax(counts-err*.01,axis=0);iy,ix=np.indices((H,W));best=D[idx,iy,ix];mask=valid&(np.abs(D-best)<np.maximum(17,.035*best));N=mask.sum(0);depth=np.nansum(np.where(mask,D,np.nan),axis=0)/np.maximum(N,1);good=(N>=3)&alpha
 # Agreement with old accepted plane sweep reported, but not required when 3
 # independent flow baselines agree. Reject isolated discontinuities.
 md=cv2.medianBlur(np.where(good,depth,D0).astype('f4'),3);good&=np.abs(depth-md)<np.maximum(25,.045*depth)
 overlap=good&old['valid'];diff=np.abs(depth[overlap]-old['depthX'][overlap])
 np.savez_compressed(out/(str(target)+'-flow-private.npz'),depthX=np.where(good,depth,np.nan).astype('f4'),valid=good,support=N.astype('u1'),alpha=alpha)
 cm=cv2.applyColorMap(np.uint8(np.clip((depth-370)/(2000-370),0,1)*255),cv2.COLORMAP_TURBO);cm[~good]=0;Image.fromarray(cm[...,::-1]).save(out/(str(target)+'-depth.png'))
 row={'anchorId':q['id'],'anchorZ':q['z'],'referencePairs':pair,'flowConsensus':int(good.sum()),'oldSweepAccepted':int(old['valid'].sum()),'overlap':int(overlap.sum()),'medianOverlapDepthDifferenceM':float(np.median(diff)) if diff.size else None,'flowOnly':int((good&~old['valid']).sum()),'supportMin':3}
 rows.append(row);(out/'report.json').write_text(json.dumps({'trainingOnly':True,'anchors':rows,'limits':'Dense photometric flow is vulnerable to large occlusions and repetitive façade patterns; source-level consistency is not independent scene accuracy. Do not select without actual holdouts.'},indent=2));print(row,flush=True)
