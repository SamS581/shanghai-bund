"""Experimental broad distant city photogrammetry from independent calibrated
training photographs. Build two depth maps with robust cross-view appearance
support; independently verify corresponding depth and reject sky/foreground.
Produces private intermediate evidence, no scene selection."""
import numpy as np, json
from pathlib import Path
from scipy.ndimage import binary_propagation,gaussian_filter1d,gaussian_filter,uniform_filter,map_coordinates
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))}
A=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));off={int(i):np.array(v) for i,v in A['independentAnchorOffsets'].items()}
B=json.load(open(R/'west-dual-anchor-differential-private.json'));corr={int(i):v for i,v in B['corrections'].items()}
ids=[45,46,52,56,59,66,68,70,74,78,80,82];assert all(cs[i]['part']=='training' and i in corr for i in ids)
ims={i:np.asarray(Image.open(R/f"{cs[i]['prefix']}-training{i}-private.jpg").convert('RGB')).astype(np.float32)/255 for i in ids}
def transform(i):
 d=corr[i];v=np.array([d['relativeDx'],d['relativeDy']]);w=d['xMagnolia']-d['xClock'];M=np.eye(2)-np.outer(v,[1.,0.])/w
 t=M@off[i]+v*d['xMagnolia']/w
 return M,t
def proj(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;xy=np.asarray(q['principal'])+q['focalPx']*v[...,:2]/v[...,2,None];M,t=transform(i);return xy@M.T+t,v[...,2]
def rays(i,xy):
 q=cs[i];M,t=transform(i);uv=(xy-t)@np.linalg.inv(M).T
 v=(uv-np.asarray(q['principal']))/q['focalPx']
 return np.concatenate([v,np.ones(v.shape[:-1]+(1,))],axis=-1)@np.array(q['cameraFrame'])
def sky_mask(im):
 h,w=im.shape[:2];profile=[]
 for y in range(h):
  row=im[y];good=(row[:,0]>.64)&(row[:,0]-row[:,2]>.06)&(row.mean(-1)>.55)
  profile.append(np.median(row[good],axis=0) if good.sum()>70 else np.full(3,np.nan))
 profile=np.array(profile);ix=np.arange(h)
 for k in range(3):
  valid=np.isfinite(profile[:,k]);profile[:,k]=gaussian_filter1d(np.interp(ix,ix[valid],profile[valid,k]),6)
 diff=np.sqrt(np.mean((im-profile[:,None,:])**2,-1));candidate=(diff<.075)&(im[:,:,0]>.61)&(im[:,:,0]-im[:,:,2]>.045);seed=np.zeros_like(candidate);seed[:3]=candidate[:3];return binary_propagation(seed,mask=candidate)
# Exclude moving boats, people, lamps and foreground; restrict center and upper
# city, leaving only a narrow lower skyline band with static feature support.
sky={i:sky_mask(im) for i,im in ims.items()}
def features(im):
 g=im@np.array([.299,.587,.114],dtype=np.float32);mean=gaussian_filter(g,2.1);contrast=g-mean
 return np.dstack((im,contrast)).astype(np.float32),g
F={i:features(im) for i,im in ims.items()}
def sample(a,uv):
 coords=[uv[...,1],uv[...,0]]
 if a.ndim==2:return map_coordinates(a,coords,order=1,mode='constant',cval=0,prefilter=False)
 return np.stack([map_coordinates(a[...,k],coords,order=1,mode='constant',cval=0,prefilter=False) for k in range(a.shape[-1])],-1)
# Calibrated reciprocal depth sampled regularly; more useful precision at long range.
rng=1/np.linspace(1/115,1/3600,144)
def sweep(i,region,neighbors):
 x0,x1,y0,y1=region;xx,yy=np.meshgrid(np.arange(x0,x1,2),np.arange(y0,y1,2));uv=np.stack((xx,yy),-1);ray=rays(i,uv)
 ref=F[i][0][yy,xx];g=F[i][1]
 variance=gaussian_filter(g*g,2.)-gaussian_filter(g,2.)**2
 # Bright colored foreground lamps and sky excluded; keep dark/mid gray/brown skyline.
 mask=(~sky[i][yy,xx])&(ref[...,:3].mean(-1)<.70)&(ref[...,:3].max(-1)-ref[...,:3].min(-1)<.24)&(variance[yy,xx]>.00008)
 costs=[];goodcount=[];baselines=[]
 for j in neighbors:baselines.append(float(np.linalg.norm(C[i]-C[j])))
 for z in rng:
  P=C[i]+ray*z;cs0=[];ns=[]
  for j in neighbors:
   pos,depth=proj(j,P);w=sample(F[j][0],pos);sk=sample(sky[j].astype(np.float32),pos)
   # Source images of exactly the same geometry may differ slightly in
   # exposure; local luminance contrast adds stable matching evidence.
   d=np.mean(abs(w[...,:3]-ref[...,:3]),-1)+1.4*abs(w[...,3]-ref[...,3])
   d=uniform_filter(d,3)
   valid=(pos[...,0]>4)&(pos[...,0]<1496)&(pos[...,1]>5)&(pos[...,1]<385)&(depth>0)&(sk<.15)
   d=np.where(valid,d,.35);cs0.append(d);ns.append(valid&(d<.07))
  cc=np.stack(cs0);count=np.sum(np.stack(ns),axis=0);best=np.partition(cc,3,axis=0)[:4].mean(0)
  costs.append(best+np.maximum(0,4-count)*.012);goodcount.append(count)
 cost=np.stack(costs);count=np.stack(goodcount);best=np.argmin(cost,axis=0);d=rng[best];v=np.take_along_axis(cost,best[None],axis=0)[0];support=np.take_along_axis(count,best[None],axis=0)[0];other=np.min(np.where(abs(np.arange(len(rng))[:,None,None]-best[None])>4,cost,np.inf),axis=0)
 confidence=(other-v);valid=mask&(v<.065)&(support>=4)&(confidence>.002)&(best>0)&(best<len(rng)-1)
 print('ref',i,'valid',int(valid.sum()),'cost med',float(np.median(v[valid])) if valid.any() else None,'depth med',float(np.median(d[valid])) if valid.any() else None,flush=True)
 return dict(ref=i,uv=uv,depth=d,mask=valid,cost=v,support=support,confidence=confidence,world=C[i]+ray*d[...,None],source=ref[...,:3])
if __name__=='__main__':
 maps=[sweep(52,(490,1490,100,286),[45,46,59,66,68,70,74,78,80,82]),sweep(78,(490,1490,100,300),[45,46,52,56,59,66,68,70,74,82])]
 out=[];sheet=Image.new('RGB',(1000,400),'#222');draw=ImageDraw.Draw(sheet)
 for k,q in enumerate(maps):
  o=maps[1-k];pos,z=proj(o['ref'],q['world']);xy=(pos-o['uv'][0,0])/2
  ox=np.rint(xy[...,0]).astype(int);oy=np.rint(xy[...,1]).astype(int)
  oh,ow=o['mask'].shape;incoming=(ox>=0)&(ox<ow)&(oy>=0)&(oy<oh)&(z>0);ox=ox.clip(0,ow-1);oy=oy.clip(0,oh-1)
  # Independent reference estimates need agree in depth and reprojected source location.
  delta=abs(o['depth'][oy,ox]-z)/np.maximum(z,1.)
  valid=q['mask']&incoming&o['mask'][oy,ox]&(delta<.10)
  print('ref',q['ref'],'cross supported',int(valid.sum()),'median rel scatter',float(np.median(delta[valid])) if valid.any() else None,flush=True)
  q['crossMask']=valid
  hue=np.uint8(np.clip((np.log(q['depth'])-np.log(115))/(np.log(3600)-np.log(115))*255,0,255));t=hue.astype(float)/255;rgb=np.uint8(np.stack([np.clip(2*t-.2,0,1),np.clip(1-abs(2*t-1),0,1),np.clip(1.2-2*t,0,1)],-1)*255);rgb[~valid]=0
  s=Image.fromarray(np.uint8(q['source']*255)).resize((500,175));d=Image.fromarray(rgb).resize((500,175));sheet.paste(s,(0,k*200+20));sheet.paste(d,(500,k*200+20));draw.text((4,k*200+4),f"Training reference {q['ref']}",fill='white');draw.text((505,k*200+4),f"Cross-supported independent depth: {int(valid.sum())}",fill='white')
  out.append(dict(reference=q['ref'],eligible=int(q['mask'].sum()),crossSupported=int(valid.sum()),medianRelativeDepthScatter=float(np.median(delta[valid])) if valid.any() else None))
  np.savez_compressed(R/f'northern-wide-multiview-{q["ref"]}-private.npz',**{k:v for k,v in q.items() if k!='ref'})
 sheet.save(R/'northern-wide-multiview-depth-review-private.jpg',quality=92);(R/'northern-wide-multiview-metrics-private.json').write_text(json.dumps(out,indent=2))
