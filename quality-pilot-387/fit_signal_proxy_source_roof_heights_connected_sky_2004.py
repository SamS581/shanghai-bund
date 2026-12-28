"""Conservative multiview roof-height hypotheses for already visible mapped
plain proxy facade faces. Camera alignment anchors are independent of these
target roofs. Fit training only; no automatic scene selection."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import median_filter,binary_propagation,gaussian_filter1d
from scipy.optimize import minimize_scalar
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=np.load(R/'northern-proxy-facade-training-rays-private.npz');faces=Q['face'];Rows=Q['rows'];D=json.load(open(R/'northern-proxy-facade-face-audit-private.json'));A=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));off={int(i):np.array(v)for i,v in A['independentAnchorOffsets'].items()};B=json.load(open(R/'west-dual-anchor-differential-private.json'));corr={int(i):v for i,v in B['corrections'].items()};train=sorted(set(Rows.tolist()));ims={i:np.asarray(Image.open(R/f"{cs[i]['prefix']}-{cs[i]['part']}{i}-private.jpg").convert('RGB')).astype(float)/255 for i in train};assert all(cs[i]['part']=='training'for i in train)
def proj(i,P):
 P=np.asarray(P);q=cs[i];v=P[:,[0,2,1]]*[1,1,-1];d=(v-C[i])@np.array(q['cameraFrame']).T;xy=np.asarray(q['principal'])+q['focalPx']*d[:,:2]/d[:,2,None];xy+=off[i];dd=corr[i];w=(dd['xMagnolia']-xy[:,0])/(dd['xMagnolia']-dd['xClock']);xy[:,0]+=w*dd['relativeDx'];xy[:,1]+=w*dd['relativeDy'];return xy,d[:,2]
skyBy={}
for i,im in ims.items():
 # Estimate clear atmospheric color per image row from warm bright pixels.
 # Flood-connect eligible sky to the image top, rejecting internal warm
 # facade patches. Use smooth row color in place of arbitrary RGB ranges.
 h,w=im.shape[:2];profile=[]
 for y in range(h):
  row=im[y];eligible=(row[:,0]>.64)&((row[:,0]-row[:,2])>.06)&(row.mean(-1)>.55)
  profile.append(np.median(row[eligible],axis=0) if eligible.sum()>70 else np.full(3,np.nan))
 profile=np.array(profile);ix=np.arange(h)
 for k in range(3):
  valid=np.isfinite(profile[:,k]);profile[:,k]=gaussian_filter1d(np.interp(ix,ix[valid],profile[valid,k]),sigma=6)
 diff=np.sqrt(np.mean((im-profile[:,None,:])**2,-1));candidate=(diff<.075)&(im[:,:,0]>.61)&((im[:,:,0]-im[:,:,2])>.045);seed=np.zeros_like(candidate);seed[:3]=candidate[:3];skyBy[i]=binary_propagation(seed,mask=candidate)
out=[]
for k,d in D.items():
 if d['trainingViewCount']<5 or d['samples']<30 or not d['material'].startswith('1651 mapped facade proxy'):continue
 V=np.array(d['vertices']);h=np.ptp(V[:,2]);roof=V[V[:,2]>=V[:,2].max()-.25]
 if not 10<h<180 or len(roof)!=2 or np.linalg.norm(roof[0]-roof[1])<5:continue
 r=Rows[faces==int(k)];obs=[];deltas=[]
 for i in np.unique(r):
  if i not in corr or (r==i).sum()<3:continue
  uv,z=proj(i,roof)
  if min(z)<100:continue
  L,R0=sorted(uv[:,0]);width=R0-L;y0=np.median(uv[:,1])
  if width<8 or not 85<y0<320 or L<8 or R0>1492:continue
  im=ims[i];left=max(2,int(L+width*.15));right=min(1498,int(R0-width*.15));yy0=max(15,int(y0-32));yy1=min(340,int(y0+32));xs=np.arange(left,right);env=[]
  if len(xs)<5:continue
  # The observed line must have actual sky immediately above and a
  # sustained cooler/darker facade below. This avoids lower wall ledges.
  sky=skyBy[i]
  solid=(~sky)&(im[:,:,0]<.82)&((im[:,:,0]-im[:,:,2])<.14)&(im.mean(-1)<.70)
  for x in xs:
   q=[]
   for y in range(yy0,yy1):
    if sky[y-5:y,x].sum()>=4 and solid[y:y+6,x].sum()>=4:
     q.append(y)
   env.append(min(q,key=lambda y:abs(y-y0))if q else np.nan)
  env=np.array(env);ok=np.isfinite(env)
  if ok.sum()<max(5,.6*len(xs)):continue
  top=float(np.median(env[ok]));spread=float(np.median(abs(env[ok]-top)))
  if spread>2.7:continue
  # Independently solve the same physical wall roof height from this view.
  def obj(delta):
   P=roof.copy();P[:,2]+=delta;q0,_=proj(i,P);x1,x2=q0[:,0];Y=np.interp(xs[ok],np.sort([x1,x2]),q0[np.argsort([x1,x2]),1]);return float(np.median(abs(Y-env[ok])))
  fit=minimize_scalar(obj,bounds=(-min(h*.5,35),35),method='bounded',options={'xatol':.05})
  if not fit.success or fit.fun>3.0 or abs(fit.x)<1.5:continue
  obs.append(dict(row=int(i),delta=float(fit.x),medianPixelResidual=float(fit.fun),roofObservedY=top,projectedX=[float(L),float(R0)],coverage=float(ok.mean())));deltas.append(float(fit.x))
 if len(obs)<4:continue
 d0=np.median(deltas);res=abs(np.array(deltas)-d0);good=res<3.5
 if good.sum()<4 or good.mean()<.7 or abs(d0)<3:continue
 val=dict(face=int(k),baseHeight=float(h),roofDeltaM=float(np.median(np.asarray(deltas)[good])),trainingInliers=int(good.sum()),candidateViews=len(obs),medianHeightScatterM=float(np.median(res[good])),observations=obs)
 out.append(val)
out.sort(key=lambda q:(-q['trainingInliers'],q['medianHeightScatterM']))
(R/'northern-proxy-roof-height-connected-sky-hypotheses-private.json').write_text(json.dumps(out,indent=2));print('qualified training hypotheses',len(out),flush=True)
for q in out[:15]:print({k:v for k,v in q.items()if k!='observations'},flush=True)
# Private source visual review only, no target holds used.
if out:
 n=min(8,len(out));sheet=Image.new('RGB',(960,n*125),'#222');draw=ImageDraw.Draw(sheet)
 for j,q in enumerate(out[:n]):
  V=np.asarray(D[str(q['face'])]['vertices']);roof=V[V[:,2]>=V[:,2].max()-.25]
  for t,o in enumerate(q['observations'][:3]):
   i=o['row'];a,_=proj(i,roof);b=roof.copy();b[:,2]+=q['roofDeltaM'];b,_=proj(i,b);im=Image.fromarray(np.uint8(ims[i]*255));g=ImageDraw.Draw(im);g.line([tuple(a[0]),tuple(a[1])],fill='yellow',width=2);g.line([tuple(b[0]),tuple(b[1])],fill='lime',width=2);cx=int(a[:,0].mean());cy=int((a[:,1].mean()+b[:,1].mean())*.5);box=(max(0,cx-80),max(0,cy-45),min(1500,cx+80),min(600,cy+45));tile=im.crop(box).resize((320,105));sheet.paste(tile,(t*320,j*125+20));draw.text((t*320+4,j*125+4),f"face {q['face']} view {i} delta {q['roofDeltaM']:.1f}m",fill='white')
 sheet.save(R/'northern-proxy-roof-height-connected-sky-overlays-private.jpg',quality=93)
