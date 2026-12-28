"""Diagnostic differential source-camera correction from two separate fixed
landmarks: independently reconstructed Magnolia roof and Customs clock.
Training median anchor bias is removed, so model landmark offsets are not
treated as exact camera motion. Reserved target roof marks never calibrate
these cameras. Additional dome silhouette used as a separate audit when
observable. All exact marks and geometry remain local."""
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import label,gaussian_filter
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};D=json.load(open(R/'hsbc-customs-landmark-audit-private.json'))
clock=np.mean(D['landmark 178407318 part 617 luminous dial south']['bounds'],axis=0)[[0,2,1]]*[1,1,-1]
magnolia=np.asarray(json.load(open(R/'northern-skyline-independent-magnolia-roof-private.json'))['roof'])[:,[0,2,1]]*[1,1,-1]
def proj(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[...,:2]/v[...,2,None]+off[i]
out=[]
for i,q in cs.items():
 if i in (50,54,64,84):continue # visibly blurred source-only exclusion
 name=f"{q['prefix']}-{q['part']}{i}-private.jpg";im=np.asarray(Image.open(R/name).convert('RGB')).astype(float)/255;pred=proj(i,clock);M=proj(i,magnolia);xm=float((M[:,0].min()+M[:,0].max())*.5)
 x0=max(0,int(pred[0]-29));x1=min(1500,int(pred[0]+30));y0=max(0,int(pred[1]-31));y1=min(600,int(pred[1]+24));a=im[y0:y1,x0:x1];ys,xs=np.meshgrid(np.arange(y0,y1),np.arange(x0,x1),indexing='ij')
 warm=(a[:,:,0]>.72)&(a[:,:,1]>.62)&((a[:,:,1]-a[:,:,2])>.085)&((a[:,:,0]-a[:,:,1])<.24)
 # Select the largest coherent plausible bright circular face near the
 # independently projected south-facing dial. No target skyline data.
 lab,n=label(warm);cands=[]
 for k in range(1,n+1):
  m=lab==k
  if not 30<=m.sum()<=350:continue
  p=np.array([xs[m].mean(),ys[m].mean()]);e=np.ptp(np.c_[xs[m],ys[m]],axis=0)+1
  if not .62<e[0]/e[1]<1.60 or max(e)>27 or abs(p[1]-pred[1])>20:continue
  dist=np.linalg.norm(p-pred);cands.append((float(m.sum())/(1+dist*.035),p,int(m.sum())))
 if not cands:continue
 _,obs,N=max(cands,key=lambda t:t[0]);res=obs-pred
 out.append(dict(row=i,part=q['part'],predicted=pred.tolist(),observed=obs.tolist(),residual=res.tolist(),magnoliaX=xm,area=N))
train=np.array([a['residual']for a in out if a['part']=='training']);datum=np.median(train,axis=0);sol={}
for a in out:
 dx,dy=np.array(a['residual'])-datum;xm=a['magnoliaX'];xc=a['predicted'][0];L=xm-xc
 # Bound differential correction before observing any target or reserve
 # rooftop improvement. Preserve source projection monotonicity.
 if abs(L)<300 or abs(dx)>0.025*abs(L) or abs(dy)>0.025*abs(L):continue
 sol[a['row']]=dict(xMagnolia=xm,xClock=xc,relativeDx=float(dx),relativeDy=float(dy))
 print(a['row'],a['part'],'clock residual',np.round(a['residual'],2),'differential',np.round([dx,dy],2),'anchor span',round(L,1),flush=True)
sheet=Image.new('RGB',(800,((len(out)+1)//2)*130),'#222');draw=ImageDraw.Draw(sheet)
for j,a in enumerate(out):
 i=a['row'];q=cs[i];im=Image.open(R/f"{q['prefix']}-{q['part']}{i}-private.jpg").convert('RGB');g=ImageDraw.Draw(im);x,y=a['predicted'];u,v=a['observed'];g.ellipse((x-3,y-3,x+3,y+3),outline='cyan',width=2);g.ellipse((u-3,v-3,u+3,v+3),outline='lime',width=2);g.line((x,y,u,v),fill='red',width=1)
 l=max(0,int(x)-42);t=max(0,int(y)-40);im=im.crop((l,t,l+84,t+65)).resize((400,115));xx=j%2*400;yy=j//2*130;draw.text((xx+4,yy),f'{i} {a["part"]}',fill='white');sheet.paste(im,(xx,yy+15))
sheet.save(R/'west-dual-anchor-clock-overlays-private.jpg')
(R/'west-dual-anchor-differential-private.json').write_text(json.dumps(dict(datum=datum.tolist(),observations=out,corrections=sol,limits='Two fixed landmark relative image-space correction only, not a fully calibrated lens or target fit. Source clock face association and geometry uncertainty remain.'),indent=2))
print('accepted',len(sol),'train residual median',datum,flush=True)
