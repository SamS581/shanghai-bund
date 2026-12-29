"""Multi-tile corrected visible deck plane sweep. Only explicitly verified
training panoramas contribute. Each surface fits a local elevation correction
from textured multi-view consensus and retains diagnostic confidence; no
automatic change or reserve tuning."""
import json,numpy as np,warnings
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent
A=json.load(open(R/'connected-upper-path-section-audit-private.json'));Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));parts={q['row']:q['part']for q in json.load(open(R/'northern-west-extended-camera-private.json'))};train=[i for i,p in parts.items() if p=='training'];print('eligible training cameras',len(train),flush=True)
imgs={i:np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB').resize((2048,1024),Image.Resampling.LANCZOS)).astype(np.float32)/255 for i in train};rng=np.random.default_rng(42);records=[];previews=[]
for d in A['sections']:
 if 'visiblePlane' not in d or d['visibleHits']<95 or d['fitMedianResidualM']>.25 or not 44<=d['row']<=65:continue
 i=d['row'];center=np.asarray(d['center']);F=np.asarray(d['forward']);U=np.asarray(d['side']);p=np.asarray(d['visiblePlane']);near=sorted(train,key=lambda j:float(np.linalg.norm(C[j]-C[i])))[:7]
 near=[j for j in near if np.linalg.norm(C[j]-C[i])<43]
 if len(near)<5:continue
 xs=np.arange(-6.5,6.51,.10);ys=np.arange(-4.2,4.21,.10);X,Y=np.meshgrid(xs,ys);XY=center+X[...,None]*F+Y[...,None]*U;Z0=p[0]*X+p[1]*Y+p[2];W=np.zeros((*Z0.shape,3));W[...,:2]=XY
 def sample(j):
  W0=W[...,[0,2,1]]*[1,1,-1];ray=W0-C[j];dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);l=ray@rot[j];theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=imgs[j];h,w=im.shape[:2];x=(theta/(2*np.pi)+.5)*w-.5;y=np.clip((.5-e/np.pi)*h-.5,0,h-1);p=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap',prefilter=False) for k in range(3)],-1);v=p.mean(-1);chrom=p.max(-1)-p.min(-1);valid=(ray[...,1]<-.12)&(dist<34)&(dist>2.5)&(chrom<.22)&(v>.15)&(v<.87);return np.where(valid[...,None],p,np.nan)
 offsets=np.linspace(-.75,.45,21);cost=[]
 for dz in offsets:
  W[...,2]=Z0+dz;V=np.stack([sample(j)for j in near]).mean(-1);gx=(V[:,:,2:]-V[:,:,:-2])*.5;gy=(V[:,2:,:]-V[:,:-2,:])*.5;gx=np.pad(gx,((0,0),(0,0),(1,1)),constant_values=np.nan);gy=np.pad(gy,((0,0),(1,1),(0,0)),constant_values=np.nan)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');med=np.nanmedian(V,axis=0);de=abs(V-med);n=np.sum(np.isfinite(de)&(de<.065),axis=0);err=np.nanmedian(de,axis=0);mx=np.nanmedian(gx,axis=0);my=np.nanmedian(gy,axis=0);mag=np.sqrt(mx**2+my**2);dg=np.sqrt((gx-mx)**2+(gy-my)**2);ge=np.nanmedian(dg,axis=0);agree=np.sum(np.isfinite(dg)&(dg<.025)&((gx*mx+gy*my)>0),axis=0)
  good=(n>=3)&(agree>=3)&(mag>.013)&np.isfinite(err)&np.isfinite(ge);s=np.where(good,(err+.02)/(mag+.025)+ge/(mag+.025)+.1*(len(near)-n),np.inf);cost.append(s.astype(np.float32))
 S=np.stack(cost);best=np.argmin(S,axis=0);lowest=np.min(S,axis=0);second=np.min(np.where(abs(np.arange(len(offsets))[:,None,None]-best[None])>=3,S,np.inf),axis=0);z=offsets[best];conf=np.divide(second-lowest,np.maximum(lowest,.15),out=np.zeros_like(lowest),where=np.isfinite(second)&np.isfinite(lowest));valid=np.isfinite(lowest)&(conf>.35)&(best>0)&(best<len(offsets)-1)
 rec=dict(row=i,trainingRows=near,confidentPoints=int(valid.sum()),gridStepM=.1)
 if valid.sum()>30:
  x=X[valid];y=Y[valid];v=z[valid];w=np.clip(conf[valid],.35,3.);B=np.c_[x,y,np.ones(len(x))];bestfit=None
  for _ in range(250):
   k=rng.choice(len(x),3,replace=False);P=np.linalg.lstsq(B[k],v[k],rcond=None)[0]
   if max(abs(P[:2]))>.06:continue
   res=abs(B@P-v);inl=res<.12;sc=float(w[inl].sum())
   if bestfit is None or sc>bestfit[0]:bestfit=(sc,inl)
  if bestfit:
   inl=bestfit[1];fit=np.linalg.lstsq(B[inl]*w[inl,None]**.5,v[inl]*w[inl]**.5,rcond=None)[0];res=np.abs(B[inl]@fit-v[inl]);span=np.ptp(np.c_[x[inl],y[inl]],axis=0);rec.update(inlierCount=int(inl.sum()),inlierFraction=float(inl.mean()),offsetPlane=fit.tolist(),medianResidualM=float(np.median(res)),spanM=span.tolist(),qualified=bool(inl.sum()>80 and span[0]>7 and span[1]>4 and np.median(res)<.09 and inl.mean()>.20))
 print({k:v for k,v in rec.items() if k!='offsetPlane'},flush=True);records.append(rec);np.savez_compressed(R/f'connected-upper-path-section-{i}-sweep-private.npz',x=xs,y=ys,baseHeight=Z0,bestOffset=z,valid=valid,confidence=conf)
 hue=np.clip((z+.75)/1.2,0,1);rgb=np.stack([hue,1-abs(2*hue-1),1-hue],-1);rgb[~valid]=0;previews.append((i,rgb,rec))
if previews:
 im=Image.new('RGB',(960,((len(previews)+2)//3)*210),'#222');g=ImageDraw.Draw(im)
 for k,(i,rgb,rec) in enumerate(previews):
  x=(k%3)*320;y=(k//3)*210;im.paste(Image.fromarray(np.uint8(rgb*255)).resize((320,180)),(x,y+20));g.text((x+4,y+4),f'Section {i} | {rec["confidentPoints"]} confident | qualified {rec.get("qualified",False)}',fill='white')
 im.save(R/'connected-upper-path-section-sweep-proof-private.jpg',quality=93)
(R/'connected-upper-path-section-plane-fits-private.json').write_text(json.dumps(records,indent=2));print('sections',len(records),'qualified',sum(x.get('qualified',False)for x in records),flush=True)
