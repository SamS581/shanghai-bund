"""Full-route bounded 2026 measured foliage occupancy, individual native
metric stereo and independent TRAIN-role semantic camera tests. Excludes
whole appearance holdout source content. Not visual hull filling, no leaf
identities, no geometry inserted yet."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');o=p/'route-native-canopy-1410';o.mkdir(exist_ok=True);Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);T=[q for i,q in enumerate(Q) if i%4!=1];R=[q for i,q in enumerate(Q) if i%4==1];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];pitch=.50
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
P=[];I=[];C=[];labs={}
for j,q in enumerate(T):
 id=q['id'];d=np.load(Path('capture/depth')/(id+'.npz'));h,w=d['shape'];idx=d['index'];v,u=np.divmod(idx,w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=(ray@np.asarray(q['rotationCameraToWorld']).T)*d['depth'][:,None]+q['cameraLocalM'];L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));labs[id]=L;l=L[np.clip(((v+.5)/h*L.shape[0]).astype(int),0,L.shape[0]-1),np.clip(((u+.5)/w*L.shape[1]).astype(int),0,L.shape[1]-1)];left=np.interp(X[:,2],E[:,0],E[:,1]+E[:,2]);margin=left-X[:,0];rel=X[:,1]-gy(X[:,0],X[:,2]);ok=(l==8)&(d['agree']>=1)&(d['depth']<60)&(X[:,2]>E[0,0])&(X[:,2]<E[-1,0])&(margin>.8)&(margin<42)&(rel>1.6)&(rel<23.)
 if not ok.any():continue
 im=np.asarray(Image.open(Path('capture/train')/(id+'-rgb.webp')).convert('RGB'));rgb=im[np.clip(((v+.5)/h*im.shape[0]).astype(int),0,im.shape[0]-1),np.clip(((u+.5)/w*im.shape[1]).astype(int),0,im.shape[1]-1)];P.append(X[ok].astype('f4'));I.append(np.full(ok.sum(),j,'i2'));C.append(rgb[ok])
P=np.concatenate(P);I=np.concatenate(I);C=np.concatenate(C);print('fit cameras',len(T),'reserve',len(R),'static vegetation stereo',len(P),flush=True)
for q in R:labs[q['id']]=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')))
F=[];Vcolor=[];Fs=[];Fd=[];rows=[];proof=Image.new('RGB',(1200,540),'#252a30');dr=ImageDraw.Draw(proof);dr.text((20,8),'Full route native stereo foliage: bounded corroborated cells, x vs route station',fill='white')
def observe(V,cams):
 veg=np.zeros(len(V),'i2');sky=np.zeros(len(V),'i2');see=np.zeros(len(V),'i2');hitCam=0
 for q in cams:
  X=(V-np.asarray(q['cameraLocalM']))@np.asarray(q['rotationCameraToWorld']);dd=np.linalg.norm(X,axis=1);u=(np.arctan2(X[:,0],-X[:,2])/(2*np.pi))%1.;v=.5-np.arcsin(np.clip(X[:,1]/np.maximum(dd,1e-8),-1,1))/np.pi;L=labs[q['id']];h,w=L.shape;lab=L[np.clip((v*h).astype(int),0,h-1),(u*w).astype(int)%w];ok=(dd>3)&(dd<75);see+=ok;veg+=ok&(lab==8);sky+=ok&(lab==10)
  if ok.any():hitCam+=1
 return veg,sky,see,hitCam
for ti,t in enumerate(G['tiles']):
 z0,z1=t['boundsXZ'][1::2];mask=(P[:,2]>=z0-.6)&(P[:,2]<z1+.6);ps=P[mask];ix=I[mask];co=C[mask]
 if not len(ps):continue
 vox=(np.unique(np.floor(ps/pitch).astype('i4'),axis=0)+.5)*pitch;vox=vox[(vox[:,2]>=z0)&(vox[:,2]<z1)];neighbors=cKDTree(ps).query_ball_point(vox,.69);sup=[];span=[];rgb=[]
 for v,n in zip(vox,neighbors):
  ii=np.unique(ix[n]);sup.append(len(ii));span.append(np.ptp([T[j]['cameraLocalM'][2] for j in ii]) if len(ii)>1 else 0.);rgb.append(np.median(co[n],axis=0) if len(n) else [0,0,0])
 sup=np.asarray(sup);span=np.asarray(span);rgb=np.asarray(rgb);raw=(sup>=3)&(span>4.0);V=vox[raw];s=sup[raw];c=rgb[raw];assert len(V)>0,(t['tile'],len(ps));cams=[q for q in T if z0-50<q['cameraLocalM'][2]<z1+50];reserve=[q for q in R if z0-50<q['cameraLocalM'][2]<z1+50];ve,sk,se,_=observe(V,cams);keep=(ve>=3)&(sk<=1)&(ve/np.maximum(se,1)>.38);rv,rs,re,rc=observe(V,reserve)
 # Hold out actual train-role camera directions; compare aggregate visible
 # semantic green / sky evidence (not source RGB fitting).
 def fr(k):
  n=int(re[k].sum());return {'greenFraction':float(rv[k].sum()/max(1,n)),'skyFraction':float(rs[k].sum()/max(1,n)),'eligibleRays':n}
 old=fr(np.ones(len(V),bool));new=fr(keep);qual=bool(keep.sum()>30 and new['greenFraction']>old['greenFraction'] and new['skyFraction']<old['skyFraction']+.002 and new['skyFraction']<.035)
 row={'tile':t['tile'],'rawStereoPoints':len(ps),'multiCameraVoxels':len(V),'candidateCorroboratedCells':int(keep.sum()),'qualified':qual,'reservedCameraCount':rc,'priorReserved':old,'candidateReserved':new,'medianStereoSupport':float(np.median(s[keep])) if keep.any() else None};rows.append(row);print(row,flush=True)
 if not qual:continue
 F.append(V[keep]);Vcolor.append(c[keep]);Fs.append(s[keep]);Fd.append(ve[keep]);# proof is actual geometry map, not render
 for x,y,z in V[keep][::3]:
  a=40+(z-E[0,0])/(E[-1,0]-E[0,0])*1120;b=500-(x+50)/160*445;dr.ellipse((a-2,b-2,a+2,b+2),fill=(55,205,110))
for i in range(-200,301,50):
 x=40+(i-E[0,0])/(E[-1,0]-E[0,0])*1120;dr.line((x,40,x,510),fill='#53616b');dr.text((x-12,513),str(i)+'m',fill='white')
assert F;V=np.concatenate(F);rgba=np.concatenate(Vcolor);ss=np.concatenate(Fs);vs=np.concatenate(Fd);np.savez_compressed(o/'route-corroborated-canopy-1410-private.npz',positions=V.astype('f4'),sourceDuskRGB=rgba.astype('u1'),stereoSupport=ss,semanticSupport=vs,pitchM=pitch)
proof.save(o/'route-canopy-1410-private.jpg',quality=94);rep={'fitDuskCameras':len(T),'geometryReservedCameras':len(R),'actualStereoVegetationPoints':len(P),'qualifiedRouteTiles':sum(q['qualified'] for q in rows),'qualifiedVoxelCenters':len(V),'pitchM':pitch,'medianStereoSupport':float(np.median(ss)),'rows':rows,'limits':'Actual source stereo and reserved semantic ray checks; partial view-dependent occlusion, approximate ground/geometry; no exact botanical species or individual leaves, no rendered improvement yet.'};(o/'route-canopy-1410-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='rows'},flush=True)
