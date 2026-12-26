"""Corroborate dense 2026 metric vegetation stereo with independently
calibrated 2025 original day image silhouettes. Bounded canopy voxels,
not visual-hull volume or individual leaf reconstruction. Source subset
held out for geometry verification; whole-photo appearance reserves unused."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');root=p/'north-context-1016/active-day-1104/day-coverage-1342/sfm-1349';o=root/'cross-date-canopy-1386';o.mkdir(exist_ok=True);E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];F=json.load(open(root/'native-joints-1381/rectangle-fit-1382/phase-poses-1384-private.json'))['poses'];cv2.setNumThreads(1)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
Q=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and 15<q['cameraLocalM'][2]<180];P=[];I=[]
for j,q in enumerate(Q):
 id=q['id'];f=Path('capture/depth')/(id+'.npz')
 if not f.exists():continue
 D=np.load(f);h,w=D['shape'];idx=D['index'];v,u=np.divmod(idx,w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=ray@np.asarray(q['rotationCameraToWorld']).T*D['depth'][:,None]+q['cameraLocalM'];L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));lh,lw=L.shape;lab=L[np.clip(((v+.5)/h*lh).astype(int),0,lh-1),np.clip(((u+.5)/w*lw).astype(int),0,lw-1)];rel=X[:,1]-gy(X[:,0],X[:,2]);left=np.interp(X[:,2],E[:,0],E[:,1])+np.interp(X[:,2],E[:,0],E[:,2]);margin=left-X[:,0]
 keep=(lab==8)&(D['agree']>=1)&(D['depth']<90)&(X[:,2]>40)&(X[:,2]<145)&(margin>.7)&(margin<42)&(rel>2.0)&(rel<21.)
 if keep.any():P.append(X[keep]);I.append(np.full(keep.sum(),j,'i4'))
P=np.concatenate(P);I=np.concatenate(I);pitch=.45;V=(np.unique(np.floor(P/pitch).astype('i4'),axis=0)+.5)*pitch;tree=cKDTree(P);neighbors=tree.query_ball_point(V,.68);support=np.array([len(np.unique(I[z])) for z in neighbors]);V=V[support>=3];support=support[support>=3];assert len(V)>100
# Green masks gated by conservative tree polygons, direct original 2025 photos.
# Coordinates at 768x576, only geometry-known leafy areas as viewed in
# training contact. Green threshold is conservative and ignores dark
# unknown pixels; sky contradiction broad bright neutral cloud.
sources={'old-00':[(0,0),(260,0),(260,340),(0,340)],'old-01':[(0,0),(240,0),(240,340),(0,340)],'old-02':[(0,0),(195,0),(195,340),(0,340)],'old-03':[(0,0),(200,0),(200,340),(0,340)],'old-04':[(0,0),(275,0),(275,340),(0,340)],'old-05':[(0,0),(320,0),(320,350),(0,350)],'new-01':[(0,0),(125,0),(125,330),(0,330)],'new-06':[(0,0),(80,0),(80,320),(0,320)],'new-13':[(0,0),(360,0),(360,345),(0,345)]}
reserve={'old-01','old-05','new-13'};train=[k for k in sources if k not in reserve];hits=[];skies=[];seen=[];cols=[];rows=[];images={};UV={}
for key in sources:
 name='wp/'+key+'.jpg';q=F[name];im=np.asarray(Image.open(root/'images'/name).convert('RGB').resize((1536,1152)));h,w=im.shape[:2];R=im.astype('f4')/255;hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV);m=np.zeros((h,w),'u1');cv2.fillPoly(m,[np.array(sources[key],dtype='i4')*2],1)
 green=(m>0)&(R[...,1]>R[...,0]*1.035)&(R[...,1]>R[...,2]*1.095)&(hsv[...,0]>28)&(hsv[...,0]<99)&(hsv[...,1]>22)&(R[...,1]>.07)
 # Green mask dilation only 2px at half-native; sky exclusion separately.
 green=cv2.dilate(green.astype('u1'),np.ones((5,5),'u1'))>0;lum=R@np.array([.2126,.7152,.0722]);sky=(lum>.61)&(R.max(-1)-R.min(-1)<.18);sky=cv2.erode(sky.astype('u1'),np.ones((7,7),'u1'))>0
 X=(V-np.asarray(q['C']))@np.asarray(q['R']).T;z=X[:,2];f=X[:,:2]/np.maximum(z[:,None],.02);rr=(f*f).sum(1);a,b=q['radial'];f*=1+a*rr[:,None]+b*rr[:,None]**2;fx,fy,cx,cy=np.asarray(q['Knormalized'])*[w,h,w,h];uv=f*[fx,fy]+[cx,cy];i=np.rint(uv).astype('i4');ok=(z>3)&(z<90)&(i[:,0]>=0)&(i[:,0]<w)&(i[:,1]>=0)&(i[:,1]<h);ii=i.clip([0,0],[w-1,h-1]);hit=ok&green[ii[:,1],ii[:,0]];sk=ok&sky[ii[:,1],ii[:,0]];hits.append(hit);skies.append(sk);seen.append(ok);cols.append(R[ii[:,1],ii[:,0]]);images[key]=im;UV[key]=uv
 rows.append({'source':key,'role':'geometry-reserve' if key in reserve else 'fit','visibleStereoVoxels':int(ok.sum()),'greenHits':int(hit.sum()),'skyContradictions':int(sk.sum())})
hits=np.asarray(hits);skies=np.asarray(skies);seen=np.asarray(seen);cols=np.asarray(cols);keys=list(sources);T=np.array([keys.index(k) for k in train]);RV=np.array([keys.index(k) for k in reserve]);# require distinct west/east camera stations observed
groups=np.asarray([0 if F['wp/'+k+'.jpg']['C'][0]<19 else 1 for k in keys]);h0=hits[T].sum(0);s0=skies[T].sum(0);cross=(hits[T[groups[T]==0]].sum(0)>0)&(hits[T[groups[T]==1]].sum(0)>0);keep=(h0>=2)&cross&(s0==0);assert keep.sum()>30
color=np.zeros((len(V),3),'f4')
for k in np.flatnonzero(keep):color[k]=np.median(cols[T[hits[T,k]],k],axis=0)
# Evaluate held-out geometry-only rays: green if seen and no competing
# background sky, compare original dense stereo vs qualified selection.
checks=[]
for i in RV:
 a=seen[i];b=keep&a
 checks.append({'source':keys[i],'allVisibleVoxels':int(a.sum()),'selectedVisibleVoxels':int(b.sum()),'rawGreenFraction':float(hits[i,a].mean()) if a.any() else None,'selectedGreenFraction':float(hits[i,b].mean()) if b.any() else None,'rawSkyFraction':float(skies[i,a].mean()) if a.any() else None,'selectedSkyFraction':float(skies[i,b].mean()) if b.any() else None})
print(checks,flush=True)
np.savez_compressed(o/'corroborated-day-canopy-1386-private.npz',positions=V[keep],color=color[keep],stereoSupport=support[keep],daySupport=h0[keep],pitchM=pitch)
proof=Image.new('RGB',(3*512,3*415),'#222');dr=ImageDraw.Draw(proof)
for j,key in enumerate(keys):
 im=Image.fromarray(images[key]).resize((512,384));g=ImageDraw.Draw(im);uv=UV[key]/3
 for k in np.flatnonzero(keep&seen[j])[::3]:
  x,y=uv[k];g.ellipse((x-1.5,y-1.5,x+1.5,y+1.5),fill=(80,255,95))
 x=j%3*512;y=j//3*415;proof.paste(im,(x,y));dr.text((x+3,y+389),key+' '+('reserved' if key in reserve else 'fit')+' | corroborated points',fill='white')
proof.save(o/'canopy-1386-private.jpg',quality=93);rep={'trainingDuskCameras':len(Q),'denseStereoVegetationPoints':len(P),'multiCameraStereoVoxels':len(V),'qualifiedCrossDateVoxels':int(keep.sum()),'pitchM':pitch,'medianStereoSupport':float(np.median(support[keep])),'medianDaySupport':float(np.median(h0[keep])),'daySourceChecks':rows,'geometryReserveChecks':checks,'limits':'Actual stereo from 2026 and 2025 geometry-registered green image evidence; color only from day train source. Different dates/season and approximate poses, not measured individual leaves. Green mask conservative; seed selection and reserve projection only, no actual render.'};(o/'canopy-1386-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
