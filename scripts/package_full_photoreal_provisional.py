"""Provisional single dusk route: standard adaptive pilot, converted prior
low-resolution learned geometry, and measured-only static seed fallback.
Each splat is assigned exactly one longitudinal ownership tile; quality modes
are explicitly declared. Not a claim of full photoreal reconstruction.
"""
import argparse,gzip,io,json,shutil,zipfile
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from photoreal_ply import export_ply
C0=.28209479177387814
KEYS=['means','scales','quats','opacities','sh']
def read_legacy(repo):
 m=json.load(open(repo/'data/reconstruction/mapillary-384-merged-gaussian-browser.json'));v=m['model']
 def read(meta):
  raw=gzip.decompress(b''.join((repo/'public'/meta['assetPrefix']/p).read_bytes() for p in meta['model']['parts']));n=int.from_bytes(raw[:4],'little');return np.frombuffer(raw[4:],dtype='<f4').reshape(n,meta['strideFloats']).copy()
 a=read(v['base']);b=read(v['tile']);idx=np.frombuffer(gzip.decompress((repo/'public'/m['assetPrefix']/v['mergeIndex']).read_bytes()),dtype='<u4');assert len(np.unique(idx))==len(idx)
 a[idx]=b[:len(idx)];a=np.concatenate([a,b[len(idx):]]);resolution=np.full(len(a),v['base']['trainingResolution'],np.float32);resolution[idx]=v['tile']['trainingResolution'];resolution[-(len(b)-len(idx)):]=v['tile']['trainingResolution'];return a,resolution
def plane(x,z,g):
 A,B,C=g['planeYXZ'];y=A*x+B*z+C
 for b in g.get('planeBands',[]):
  A,B,C=b['planeYXZ'];lo,hi=b['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(A*x+B*z+C)*t
 return y
def initial(points,colors):
 k=min(7,len(points));d,i=cKDTree(points).query(points,k=k,workers=4);diff=points[i]-points[:,None];cov=np.einsum('nki,nkj->nij',diff,diff)/k
 val,R=np.linalg.eigh(cov);R=R[:,:,::-1].copy();R[:,:,2]*=np.sign(np.linalg.det(R))[:,None];s=np.clip(np.sqrt(np.maximum(val[:,::-1],.00015))*.70,.012,.50);q=Rotation.from_matrix(R).as_quat()[:,[3,0,1,2]]
 sh=np.zeros((len(points),9,3),np.float32);sh[:,0]=(colors-.5)/C0
 return dict(means=points.astype(np.float32),scales=np.log(s).astype(np.float32),quats=q.astype(np.float32),opacities=np.full(len(points),-.4,np.float32),sh=sh)
def rays(w,h):
 u,v=np.meshgrid((np.arange(w,dtype=np.float32)+.5)/w,(np.arange(h,dtype=np.float32)+.5)/h);az=u*2*np.pi;el=(.5-v)*np.pi;return np.stack([np.sin(az)*np.cos(el),np.sin(el),-np.cos(az)*np.cos(el)],-1)
def main():
 p=argparse.ArgumentParser()
 for k in ['repo','capture','originals','pilot','pilotManifest','far','ground','sky','water','out']:p.add_argument(k,type=Path)
 p.add_argument('--subset',type=int,default=0);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1)
 m=json.load(open(a.pilotManifest));origin=np.array(m['worldOriginM']);g=json.load(open(a.ground/'manifest.json'))
 with zipfile.ZipFile(a.capture) as cap:
  poses=sorted([q for q in json.load(cap.open('poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);path=np.array([q['cameraLocalM'] for q in poses]);route=np.array([path[0,2],path[-1,2]]);tree=cKDTree(path[:,::2]);lo,hi=route;pilotpath=np.array([v['cameraWorldM'] for v in m['views'] if v['role']=='train']);Plo,Phi=pilotpath[:,2].min(),pilotpath[:,2].max()
  # Legacy field preserves approximate former appearance only. Convert covariance and
  # local view-dependent logit colors around nearest path position to standard SH DC.
  v,res=read_legacy(a.repo);xyz=v[:,:3];r,nn=tree.query(xyz[:,::2],workers=4);cam=path[nn];d=cam-xyz;d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-8);color=1/(1+np.exp(-np.clip(v[:,12:15]+np.einsum('ncd,nd->nc',v[:,15:24].reshape(-1,3,3),d),-12,12)))
  A=v[:,3:12].reshape(-1,3,3).transpose(0,2,1);s=np.linalg.norm(A,axis=1);R=A/np.maximum(s[:,None,:],1e-8);assert np.max(abs(np.linalg.det(R)-1))<.03
  capScale=np.maximum(.08,r*(2.48/(res/2/np.tan(np.deg2rad(44))))*1.5);s*=np.minimum(1,capScale/np.maximum(s.max(1),1e-8))[:,None];quats=Rotation.from_matrix(R).as_quat()[:,[3,0,1,2]]
  sh=np.zeros((len(v),9,3),np.float32);sh[:,0]=(color-.5)/C0;op=np.clip(v[:,24],.001,.999);x,y,z=xyz.T;dy=y-plane(x,z,g);cx=np.interp(z,path[:,2],path[:,0])
  # Retain the near west and waterfront geometry; neither learned sky nor far
  # east city/ground is allowed to duplicate independent layers.
  keep=(r<140)&(x<cx+30)&(dy>-.6)&(abs(dy)>.20)&~((z>=Plo)&(z<=Phi))
  legacy={k:w[keep] for k,w in dict(means=xyz-origin,scales=np.log(np.maximum(s,1e-7)),quats=quats,opacities=np.log(op/(1-op)),sh=sh).items()}
  pilot0=np.load(a.pilot);pw=pilot0['means']+origin;px,py,pz=pw.T;dy=py-plane(px,pz,g);pcx=np.interp(pz,path[:,2],path[:,0]);k=(pz>=Plo)&(pz<=Phi)&(px<pcx+35)&(abs(dy)>.18)&(dy>-.6)
  pilot={k0:pilot0[k0][k] for k0 in KEYS}
  # Recover measured south-only geometry from source training stereo. Exclude
  # dense ground/sky/water and far-east points. No evaluation image is read.
  raw=[];rgb=[];counts=[]
  for q in poses:
   id=q['id'];C=np.array(q['cameraLocalM'])
   if C[2]<124 or Plo-10<=C[2]<=Phi+10:continue
   depth=np.load(io.BytesIO(cap.read('depth/'+id+'.npz')));h,w=depth['shape'];index=depth['index'];d=depth['depth'];lab=np.asarray(Image.open(io.BytesIO(cap.read('train/'+id+'-labels.png'))));lbl=cv2.resize(lab,(w,h),interpolation=cv2.INTER_NEAREST).ravel()[index]
   ray=rays(w,h).reshape(-1,3)[index]@np.asarray(q['rotationCameraToWorld'],np.float32).T;P=C+ray*d[:,None];x,y,z=P.T;dy=y-plane(x,z,g);cx=np.interp(z,path[:,2],path[:,0])
   keep=(d>.4)&(d<130)&np.isin(lbl,[2,3,4,5,6,7,8,9])&(x<cx+28)&(dy>-.5)&(abs(dy)>.18)&(z>124)&~((z>=Plo)&(z<=Phi))
   if not keep.any():continue
   with Image.open(a.originals/(id+'.jpg')) as im:color=np.asarray(im.convert('RGB').resize((w,h),Image.Resampling.BOX)).reshape(-1,3)[index[keep]]
   raw.append(P[keep]);rgb.append(color);counts.append({'photoId':id,'samples':int(keep.sum())});print(id,int(keep.sum()),flush=True)
  P=np.concatenate(raw);color=np.concatenate(rgb)/255.;r,nn=tree.query(P[:,::2],workers=4);voxel=np.select([r<8,r<25,r<50],[.065,.12,.22],default=.40);keys=np.column_stack([np.rint(P/voxel[:,None]).astype(np.int32),(voxel*1000).astype(np.int32)])
  _,ii=np.unique(keys,axis=0,return_index=True);P=P[ii];color=color[ii];r=r[ii]
  # Fill only genuinely uncovered spatial neighborhoods of the old model.
  old=np.concatenate([legacy['means']+origin,pilot['means']+origin]);d=cKDTree(old).query(P,workers=4)[0];use=d>np.maximum(.12,r*.007);P=P[use];color=color[use]
  if len(P)>300000:
   rng=np.random.default_rng(2026);ix=rng.choice(len(P),300000,replace=False);P=P[ix];color=color[ix]
  seeds=initial(P-origin,color);print('legacy',len(legacy['means']),'pilot',len(pilot['means']),'measurement only',len(P),flush=True)
 # Own every point by exactly one core. Clipped endpoint points stay in endpoint tile.
 allp={k:np.concatenate([legacy[k],pilot[k],seeds[k]]) for k in KEYS};source=np.repeat(np.array([0,1,2]),[len(legacy['means']),len(pilot['means']),len(seeds['means'])]);z=allp['means'][:,2]+origin[2];bound=np.linspace(lo,hi,14);names=[];rng=np.random.default_rng(2026)
 for i in range(13):
  k=(z>=bound[i] if i else np.ones(len(z),bool))&(z<bound[i+1] if i<12 else np.ones(len(z),bool));ids=np.flatnonzero(k);assert len(ids)>0;full=np.bincount(source[ids],minlength=3)
  if a.subset and len(ids)>a.subset:ids=rng.choice(ids,a.subset,replace=False)
  name=f'near-{i:02d}';temp=a.out/f'{name}.npz';arr={k:allp[k][ids].astype(np.float32) for k in KEYS};np.savez(temp,**arr);export_ply(temp,a.out/(name+'.ply'));temp.unlink();names.append({'id':name,'kind':'near','coreZ':bound[i:i+2].tolist(),'originM':origin.tolist(),'file':name+'.ply','points':len(ids),'qualityCountsFull':dict(zip(['convertedLegacy','adaptivePilot','measuredUntrained'],map(int,full)))})
 far=np.load(a.far);ix=np.arange(len(far['means']))
 if a.subset:ix=rng.choice(ix,min(len(ix),a.subset*2),replace=False)
 temp=a.out/'shared-far.npz';np.savez(temp,**{k:far[k][ix] for k in KEYS});export_ply(temp,a.out/'shared-far.ply');temp.unlink();names.append({'id':'shared-far','kind':'shared','coreZ':None,'originM':origin.tolist(),'file':'shared-far.ply','points':len(ix),'quality':'trained 1536px long-baseline field'})
 for t in g['tiles']:shutil.copyfile(a.ground/t['file'],a.out/t['file'])
 water=json.load(open(a.water/'water-manifest.json'))['waterSources']
 for q in water:shutil.copyfile(a.water/q['file'],a.out/q['file'])
 shutil.copyfile(a.sky/'sky-environment.png',a.out/'sky-environment.png')
 for src,dst in [('public/mapillaryPilot/water-tile.webp','water-tile.webp'),('public/mapillaryRoute490/ground-display.webp','ground-display.webp'),('public/materials/waterfront-granite-color.webp','granite.webp'),('public/materials/seawall-day-2016.webp','seawall.webp')]:shutil.copyfile(a.repo/src,a.out/dst)
 manifest={'version':1,'label':'Full captured dusk walk — provisional adaptive/legacy/measurement hybrid','source':m['source'],'splat':{'sceneOriginM':origin.tolist(),'routePointsM':path.tolist(),'tiles':names},'pavement':g,'environment':{'skyFile':'sky-environment.png','waterTileFile':'water-tile.webp','waterSources':water},'floorFallbackFile':'ground-display.webp','fixtures':{'enabled':True,'stoneFile':'granite.webp','seawallFile':'seawall.webp'},'limits':'496m path; high-res adaptive pilot only in one 37m interval; older learned field approximately converted, and south measured seeds untrained. No holdout RGB included. Dusk only, no lifelike claim.','subsetTest':bool(a.subset),'ownershipCounts':{'convertedLegacy':len(legacy['means']),'adaptivePilot':len(pilot['means']),'measuredUntrained':len(seeds['means'])},'trainingStereoSamples':counts}
 (a.out/'scene-manifest.json').write_text(json.dumps(manifest,indent=2));print({'walkSpanM':hi-lo,'counts':manifest['ownershipCounts'],'tiles':len(names),'subset':a.subset},flush=True)
if __name__=='__main__':main()
