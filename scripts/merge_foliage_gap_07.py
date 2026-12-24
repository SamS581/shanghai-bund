"""Merge vegetation-only trained field into the 07 core. Preserve non-vegetation
and unsupported legacy surfaces, use training silhouettes and measured seeds
to reject offsets, road/water/sky fragments and oversized broad covariances."""
import argparse,json,cv2,numpy as np
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from photoreal_ply import import_ply,export_ply
p=argparse.ArgumentParser();p.add_argument('model',type=Path,nargs='?');a=p.parse_args();root=Path('foliage-native-07');out=Path('foliage-native-07-gap');out.mkdir(exist_ok=True);m=json.load(open(root/'manifest.json'));O=np.array(m['worldOriginM']);z=ZipFile('Bund-Integrated-243-Private-Playable-Preview.zip');scene=json.loads(z.read('Full-scene/scene-manifest.json'));tiles=[t for t in scene['splat']['tiles'] if t['kind']=='near'];keys=['means','scales','quats','opacities','sh'];base=[]
for t in tiles[6:9]:
 f=out/(t['id']+'.npz')
 if not f.exists():
  b=out/(t['id']+'.ply');b.write_bytes(z.read('Full-scene/'+t['file']));import_ply(b,f)
 d=np.load(f);v={k:d[k].copy() for k in keys};v['means']=(v['means']+np.asarray(t['originM'])-O).astype(np.float32);base.append(v)
def concat(ll):return {k:np.concatenate([v[k] for v in ll]) for k in keys}
orig=concat(base);np.savez_compressed(out/'baseline.npz',**orig,step=np.array(0))
if not a.model:raise SystemExit(0)
f=out/'new-native.npz';import_ply(a.model,f);a0=np.load(f);D={k:a0[k].copy() for k in keys};P=D['means']+O;seed=np.load(root/'world-vegetation-seeds.npy');tree=cKDTree(seed);dist=tree.query(P,workers=3)[0]
route=np.array(scene['splat']['routePointsM']);g=scene['pavement']
def local(P):
 x,y,z=P.T;cx=np.interp(z,route[:,2],route[:,0]);A,B,C=g['planeYXZ'];Y=A*x+B*z+C
 for b in g['planeBands']:
  A,B,C=b['planeYXZ'];l,h=b['blendZ'];t=np.clip((z-l)/(h-l),0,1);t=t*t*(3-2*t);Y=(1-t)*Y+t*(A*x+B*z+C)
 return x-cx,y-Y,z
dx,h,Z=local(P);lo,hi=tiles[7]['coreZ'];op=1/(1+np.exp(-D['opacities']));sc=np.exp(D['scales']);keep=(Z>=lo)&(Z<hi)&(dx<-.35)&(dx>-24.5)&(h>.15)&(h<18.3)&(dist<np.maximum(.35,abs(dx)*.045))&(op>.018)
def support(P):
 vis=np.zeros(len(P),np.uint16);hits=vis.copy();N=m['size'];F=N/2/np.tan(np.deg2rad(m['fovDegrees']/2))
 for q in [x for x in m['views'] if x['role']=='train']:
  R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix();C=np.array(q['cameraWorldM']);pc=(P-C)@R.T;z=pc[:,2];u=np.int32(pc[:,0]/np.maximum(z,.1)*F+N/2);v=np.int32(pc[:,1]/np.maximum(z,.1)*F+N/2);ix=np.flatnonzero((z>.25)&(z<65)&(u>=0)&(u<N)&(v>=0)&(v<N));mask=np.asarray(Image.open(root/'train/masks'/(Path(q['name']).stem+'.png')).convert('L'));mask=cv2.dilate(mask,np.ones((9,9),np.uint8));vis[ix]+=1;hits[ix]+=mask[v[ix],u[ix]]>128
 return vis,hits
vis,hits=support(P);keep&=(hits>=2)&((hits/np.maximum(vis,1)>.26)|(dist<.15));print('new candidates',len(P),'keep',int(keep.sum()),flush=True)
old0=base[1];gap=cKDTree(old0['means']).query(D['means'],workers=3)[0];keep&=(gap>np.maximum(.38,abs(dx)*.035))&(dist<.20)&(hits>=4)&(hits/np.maximum(vis,1)>.46);ix=np.flatnonzero(keep);score=(hits[ix]/np.maximum(vis[ix],1))*np.minimum(1,gap[ix]/1.5)*np.exp(-dist[ix]/.15);keep[:]=False;keep[ix[np.argsort(-score)[:36000]]]=True;new={k:v[keep].copy() for k,v in D.items()};ns=np.exp(new['scales']);caps=np.maximum(.12,abs(dx[keep])*.035);shrink=np.minimum(1,caps/np.maximum(ns.max(1),1e-6));new['scales']+=np.log(shrink)[:,None];new['opacities']=np.minimum(new['opacities'],-.35)
old=base[1];oldW=old['means']+O;dx0,h0,z0=local(oldW);dseed=tree.query(oldW,workers=3)[0];dnew=cKDTree(new['means']).query(old['means'],workers=3)[0];v0,hits0=support(oldW)
replace=(dx0<-.3)&(h0>.15)&(h0<18.3)&(dseed<np.maximum(.32,abs(dx0)*.04))&(dnew<np.maximum(.28,abs(dx0)*.035))&(hits0>=2)&(hits0/np.maximum(v0,1)>.30)
replace[:]=False;oldKeep={k:v[~replace] for k,v in old.items()};core=concat([oldKeep,new]);whole=concat([base[0],core,base[2]]);np.savez_compressed(out/'candidate.npz',**whole,step=np.array(0));core['means']=(core['means']+O-np.array(scene['splat']['sceneOriginM'])).astype(np.float32);np.savez_compressed(out/'core.npz',**core,step=np.array(0));export_ply(out/'core.npz',out/'near-07-foliage.ply')
r={'newModel':len(P),'retainedNewMeasuredProximity':int(keep.sum()),'legacyCore':len(oldW),'replacedLegacyVegetation':int(replace.sum()),'retainedOtherLegacy':int((~replace).sum()),'corePoints':len(core['means']),'covarianceCapped':int((shrink<.999).sum()),'limits':'All support train-only, vegetation label and measured stereo proximity; legacy non-vegetation and unsupported neighborhoods kept. Gap-only trained points, no replacement of original geometry; validate actual before selection.'};json.dump(r,open(out/'report.json','w'),indent=2);print(r)
