"""Tie a connected SfM video reconstruction to the previous mapped gate anchor.
Common calibrated source images provide an orientation-constrained similarity;
held-out shared images are used for a local consistency check, not a survey."""
import argparse,base64,gzip,json,math
from pathlib import Path
import numpy as np
import pycolmap as c
p=argparse.ArgumentParser();p.add_argument('sfm',type=Path);p.add_argument('old',type=Path);p.add_argument('dense',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
old=json.loads(a.old.read_text());reg=json.loads(a.dense.read_text())['registration'];oldimgs={q['name']:q for q in old['raw_sfm']['images']};g=old['ground_alignment']
models=json.loads((a.sfm/'results.json').read_text());largest=max(models,key=lambda q:(sum(x['name'].startswith('a') for x in q['images'])>=6,q['registered_images']))
r=c.Reconstruction(str(a.sfm/'sparse'/str(largest['model_id'])))
cams=sorted([im for im in r.images.values() if im.has_pose],key=lambda im:im.name)
pairs=[(im,oldimgs[im.name[1:]]) for im in cams if im.name.startswith('a') and im.name[1:] in oldimgs]
assert len(pairs)>=6,'insufficient common registration'
newC=np.array([im.projection_center() for im,_ in pairs]);oldC=np.array([x['center'] for _,x in pairs])
newR=np.array([im.cam_from_world().rotation.matrix() for im,_ in pairs]);oldR=np.array([np.array(x['pose'])[:,:3] for _,x in pairs])
# The same source image fixes relative camera orientation, avoiding
# unstable rotation about the near-collinear camera trajectory.
train=np.arange(len(pairs))%4!=2;test=~train
def fit(train):
 A=np.einsum('nji,njk->nik',oldR[train],newR[train]).mean(0)
 U,S,V=np.linalg.svd(A);Q=U@V
 if np.linalg.det(Q)<0:U[:,-1]*=-1;Q=U@V
 X=newC[train]@Q.T;Y=oldC[train];x=X-X.mean(0);y=Y-Y.mean(0);s=(x*y).sum()/(x*x).sum();t=Y.mean(0)-s*X.mean(0)
 return Q,s,t
Q,s,t=fit(train);err=np.linalg.norm((newC@Q.T*s+t)-oldC,axis=1)*g['scale']
rot_error=[]
for i in range(len(pairs)):
 angle=np.arccos(np.clip((np.trace(oldR[i]@Q@newR[i].T)-1)/2,-1,1));rot_error.append(float(np.degrees(angle)))
print('shared',len(pairs),'train errors',err[train],'heldout',err[test],'rotation deg',rot_error,flush=True)
# Final fit uses all common images, excluding any egregious (> 2 m) disagreement.
inliers=err<max(2.0,4*np.median(err));Q,s,t=fit(inliers)
yaw=np.radians(reg['yaw_degrees']);cy,sy=np.cos(yaw),np.sin(yaw);Y=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]]);G=np.array(g['R']);origin=np.array(g['origin']);delta=np.array(reg['translation'])
A=Y@G@Q;scale=g['scale']*s;T=(t-origin)@G.T*g['scale']@Y.T+delta
def world(P):return np.asarray(P)@A.T*scale+T
path=world(np.array([im.projection_center() for im in cams]))
points=np.array([p.xyz for p in r.points3D.values()]);colors=np.array([p.color for p in r.points3D.values()]);w=world(points)
# Drop poorly bounded far depth outliers for an inspectable local diagnostic.
visible=(w[:,0]>-180)&(w[:,0]<250)&(w[:,1]>-5)&(w[:,1]<100)&(w[:,2]>50)&(w[:,2]<440)
pc=w[visible];co=colors[visible]
# Keep deterministic spatial coverage. The source cloud is sparse, not a
# dense textured mesh. Quantize metre positions to centimetres for playback.
if len(pc)>75000:
 rng=np.random.default_rng(42);ix=rng.choice(len(pc),75000,replace=False);pc,co=pc[ix],co[ix]
datum=np.array([-60.,0.,160.]);coords=np.rint((pc-datum)*100).astype('<i2')
def pack(b):return base64.b64encode(gzip.compress(b,mtime=0)).decode()
views=[]
for im,center in zip(cams,path):
 R=im.cam_from_world().rotation.matrix();forward=A@R[2];up=-A@R[1];views.append({'name':im.name,'camera':center.tolist(),'forward':forward.tolist(),'up':up.tolist()})
# At source timestamps a frames precede b frames. Their short overlap is
# not counted twice when estimating track length.
bidx=[i for i,im in enumerate(cams) if im.name.startswith('b')]
b=path[bidx];length=float(np.linalg.norm(np.diff(b,axis=0),axis=1).sum()) if len(b)>1 else 0
out={'source':'LOVE SHANGHAI · March 22 2026 · CC BY 4.0','source_segment_seconds':[89,189],'registered':len(cams),'registered_extended':len(bidx),'points':r.num_points3D(),'display_points':len(pc),'reprojection_px':r.compute_mean_reprojection_error(),'shared':len(pairs),'train_median_m':float(np.median(err[train])),'holdout_median_m':float(np.median(err[test])),'holdout_max_m':float(np.max(err[test])),'holdout_count':int(test.sum()),'rotation_median_deg':float(np.median(rot_error)),'similarity_scale':scale,'similarity_rotation':A.tolist(),'similarity_translation':T.tolist(),'extended_path_length_m':length,'extended_endpoint_separation_m':float(np.linalg.norm(b[-1]-b[0])) if len(b)>1 else 0,'bounds_m':[path.min(0).tolist(),path.max(0).tolist()],'datum':datum.tolist(),'positionsGzipCM':pack(coords.tobytes()),'colorsGzipRGB':pack(co.astype('uint8').tobytes()),'views':views,'warning':'Approximate mapped location inherits assumed 1.68 m camera height and single gate anchor. Held-out common frames are same-source alignment consistency, not independent survey accuracy. Drift beyond shared block is unverified.'}
a.output.write_text(json.dumps(out,separators=(',',':'))+'\n')
print({k:v for k,v in out.items() if k not in ['positionsGzipCM','colorsGzipRGB','views']},flush=True)
