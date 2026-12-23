"""Extend the previous connected walk using identical shared frame camera poses.
This preserves a consistent (but still approximate and drifting) map transform."""
import argparse,json,base64,gzip
from pathlib import Path
import numpy as np,pycolmap as c
p=argparse.ArgumentParser();p.add_argument('new',type=Path);p.add_argument('old',type=Path);p.add_argument('track',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
old=json.load(open(a.track));omodel=max(json.load(open(a.old/'results.json')),key=lambda m:m['registered_images']);nmodels=json.load(open(a.new/'results.json'))
nmodel=max(nmodels,key=lambda m:(sum(x['name'].startswith('b') for x in m['images'])>=6,m['registered_images']))
r=c.Reconstruction(str(a.new/'sparse'/str(nmodel['model_id'])));prev=c.Reconstruction(str(a.old/'sparse'/str(omodel['model_id'])));lookup={im.name:im for im in prev.images.values() if im.has_pose}
cams=sorted([im for im in r.images.values() if im.has_pose],key=lambda im:im.name);pairs=[(im,lookup[im.name]) for im in cams if im.name in lookup];assert len(pairs)>=6
newC=np.array([im.projection_center() for im,_ in pairs]);oldC=np.array([im.projection_center() for _,im in pairs]);newR=np.array([im.cam_from_world().rotation.matrix() for im,_ in pairs]);oldR=np.array([im.cam_from_world().rotation.matrix() for _,im in pairs]);priorScale=old['similarity_scale'];priorA=np.array(old['similarity_rotation']);priorT=np.array(old['similarity_translation'])
train=np.arange(len(pairs))%4!=2;test=~train
def fit(sel):
 A=np.einsum('nji,njk->nik',oldR[sel],newR[sel]).mean(0);U,S,V=np.linalg.svd(A);Q=U@V
 if np.linalg.det(Q)<0:U[:,-1]*=-1;Q=U@V
 X=newC[sel]@Q.T;Y=oldC[sel];x=X-X.mean(0);y=Y-Y.mean(0);s=(x*y).sum()/(x*x).sum();t=Y.mean(0)-s*X.mean(0);return Q,s,t
Q,s,t=fit(train);err=np.linalg.norm(newC@Q.T*s+t-oldC,axis=1)*priorScale;print('shared',len(pairs),'holdout',err[test],flush=True)
Q,s,t=fit(err<max(1,4*np.median(err)));A=priorA@Q;scale=s*priorScale;T=t@priorA.T*priorScale+priorT
def world(X):return np.asarray(X)@A.T*scale+T
path=world(np.array([im.projection_center() for im in cams]));w=world(np.array([p.xyz for p in r.points3D.values()]));rgb=np.array([p.color for p in r.points3D.values()]);keep=(w[:,0]>-200)&(w[:,0]<220)&(w[:,1]>-8)&(w[:,1]<110)&(w[:,2]>80)&(w[:,2]<560);w,rgb=w[keep],rgb[keep]
datum=np.array([-30.,0.,280.]);q=np.rint((w-datum)*100).astype('<i2')
def pack(x):return base64.b64encode(gzip.compress(x.tobytes(),mtime=0)).decode()
views=[]
for im,center in zip(cams,path):
 R=im.cam_from_world().rotation.matrix();views.append({'name':im.name,'camera':center.tolist(),'forward':(A@R[2]).tolist(),'up':(-A@R[1]).tolist()})
idx=[i for i,im in enumerate(cams) if im.name.startswith('c')];b=path[idx];length=float(np.linalg.norm(np.diff(b,axis=0),axis=1).sum())
out={'source':'LOVE SHANGHAI · March 22 2026 · CC BY 4.0','registered':len(cams),'registered_extended':len(idx),'points':r.num_points3D(),'display_points':len(w),'reprojection_px':r.compute_mean_reprojection_error(),'shared':len(pairs),'train_median_m':float(np.median(err[train])),'holdout_median_m':float(np.median(err[test])),'holdout_max_m':float(np.max(err[test])),'holdout_count':int(test.sum()),'similarity_scale':scale,'similarity_rotation':A.tolist(),'similarity_translation':T.tolist(),'extended_path_length_m':length,'extended_endpoint_separation_m':float(np.linalg.norm(b[-1]-b[0])),'bounds_m':[path.min(0).tolist(),path.max(0).tolist()],'datum':datum.tolist(),'positionsGzipCM':pack(q),'colorsGzipRGB':pack(rgb.astype('uint8')),'views':views,'warning':'Same-source continuity check only. Geographic drift compounds from the original single-anchor alignment.'}
a.output.write_text(json.dumps(out,separators=(',',':'))+'\n');print({k:v for k,v in out.items() if k not in ['positionsGzipCM','colorsGzipRGB','views']})
