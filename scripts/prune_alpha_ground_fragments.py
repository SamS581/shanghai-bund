"""Candidate removal of pavement-overlapping weak/dark Gaussian fragments.
Use fitted ground and training-only seed proximity; preserve original model.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

def main():
 p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('manifest',type=Path);p.add_argument('ground',type=Path);p.add_argument('seeds',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 f=np.load(a.model);xyz=f['means'];scale=np.exp(f['scales']);m=json.load(open(a.manifest));g=json.load(open(a.ground));o=np.array(m['worldOriginM']);x,y,z=(xyz+o).T;A,B,C=g['planeYXZ'];dy=y-(A*x+B*z+C)
 n=np.array([-A,1,-B]);n/=np.linalg.norm(n);quat=f['quats'];quat=quat/np.maximum(np.linalg.norm(quat,axis=1,keepdims=True),1e-10);q=Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix()
 # sigma normal to fitted floor, so thin almost-coplanar elongated splats
 # can be removed without dropping tree trunk or stone seat centers.
 sg=np.sqrt(np.sum((np.einsum('nij,j->ni',q.transpose(0,2,1),n)*scale)**2,axis=1))
 op=1/(1+np.exp(-np.clip(f['opacities'],-20,20)));rgb=np.clip(.5+f['sh'][:,0]*.28209479177387814,0,1);dark=rgb.mean(-1)<.14
 with open(a.seeds,'rb') as fp:
  while fp.readline().strip()!=b'end_header':pass
  seed=np.fromfile(fp,dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])['xyz']
 cams=np.unique(np.asarray([v['cameraWorldM'] for v in m['views'] if v['role']=='train'])-o,axis=0);r=cKDTree(cams).query(xyz,workers=4)[0];d=cKDTree(seed).query(xyz,workers=4)[0]
 weak=op<.018;unsupported=d>np.maximum(.4,.045*r);floor=(abs(dy)<.28)&(sg<.12)&(dark|(scale.max(1)>.15));below=(dy<-.5)&(r<25);floaters=dark&(scale.max(1)/np.maximum(scale.min(1),1e-9)>200)&(d>np.maximum(.15,r*.015))
 reject=weak|unsupported|floor|below|floaters;keep=~reject
 np.savez_compressed(a.out,**{k:f[k][keep] for k in ['means','scales','quats','opacities','sh']},step=f['step'])
 report={'input':len(xyz),'kept':int(keep.sum()),'weakOpacity':int(weak.sum()),'trainingSeedDistance':int(unsupported.sum()),'flatGround':int(floor.sum()),'belowGroundNearRoute':int(below.sum()),'unsupportedDarkSlivers':int(floaters.sum()),'limits':'Candidate heuristics, not semantic ground truth. Overlapping counts. Validate independent photos before defaulting.'}
 a.out.with_suffix('.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__': main()
