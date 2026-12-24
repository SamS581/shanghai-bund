"""Conservative evidence-based near-field candidate: trained Gaussian centers
too far from any training-only stereo seed or their physical capture region
are removed, and oversized covariance axes are limited. Never apply as default
without comparing independent holdouts and translated views.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
def main():
 p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('seedPly');p.add_argument('manifest');p.add_argument('output',type=Path);p.add_argument('--distance-rate',type=float,default=.045);p.add_argument('--min-displacement',type=float,default=.30);p.add_argument('--scale-rate',type=float,default=.035);p.add_argument('--max-range',type=float,default=145);a=p.parse_args()
 m=json.load(open(a.manifest));cams=np.array([v['cameraWorldM'] for v in m['views'] if v['role']=='train'])-m['worldOriginM'];cams=np.unique(cams,axis=0)
 with open(a.seedPly,'rb') as f:
  while True:
   l=f.readline()
   if not l:raise ValueError('Invalid seed PLY')
   if l.strip()==b'end_header':break
  seed=np.fromfile(f,dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])['xyz']
 data=np.load(a.model);xyz=data['means'];d=cKDTree(seed).query(xyz,k=1,workers=4)[0];r=cKDTree(cams).query(xyz,k=1,workers=4)[0];scale=np.exp(data['scales']);maxScale=scale.max(1)
 keep=(d<=np.maximum(a.min_displacement,r*a.distance_rate))&(r<=a.max_range)&np.isfinite(xyz).all(1)
 cap=np.maximum(.10,r*a.scale_rate);factor=np.minimum(1,cap/np.maximum(maxScale,1e-8));keys=['means','scales','quats','opacities','sh'];arr={k:data[k][keep].copy() for k in keys};arr['scales']+=np.log(np.maximum(factor[keep],1e-6))[:,None]
 np.savez(a.output,**arr,step=np.array(9000),meta=np.array(json.dumps({'method':'seed distance constrained candidate'})))
 report={'input':len(xyz),'kept':int(keep.sum()),'removed':int((~keep).sum()),'scaleCapped':int(np.count_nonzero((factor<1)&keep)),'sourceTrainingSeeds':len(seed),'distanceRate':a.distance_rate,'minDisplacementM':a.min_displacement,'scaleRate':a.scale_rate,'maxRangeM':a.max_range,'limits':'Training-only measured seed proximity, not physical surface proof. Actual heldout benchmark required.'}
 a.output.with_suffix('.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':main()
