"""Remove unsupported alpha-field floaters using TRAINING silhouette agreement.
Conservative candidate, not a substitute for the renderer benchmark. Dark
architecture with positive support is retained.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('model',type=Path);p.add_argument('out',type=Path);p.add_argument('--min-ratio',type=float,default=.35);p.add_argument('--sample-count',type=int,default=72);a=p.parse_args();cv2.setNumThreads(1)
 m=json.load(open(a.dataset/'manifest.json'));rows=[v for v in m['views'] if v['role']=='train'];assert not {v['photoId'] for v in rows}&{v['photoId'] for v in m['views'] if v['role']=='holdout'}
 rows=sorted(rows,key=lambda q:q['cameraWorldM'][2]);rows=[rows[int(i)] for i in np.linspace(0,len(rows)-1,min(a.sample_count,len(rows)))]
 f=np.load(a.model);xyz=f['means'];N=m['size'];fx=N/2/np.tan(np.radians(m['fovDegrees']/2));count=np.zeros(len(xyz),np.uint16);hit=np.zeros(len(xyz),np.uint16);strong=np.zeros(len(xyz),np.uint16)
 for v in rows:
  quat=np.array(v['quatWXYZ']);R=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix().astype(np.float32);t=np.array(v['translation'],np.float32);pc=xyz@R.T+t;z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.1)*fx+N/2-.5).astype(int);w=np.rint(pc[:,1]/np.maximum(z,.1)*fx+N/2-.5).astype(int);k=(z>.1)&(u>=0)&(u<N)&(w>=0)&(w<N);ix=np.flatnonzero(k)
  alpha=np.asarray(Image.open(a.dataset/'train/images'/v['name']).getchannel('A'));dil=cv2.dilate(alpha,np.ones((9,9),np.uint8))
  count[ix]+=1;hit[ix]+=(dil[w[ix],u[ix]]>128);strong[ix]+=(alpha[w[ix],u[ix]]>128)
 ratio=hit/np.maximum(count,1);ratioRaw=strong/np.maximum(count,1);op=1/(1+np.exp(-np.clip(f['opacities'],-20,20)));rgb=.5+f['sh'][:,0]*.28209479177387814;dark=rgb.mean(-1)<.12
 # Remove low-support centers (ignoring points occluded in some views), and
 # black halo splats weakly supported by actual silhouettes.
 reject=(count>=8)&((ratio<a.min_ratio)|(dark&(ratioRaw<.55)))
 keep=~reject
 np.savez_compressed(a.out,**{k:f[k][keep] for k in ['means','scales','quats','opacities','sh']},step=np.array(int(f['step'])));report={'input':len(xyz),'kept':int(keep.sum()),'removed':int(reject.sum()),'darkRemoved':int((reject&dark).sum()),'trainViewsChecked':len(rows),'minDilatedSupportRatio':a.min_ratio,'darkRawSupportThreshold':.55,'limits':'Training-only silhouette consistency, not a full visibility or occlusion test. Optional candidate; validate withheld views.'}
 a.out.with_suffix('.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':main()
