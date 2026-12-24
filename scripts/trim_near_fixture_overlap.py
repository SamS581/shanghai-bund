"""Optional hybrid geometry seam: exclude learned points inside measured-guided
rail and lamp geometry. Limits are explicit modeled profiles, not measured
object segmentation. Preserve original model; evaluate alternative renders.
"""
import argparse,json
from pathlib import Path
import numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('captureManifest');p.add_argument('repo',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 root=a.repo/'data/reconstruction';route=json.load(open(root/'mapillary-route-490.json'));m=json.load(open(a.captureManifest));origin=np.array(m['worldOriginM']);d=np.load(a.model);xyz=d['means']+origin;x,y,z=xyz.T
 anchors=np.array([q['pose']['cameraLocalM'] for q in route['views']]);anchors=anchors[np.argsort(anchors[:,2])];center=np.interp(z,anchors[:,2],anchors[:,0]);g=route['ground'];A,B,C=g['planeYXZ'];floor=A*x+B*z+C
 for band in g['planeBands']:
  A,B,C=band['planeYXZ'];lo,hi=band['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);floor=floor*(1-t)+(A*x+B*z+C)*t
 old=11.8+(z+63.9)*.045;n=route['rail']['xAtZMinus64']+route['rail']['dxDz']*(z+64);t=np.clip((-z-58)/14,0,1);t=t*t*(3-2*t);edge=old*(1-t)+n*t
 for key,sel in [('railNorthExtension',lambda k:z<k[-1]['zM']),('railExtension',lambda k:z>12)]:
  nodes=route[key]['nodes'];ix=sel(nodes);edge[ix]=center[ix]+np.maximum(3.5,np.interp(z[ix],[q['zM'] for q in nodes],[q['offsetM'] for q in nodes]))
 h=y-floor;rail=(abs(x-edge)<.48)&(h>-.15)&(h<1.28)
 lamp=np.zeros(len(x),bool);fixtures=[]
 for name in ['mapillary-route-lamps.json','mapillary-far-south-lamps.json','mapillary-next-south-lamps.json','mapillary-next-north-lamps.json','mapillary-490-south-lamps.json']:
  fixtures.extend(f for f in json.load(open(root/name))['fixtures'] if name!='mapillary-next-south-lamps.json' or f['centerWorldM'][2]>112)
 for f in fixtures:
  lx,ly,lz=f['centerWorldM'];lh=f['heightAboveFittedGroundM'];rad=np.clip(f['diameterEstimateM']*.76,.34,.68)*.5
  lamp|=((x-lx)**2+(z-lz)**2<(rad+.20)**2)&(h>-.05)&(h<lh+.55)
 keep=~(rail|lamp);arr={k:d[k][keep] for k in ['means','scales','quats','opacities','sh']};np.savez(a.output,**arr,step=np.array(17000))
 report={'input':len(x),'kept':int(keep.sum()),'railRemoved':int(rail.sum()),'lampRemoved':int(lamp.sum()),'overlapRemoved':int((rail|lamp).sum()),'fixtures':len(fixtures),'limits':'Optional hybrid seam only. Rail/plinth profiles estimated; lamp positions triangulated; original Gaussian model retained.'}
 a.output.with_suffix('.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':main()
