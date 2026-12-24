"""Suppress residual static foreground ghosts inside the known continuous
walking envelope. Uses geometry only, not held-out colors. Real trees/fixtures
outside that envelope are preserved; modeled railing remains separate."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from photoreal_ply import import_ply,export_ply
from build_route_native_pavement import plane
def main():
 p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('manifest',type=Path);p.add_argument('out',type=Path);p.add_argument('--tile',required=True);p.add_argument('--input',type=Path);p.add_argument('--radius',type=float,default=1.9);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);m=json.load(open(a.manifest));t=next(q for q in m['splat']['tiles'] if q['id']==a.tile);origin=np.array(t['originM']);f=a.input or a.scene/t['file'];temp=a.out/'imported.npz';import_ply(f,temp)
 with np.load(temp) as w:d={k:w[k].copy() for k in ['means','scales','quats','opacities','sh']}
 path=np.array(m['splat']['routePointsM']);path=path[path[:,2].argsort()];# densely sampled centerline to measure actual continuous clearance
 z=np.linspace(path[0,2],path[-1,2],int((path[-1,2]-path[0,2])/.12)+1);x=np.interp(z,path[:,2],path[:,0]);tree=cKDTree(np.column_stack([x,z]))
 P=d['means']+origin;h=P[:,1]-plane(P[:,0],P[:,2],m['pavement']);dist=tree.query(P[:,::2],workers=4)[0];sc=np.exp(d['scales']);R=Rotation.from_quat(d['quats'][:,[1,2,3,0]]).as_matrix();extent=np.sqrt(np.sum((R*sc[:,None,:])**2,axis=2));rad=np.maximum(extent[:,0],extent[:,2]);vertical=extent[:,1]
 # Centers in the verified pedestrian swept tube at person heights are
 # transient artifacts, not permanent walkable geometry. Above-head canopy
 # remains visible, unless its covariance protrudes down into the tube.
 reject=(dist<a.radius)&(h>.12)&(h<2.45)
 clip=(dist>=a.radius)&(dist-2.5*rad<a.radius)&(h-2.5*vertical<2.45)&(h+2.5*vertical>.15)
 factor=np.clip((dist-a.radius)/np.maximum(2.5*rad,1e-5),.2,1.)
 d['scales'][clip]+=np.log(factor[clip,None]);keep=~reject
 d={k:v[keep] for k,v in d.items()};np.savez_compressed(a.out/'clear.npz',**d,step=np.array(0));export_ply(a.out/'clear.npz',a.out/t['file'])
 rep={'tile':a.tile,'input':len(P),'removed':int(reject.sum()),'shrunk':int(clip.sum()),'output':int(keep.sum()),'clearanceRadiusM':a.radius,'heightM':[.12,2.45],'limits':'Clearance geometry, not semantic reconstruction. Removes captured people/ghosts; no claim that all nearby objects were dynamic. Physical static objects outside the swept tube preserved.'};(a.out/'report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
if __name__=='__main__':main()
