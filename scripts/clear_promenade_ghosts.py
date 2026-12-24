"""Conservative open-pavement anti-ghost cleanup. The captured camera path and
source-supported west boundary set a known walkable ribbon. Preserve measured
static fixtures and the original PLYs. This is cleanup, not reconstruction."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
from photoreal_ply import import_ply,export_ply
root=Path('capture');scene=Path('release230/Full-scene');out=Path('promenade-ghost-clean');out.mkdir(exist_ok=True)
m=json.load(open(scene/'scene-manifest.json'));profile=json.load(open('west-border-profile.json'));nodes=profile['nodes'];path=np.array(sorted(m['splat']['routePointsM'],key=lambda x:x[2]));g=m['pavement'];poses=json.load(open(root/'poses.json'))['poses']
route=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'))
def geom(x,z):
 A,B,C=g['planeYXZ'];floor=A*x+B*z+C
 for b in g.get('planeBands',[]):
  A,B,C=b['planeYXZ'];l,h=b['blendZ'];w=np.clip((z-l)/(h-l),0,1);w=w*w*(3-2*w);floor=floor*(1-w)+(A*x+B*z+C)*w
 cx=np.interp(z,path[:,2],path[:,0]);off=np.interp(z,[n['zM'] for n in nodes],[n['smoothOffsetM'] for n in nodes]);west=cx+off
 old=11.8+(z+63.9)*.045;n=route['rail']['xAtZMinus64']+route['rail']['dxDz']*(z+64);w=np.clip((-z-58)/14,0,1);w=w*w*(3-2*w);edge=old*(1-w)+n*w
 for key in ['railNorthExtension','railExtension']:
  ns=route[key]['nodes'];sel=z<ns[-1]['zM'] if key=='railNorthExtension' else z>12;edge[sel]=cx[sel]+np.maximum(3.5,np.interp(z[sel],[q['zM'] for q in ns],[q['offsetM'] for q in ns]))
 return floor,cx,west,edge
all=[]
for q in poses:
 if q['role']!='train':continue
 id=q['id'];d=np.load(root/'depth'/f'{id}.npz');h,w=d['shape'];ix=d['index'];az=(ix%w+.5)/w*2*np.pi;el=(.5-(ix//w+.5)/h)*np.pi
 ray=np.stack([np.sin(az)*np.cos(el),np.sin(el),-np.cos(az)*np.cos(el)],-1)
 xyz=np.asarray(q['cameraLocalM'])+(ray@np.asarray(q['rotationCameraToWorld']).T)*d['depth'][:,None];lab=np.asarray(Image.open(root/'train'/f'{id}-labels.png').resize((w,h),Image.Resampling.NEAREST)).ravel()[ix];x,y,z=xyz.T;floor,cx,west,edge=geom(x,z)
 keep=(d['depth']<30)&(d['agree']>=1)&np.isin(lab,[2,3,4,5,6,7,8,9])&(x>west+.2)&(x<edge-.2)&(y>floor+.12)&(y<floor+3)
 all.append(xyz[keep].astype(np.float32))
support=np.concatenate(all);tree=cKDTree(support);print('static support',len(support),flush=True)
report=[]
for t in m['splat']['tiles']:
 if t['kind']!='near':continue
 file=t['file'];tmp=out/(t['id']+'.npz')
 import_ply(scene/file,tmp);d=dict(np.load(tmp));xyz=d['means']+np.array(t['originM']);x,y,z=xyz.T;floor,cx,west,edge=geom(x,z);h=y-floor
 interior=(x>west+.65)&(x<edge-.85)&(h>.09)&(h<2.45)
 cand=np.flatnonzero(interior);dist=tree.query(xyz[cand],workers=2)[0];scale=np.exp(d['scales'][cand]).max(1)
 # Within the actual narrow walking path, static support must be close. Else
 # preserve supported structures and limit deletion to unobserved floaters.
 remove=np.zeros(len(x),bool);remove[cand]=(dist>np.where(abs(x[cand]-cx[cand])<2.2,.18,.38))&((h[cand]<1.9)|(scale>.06))
 keep=~remove
 # Halo shrink only on the interior, never outside the route or on buildings.
 shrink=np.zeros(len(x),bool);shrink[cand]=(dist>.12)&(scale>.19)&~remove[cand]
 sc=np.exp(d['scales']);factor=np.minimum(1,.19/np.maximum(sc.max(1),1e-6));sc[shrink]*=factor[shrink,None];d['scales']=np.log(np.maximum(sc,1e-8))
 # Retain original field in old release; candidate separate file.
 for k in ['means','scales','quats','opacities','sh']:d[k]=d[k][keep]
 np.savez_compressed(tmp,**d);outfile=out/('walk-clear-'+t['id']+'.ply');export_ply(tmp,outfile)
 row={'id':t['id'],'file':outfile.name,'input':len(x),'removed':int(remove.sum()),'shrunk':int(shrink.sum()),'output':int(keep.sum())};report.append(row);print(row,flush=True)
json.dump({'source':'Frozen train-only calibrated static stereo and approximated west boundary','supportPoints':len(support),'tiles':report,'limits':'Heuristic open pavement clearance; preserves measured static fixture support, can still omit unobserved objects. Requires actual WebGL QA before promotion.'},open(out/'report.json','w'),indent=2)
