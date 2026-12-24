"""Optional physical exclusion corridor for the integrated dusk scene.
The east promenade rail/lamp/wall are separately modeled. Do NOT introduce
unverified floating Gaussian fragments into the river and fixture corridor.
Keeps original scene unchanged; compare real translated views before promotion.
"""
import argparse,json,re,shutil
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
def main():
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('route',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);m=json.load(open(a.source/'scene-manifest.json'));r=json.load(open(a.route));anchors=np.array(sorted([v['pose']['cameraLocalM'] for v in r['views']],key=lambda v:v[2]));ground=r['ground'];origin=np.array(m['splat']['sceneOriginM'])
 def geom(x,z):
  a,b,c=ground['planeYXZ'];y=a*x+b*z+c
  for band in ground.get('planeBands',[]):
   a,b,c=band['planeYXZ'];lo,hi=band['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
  center=np.interp(z,anchors[:,2],anchors[:,0]);old=11.8+(z+63.9)*.045;n=r['rail']['xAtZMinus64']+r['rail']['dxDz']*(z+64);t=np.clip((-z-58)/14,0,1);t=t*t*(3-2*t);edge=old*(1-t)+n*t
  for key,k in [('railNorthExtension',None),('railExtension',None)]:
   nodes=r[key]['nodes'];sel=z<nodes[-1]['zM'] if key=='railNorthExtension' else z>12;edge[sel]=center[sel]+np.maximum(3.5,np.interp(z[sel],[q['zM'] for q in nodes],[q['offsetM'] for q in nodes]))
  return y,center,edge
 stats=[]
 for f in a.source.iterdir():
  if f.name=='scene-manifest.json' or f.suffix=='.ply':continue
  shutil.copyfile(f,a.out/f.name)
 for t in m['splat']['tiles']:
  src=a.source/t['file'];dst=a.out/t['file']
  if t['kind']=='shared':shutil.copyfile(src,dst);continue
  raw=src.read_bytes();end=raw.index(b'end_header\n')+len(b'end_header\n');head=raw[:end];n=int(re.search(rb'element vertex (\d+)',head).group(1));fields=re.findall(rb'property float (\w+)',head);arr=np.frombuffer(raw[end:],np.float32).reshape(n,len(fields));x,y,z=(arr[:,:3]+np.array(t['originM'])).T;floor,center,edge=geom(x,z);height=y-floor
  # River-side geometry: rail, lamps, plinth and retaining wall are maintained
  # by the independent fixture layer. A roughly one-meter guard prevents
  # elongated rail-adjacent splats crossing through those physical surfaces.
  eastOfFence=x>edge-.85
  lightHalo=(x>center+1.5)&(height>2.4)&(x<edge+4.)
  # retain interior near-ground objects and all west-facing architecture.
  reject=eastOfFence|lightHalo;keep=~reject;assert keep.sum()>0
  dst.write_bytes(re.sub(rb'element vertex \d+',b'element vertex '+str(int(keep.sum())).encode(),head)+arr[keep].tobytes());t['pointsBeforeRiverFilter']=n;t['points']=int(keep.sum());stats.append({'tile':t['id'],'input':n,'kept':int(keep.sum()),'eastOfFence':int(eastOfFence.sum()),'riverLightHalo':int(lightHalo.sum())})
 m['label']='Full dusk route — conservative river-edge cleanup candidate';m['limits']+=' Optional cleanup suppresses splats past the modeled fence and in the high riverward lamp corridor. Some real close detail may be lost; unobserved space stays separate.';m['riverFilter']={'tiles':stats,'removed':sum(t['input']-t['kept'] for t in stats),'limits':'Inferred rail and independent fixtures, not semantic ground truth. Compare before/after actual views.'};(a.out/'scene-manifest.json').write_text(json.dumps(m,indent=2));print(m['riverFilter'])
if __name__=='__main__':main()
