"""Assemble a single offline scene folder with independently calibrated layers.
Pilot walk restricted to actual near-field coverage. Optional deterministic
subset used ONLY for fast browser correctness tests.
"""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from photoreal_ply import export_ply
def main():
 p=argparse.ArgumentParser();p.add_argument('near',type=Path);p.add_argument('far',type=Path);p.add_argument('capture',type=Path);p.add_argument('ground',type=Path);p.add_argument('sky',type=Path);p.add_argument('water',type=Path);p.add_argument('repo',type=Path);p.add_argument('out',type=Path);p.add_argument('--near-subset',type=int,default=0);p.add_argument('--far-subset',type=int,default=0);p.add_argument('--label',default='Captured dusk quality pilot');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 m=json.load(open(a.capture));origin=np.array(m['worldOriginM']);path=np.unique([v['cameraWorldM'] for v in m['views'] if v['role']=='train'],axis=0);path=path[path[:,2].argsort()]
 lo,hi=path[0,2],path[-1,2];mid=(lo+hi)/2;names=[];keys=['means','scales','quats','opacities','sh'];rng=np.random.default_rng(2026)
 def read(file,limit):
  p=np.load(file);n=len(p['means']);ix=rng.choice(n,limit,replace=False) if limit and n>limit else np.arange(n);return {k:p[k][ix] for k in keys}
 near=read(a.near,a.near_subset);far=read(a.far,a.far_subset);z=near['means'][:,2]+origin[2]
 for name,kind,core,arr in [('pilot-near-0','near',[float(lo),float(mid)],{k:v[z<mid] for k,v in near.items()}),('pilot-near-1','near',[float(mid),float(hi)],{k:v[z>=mid] for k,v in near.items()}),('shared-far','shared',None,far)]:
  out=a.out/(name+'.ply');temp=a.out/(name+'.npz');np.savez(temp,**arr);export_ply(temp,out);temp.unlink();names.append({'id':name,'kind':kind,'coreZ':core,'originM':origin.tolist(),'file':out.name,'points':len(arr['means'])})
 g=json.load(open(a.ground/'manifest.json'));assert len(g['tiles'])==13
 for t in g['tiles']:shutil.copyfile(a.ground/t['file'],a.out/t['file'])
 water=json.load(open(a.water/'water-manifest.json'));source=[q for q in water['waterSources'] if lo-18<=q['cameraWorldM'][2]<=hi+18];assert len(source)>=3
 for q in source:shutil.copyfile(a.water/q['file'],a.out/q['file'])
 shutil.copyfile(a.sky/'sky-environment.png',a.out/'sky-environment.png')
 for src,dst in [('public/mapillaryPilot/water-tile.webp','water-tile.webp'),('public/mapillaryRoute490/ground-display.webp','ground-display.webp'),('public/materials/waterfront-granite-color.webp','granite.webp'),('public/materials/seawall-day-2016.webp','seawall.webp')]:
  shutil.copyfile(a.repo/src,a.out/dst)
 report={'version':1,'label':a.label,'source':m['source'],'splat':{'sceneOriginM':origin.tolist(),'routePointsM':path.tolist(),'tiles':names},'pavement':g,'environment':{'skyFile':'sky-environment.png','waterTileFile':'water-tile.webp','waterSources':source},'floorFallbackFile':'ground-display.webp','fixtures':{'enabled':True,'stoneFile':'granite.webp','seawallFile':'seawall.webp'},'limits':'Walk confined to near model camera interval. Dusk only. Ground and water elevation fitted/estimated, physical rail/plinth profiles approximated and lamp positions triangulated. Sky inferred where unobserved. No holdout RGB embedded. Subset only if declared.'}
 report['subsetTest']=bool(a.near_subset or a.far_subset)
 (a.out/'scene-manifest.json').write_text(json.dumps(report,indent=2));print({'near':sum(x['points'] for x in names if x['kind']=='near'),'far':names[-1]['points'],'walkSpanM':float(hi-lo),'groundTiles':len(g['tiles']),'waterSources':len(source),'subsetTest':report['subsetTest']})
if __name__=='__main__':main()
