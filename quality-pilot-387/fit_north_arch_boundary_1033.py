"""Relax only one inconsistent training silhouette and constrain depth, not
horizontal extent from sparse interior points. Select by training IoU with
false-sky penalty; reserve render independent. No automatic scene changes."""
import json,numpy as np
from pathlib import Path
from scipy.spatial import ConvexHull
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parent/'north-context-1016';r=json.load(open(p/'arch-hull-1028-public.json'));Q={q['name']:q for q in json.load(open(p/'views-1016-private.json'))};z=np.load(p/'arch-hull-1028-private.npz');H=z['sixViewXYZ'];D=json.load(open(p/'arch-depth-hull-1032-public.json'))
def silhouette(P,q):
 a=(P-q['C'])@np.array(q['R']).T;uv=a[:,:2]/a[:,2:]*q['F']+np.array(q['shape'][::-1])/2;h=ConvexHull(uv);return uv[h.vertices]
def mask(poly,shape):
 h,w=shape;im=Image.new('L',(w,h));ImageDraw.Draw(im).polygon([tuple(x) for x in poly],fill=255);return np.array(im)>0
M={k:mask(poly,Q[k]['shape']) for k,poly in r['trainingPolygons'].items()}
results=[];candidates=[]
# Depth near range fixed from stereo; rear range constrained by mapped
# tower envelope and estimated depth. Height from silhouette, not sparse
# interior stereo percentile nor point-cloud width. Test only training.
for zmin in [-770,-760,-750]:
 for zmax in [-712,-706,-700]:
  for top in [118,122,126,130]:
   v=H[(H[:,2]>=zmin)&(H[:,2]<=zmax)&(H[:,1]<=top)&(H[:,1]>=92)]
   if len(v)<100:continue
   h=ConvexHull(v);v=v[h.vertices];rows=[]
   for k,m in M.items():
    b=mask(silhouette(v,Q[k]),m.shape);rows.append({'case':k,'IoU':float((m&b).sum()/max(1,(m|b).sum())),'falseCoverageFraction':float((b&~m).sum()/max(1,b.sum()))})
   iou=np.mean([x['IoU'] for x in rows]);false=np.mean([x['falseCoverageFraction'] for x in rows]);score=iou-.75*false;results.append({'zMinM':zmin,'zMaxM':zmax,'topCapM':top,'meanIoU':float(iou),'meanFalseCoverage':float(false),'score':float(score),'rows':rows});candidates.append(v)
i=int(np.argmax([q['score'] for q in results]));best=results[i];v=candidates[i];h=ConvexHull(v);center=v.mean(0);F=[]
for f in h.simplices:
 a,b,c=v[f];F.append(f.tolist() if np.dot(np.cross(b-a,c-a),a-center)>0 else f[[0,2,1]].tolist())
rep={'bestTrainingCandidate':best,'candidateBoundsM':[v.min(0).tolist(),v.max(0).tolist()],'vertices':len(v),'triangles':len(F),'candidateRetainedForIndependentTest':bool(best['meanIoU']>.67 and best['meanFalseCoverage']<.15),'limits':'Six-of-seven training silhouette visual hull, bounded depth from measured main mode and mapped tower vicinity; backside inferred. Silhouette masks hand-selected. No scene change, no holdout evaluated.'}
(p/'arch-boundary-1033-public.json').write_text(json.dumps(rep,indent=2));(p/'arch-boundary-1033-geometry-private.json').write_text(json.dumps({'V':v.tolist(),'F':F}));print(rep)
