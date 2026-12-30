"""Frozen source and integrated walking masks. No photograph-based claim for eye view."""
import argparse,json,numpy as np
from pathlib import Path
from PIL import Image
a=argparse.ArgumentParser();a.add_argument('--view',choices=['q79','river'],required=True);a.add_argument('--prior',required=True);a.add_argument('--candidate',required=True);q=a.parse_args()
F=json.load(open('CP1367-actual-gates-frozen-private.json'));C=F['criteria'];M=np.load(f'CP1367-{q.view}-sky-actual-fixed-masks-private.npz')
def read(p):return np.array(Image.open(p).convert('RGB'),float)/255
b=read(q.prior);c=read(q.candidate);assert b.shape==c.shape;d=np.abs(b-c)
def metric(mask):
 z=d[mask];return dict(pixels=int(mask.sum()),meanRGBChange=float(z.mean()),strongChangedFraction=float(np.mean(z.max(1)>C['strongChange'])))
out=dict(view=q.view,core=metric(M['core']),outside=metric(M['outside']),horizon=metric(M['horizon']))
out['passOutside']=out['outside']['meanRGBChange']<=C['maximumOutsideMeanRGBChange'] and out['outside']['strongChangedFraction']<=C['maximumOutsideStrongChangedFraction']
out['passHorizon']=out['horizon']['meanRGBChange']<=C['maximumHorizonMeanRGBChange']
if q.view=='q79':
 sr=M['source'];m=M['core'];v=M['building'];old=float(np.mean(abs(b[m]-sr[m])));new=float(np.mean(abs(c[m]-sr[m])));bb=float(np.mean(abs(b[v]-sr[v])));bc=float(np.mean(abs(c[v]-sr[v])))
 out.update(priorCoreMAE=old,candidateCoreMAE=new,coreErrorReduction=1-new/old,priorBuildingMAE=bb,candidateBuildingMAE=bc,buildingRelativeRegression=bc/bb-1)
 out['passSourceCore']=out['coreErrorReduction']>=C['minimumQ79CoreSourceErrorReduction'];out['passBuilding']=out['buildingRelativeRegression']<=C['maximumBuildingSourceMAERegression'];out['passQuantitative']=bool(out['passOutside'] and out['passHorizon'] and out['passSourceCore'] and out['passBuilding'])
else:out['passQuantitative']=bool(out['passOutside'] and out['passHorizon'] and out['core']['meanRGBChange']>=C['minimumRiverCoreMeanChange'])
out['visualSelectionSeparatelyRequired']=True;Path(f'CP1367-{q.view}-actual-qualification-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
