"""Measured tree envelope candidates from fused training-only voxels.
Existing centers retained; reserve independent depth-map points to reject
unreliable height/radius changes. No claim of exact branch geometry."""
import json,numpy as np
from scipy.spatial import cKDTree
from pathlib import Path
p=Path('quality-pilot-387');a=np.load(p/'canopy-evidence-477.npz');V=a['voxelCenters'];Q=a['reservedPoints'];R=json.load(open(p/'canopy477-tree-centers.json'));C=np.array([r['center'] for r in R]);tree=cKDTree(C[:,[0,2]]);d,i=tree.query(V[:,[0,2]]);e,j=tree.query(Q[:,[0,2]]);out=[]
for k,r in enumerate(R):
 # Same center, modest radial search; robust nearest-tree assignment.
 oldH=4.8*r['scale'][2];oldRadius=2.3*r['scale'][0];rad=max(5,min(9,oldRadius*1.5));sel=(i==k)&(d<rad);tes=(j==k)&(e<rad)
 if sel.sum()<40 or tes.sum()<20:continue
 h=float(np.percentile(V[sel,1]-C[k,1],95));ht=float(np.percentile(Q[tes,1]-C[k,1],95));w=float(np.percentile(d[sel],90));wt=float(np.percentile(e[tes],90));h=min(20,max(4,h));w=min(7.5,max(2,w));oldErr=abs(oldH-ht)+abs(oldRadius-wt);newErr=abs(h-ht)+abs(w-wt)
 # Require independent consistency and substantial improvement, keep original
 # center rather than shifting to view-biased front surface.
 accepted=bool(abs(h-ht)<2.0 and abs(w-wt)<1.5 and newErr<oldErr*.80)
 out.append({'name':r['name'],'center':r['center'],'oldHeightM':oldH,'oldRadiusM':oldRadius,'candidateHeightM':h,'candidateRadiusM':w,'reservedHeightM':ht,'reservedRadiusM':wt,'trainVoxels':int(sel.sum()),'reservedPoints':int(tes.sum()),'oldEnvelopeDeviationM':float(oldErr),'candidateEnvelopeDeviationM':float(newErr),'accepted':accepted})
a0=[q for q in out if q['accepted']];rep={'testedTreeCenters':len(out),'acceptedMeasuredEnvelopes':len(a0),'medianOldDeviationM':float(np.median([q['oldEnvelopeDeviationM'] for q in a0])) if a0 else None,'medianCandidateDeviationM':float(np.median([q['candidateEnvelopeDeviationM'] for q in a0])) if a0 else None,'trees':out,'limits':'Visible canopy points assigned to nearest existing trunk center; overlap may mix adjacent foliage; independent depth map validation only, actual rendering required.'};(p/'canopy477-envelope-fit.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='trees'})
