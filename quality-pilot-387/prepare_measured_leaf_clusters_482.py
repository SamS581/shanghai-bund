"""Select leaf-cluster positions directly from corroborated half-meter stereo
vegetation voxels rather than guessing foliage from terrain. Require local
neighbors and an existing measured/fitted canopy envelope. One representative
per 1m cell plus camera agreement. Independent reserved map tests remain fixed."""
import json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');a=np.load(p/'canopy-evidence-477.npz');V=a['voxelCenters'];s=a['voxelSupport'];R=json.load(open(p/'canopy477-tree-centers.json'));fit={r['name']:r for r in json.load(open(p/'canopy477-envelope-fit.json'))['trees'] if r['accepted']};new=json.load(open(p/'missing-canopies-479-scene-report.json'))['newTrees']
C=np.asarray([q['center'] for q in R]+[q['centerM'] for q in new]);rad=np.asarray([fit[q['name']]['candidateRadiusM'] if q['name'] in fit else q['scale'][0]*2.3 for q in R]+[q['radiusM'] for q in new]);height=np.asarray([fit[q['name']]['candidateHeightM'] if q['name'] in fit else q['scale'][2]*4.8 for q in R]+[q['heightM'] for q in new]);d=np.linalg.norm(V[:,None,[0,2]]-C[None,:,[0,2]],axis=-1);dy=V[:,None,1]-C[None,:,1];same=((d<rad+0.25)&(dy>height*.25)&(dy<height+.4))
tree=cKDTree(V);neighbor=tree.query_ball_point(V,1.0,return_length=True);ok=(s>=5)&(neighbor>=5)&same.any(1)
P=V[ok];sup=s[ok];key=np.floor(P/0.8).astype('i4');order=np.argsort(-sup.astype(int),kind='stable');_,ix=np.unique(key[order],axis=0,return_index=True);ids=order[ix];P=P[ids];sup=sup[ids]
# Stable deterministic maximum number for shared leaf instances. Do not add
# arbitrary empty points or spread beyond the observed voxel center.
order=np.argsort(-sup.astype(int),kind='stable')[:5200];P=P[order];sup=sup[order]
np.savez_compressed(p/'measured-leaf-clusters-482.npz',positions=P.astype('f4'),support=sup.astype('u2'))
rep={'candidateLeafClusters':len(P),'sourceCorroboratedVoxels':len(V),'minimumCameraSupport':5,'minimumLocalVoxelNeighbors':5,'sampleSpacingM':.8,'medianCamerasPerCluster':float(np.median(sup)),'limits':'Measured voxel centers, actual leaf cluster shape is an open licensed botanical analogue. Only within inferred existing/added tree envelopes; no claims of branch identity or static volume unseen side.'};(p/'measured-leaf-clusters-482-report.json').write_text(json.dumps(rep,indent=2));print(rep)
