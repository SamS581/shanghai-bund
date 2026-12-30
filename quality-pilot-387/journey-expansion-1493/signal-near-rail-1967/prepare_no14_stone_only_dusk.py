"""Separate source-grounded stone-only trial after rejected glazing double detail.
Fixed native geometry; exclude all opening/mullion/trim/glazing neighborhoods
and dark source feature ghosts. No fit to any held color or actual pixel."""
import json,hashlib,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt,binary_dilation,median_filter
P=Path.cwd();f=P/'no14-direct-observed-dusk-candidate-private.png';assert hashlib.sha256(f.read_bytes()).hexdigest()=='0d032e5961c970922408d3f1500b3834b5a7cc8b462626f5af0ea49968cb9aa9'
# Exact geometry raster from original source candidate. Never modify geometry or
# recompute/tune direct appearance. Select only source-qualified native stone.
prefix=(P/'prepare_no14_direct_dusk_source.py').read_text().split("col,gate,rows=sample('train')")[0];exec(compile(prefix,'prepare_no14_direct_dusk_source.py','exec'))
E=np.load(P/'no14-direct-dusk-native-world-private.npz');assert np.array_equal(E['Y'],Y)and np.array_equal(E['X'],X);K=E['keep'];prior=np.asarray(Image.open(P/'no14-direct-observed-dusk-candidate-private.png').convert('RGBA'),float)/255
# Native front-most stone only, >0.65m from every non-stone opening, trim, side,
# mullion or exterior. Physical clearance is based on existing geometry not held residual.
dist=distance_transform_edt(np.pad(group==1,1),sampling=(zs/H,us/W))[1:-1,1:-1]
nativeStone=(group==1)&(dist>.65)
# Independently source-qualified colors may still include shifted dark window
# appearance in masonry because native geometric landmark residual is nonzero.
# Exclude dark and high-gradient source details using training source only,
# preserve relatively uniform stone tones, no source windows painted on masonry.
obs=prior[...,3]>.5;lum=prior[...,:3].mean(-1);base=np.median(lum[obs&(group==1)&nativeStone])
dark=obs&(lum<base-.095)
darkDist=distance_transform_edt(~dark,sampling=(zs/H,us/W))
safe=obs&nativeStone&(darkDist>.25)
# Smooth transition inside qualified alpha only, never grow support beyond it.
a=distance_transform_edt(safe,sampling=(zs/H,us/W));alpha=np.clip(a/.18,0,1)*safe
out=prior.copy();out[...,3]=alpha
Image.fromarray(np.uint8(np.clip(out*255,0,255)),'RGBA').save(P/'no14-stone-only-dusk-candidate-private.png')
keep=alpha[Y,X]>.9;report=dict(nativeExistingStonePixels=int((group==1).sum()),priorStrictDirectTexels=int(obs.sum()),stoneOnlyStrictAlphaTexels=int(keep.sum()),stoneOnlyAnyAlphaTexels=int((alpha>0).sum()),nativeOpeningClearanceM=.65,sourceDarkFeatureClearanceM=.25,sourceDarkThresholdBelowTrainingGlobalMedian=.095,alphaFeatherInsideM=.18,trainingMedianLuma=float(base),gates=dict(minHeldViews=2,minComparedPerView=1000,pooledRelativeMax=.90,perViewRelativeMax=1.03),limits='Training-source and exact old physical geometry only; upper/lower stone tone, no actual glazing, trim, mullion, geometry, lights, day/night change. q85 old actual excluded from judging new candidate.')
(P/'no14-stone-only-training-frozen-private.json').write_text(json.dumps(report,indent=2));np.savez_compressed(P/'no14-stone-only-native-mask-private.npz',Y=Y,X=X,keep=keep,alpha=alpha[Y,X]);print(report)
