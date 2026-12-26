"""Source-preserving candidate pavement fill for actual rendering.
Fill near gaps <=0.60m with inferred neighbor colors; far gaps remain
explicit procedural fallback in renderer. Measured source RGB and
support bytes preserved. Geometry candidate width is not walkable area."""
import numpy as np,cv2,json
from pathlib import Path
from scipy.ndimage import distance_transform_edt,gaussian_filter
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-full-ground-atlas-1571';A=cv2.imread(str(D/'full-west-dusk-atlas-private.png'),cv2.IMREAD_UNCHANGED);assert A is not None;a=json.load(open(D/'full-west-atlas-1571-public.json'));pitch=a['texelPitchM'];valid=A[...,3]>0;H,W=valid.shape
# Chunk with halo bounds memory and ensure nearest support inside
# maximum fill distance. Preserve actual measured original.
B=A.copy();pro=np.zeros((H,W),'u1');pro[valid]=255;r=int(np.ceil(.60/pitch))+2
for i in range(0,H,600):
 j=min(i+600,H);lo=max(0,i-r);hi=min(H,j+r);m=valid[lo:hi];dist,idx=distance_transform_edt(~m,return_indices=True);piece=A[lo:hi,:,:3];fill=piece[idx[0],idx[1]];s=slice(i-lo,j-lo);f=(dist[s]*pitch<=.60)&(~m[s]);rgb=B[i:j,:,:3];rgb[f]=fill[s][f];B[i:j,:,3][f]=np.clip((1-dist[s][f]*pitch/.72)*180+50,0,255).astype('u1');pro[i:j][f]=128
# Confirm no observed byte altered.
assert np.array_equal(A[valid],B[valid]);cv2.imwrite(str(D/'full-west-dusk-candidate-fill-private.png'),B);cv2.imwrite(str(D/'full-west-provenance-private.png'),pro)
rep={'sourcePixelsUnchanged':int(valid.sum()),'observedAreaM2':float(valid.sum()*pitch**2),'nearExplicitlyInferredPixels':int((pro==128).sum()),'nearExplicitlyInferredAreaM2':float((pro==128).sum()*pitch**2),'unobservedPixels':int((pro==0).sum()),'maxInferredDistanceM':.60,'limits':'Inferred color fill only, no measured additional surface area, source geometry and physical collision not verified. Render fallback separate.'};(D/'full-west-fill-1581-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
