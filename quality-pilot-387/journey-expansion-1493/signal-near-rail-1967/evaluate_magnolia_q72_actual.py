"""Fixed matched q72 actual raw render pair. No masks or thresholds updated
after rendering. Actual silhouette detection independent of projected width
except fixed source ROI. Source reference exposure not assumed calibrated."""
import json,hashlib,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_closing,gaussian_filter1d
P=Path.cwd();f=P/'magnolia-q72-actual-gate-frozen-private.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='24711fff61b1c2aae2832f8ebfc7937e8581425274025483651cb65a891ea8c1';D=json.load(f.open());G=D['gate'];M=np.load(P/'magnolia-q72-actual-fixed-masks-private.npz');A=json.load((P/'magnolia-prior-q72-actual-audit-private.json').open());B=json.load((P/'magnolia-candidate-q72-actual-audit-private.json').open());assert A['camera']==B['camera'] and A['sceneObjects']==B['sceneObjects'] and B['allOtherObjectsAndLightsUnchanged'] and B['layer']['sameMaterialDatablocks'];
p=Image.open(P/'magnolia-prior-q72-actual-private.png').convert('RGB');q=Image.open(P/'magnolia-candidate-q72-actual-private.png').convert('RGB');s=Image.open(P/'magnolia-q72-held-reference-800x640-private.png').convert('RGB');I=[np.asarray(x)/255. for x in (p,q,s)];assert all(a.shape==(640,800,3)for a in I)
records=[]
for rec in D['sourceWidthRecords']:
 y=int(round(rec['scanY']*.8));source=np.array(rec['sourceBounds'])*.8;a,b=np.array(rec['nativeBounds'])*.8;c,d=np.array(rec['candidateBounds'])*.8;lo=max(0,int(min(source[0],a,c))-16);hi=min(800,int(max(source[1],b,d))+17);X=np.arange(lo,hi);edges=[]
 for im in I[:2]:
  L=np.median(im[y-2:y+3,lo:hi]@np.array([.2126,.7152,.0722]),axis=0);L=gaussian_filter1d(L,.8);outer=(X<min(source[0],a,c)-7)|(X>max(source[1],b,d)+7);sky=np.median(L[outer]);idx=np.flatnonzero(binary_closing(L<sky-.08,structure=np.ones(3)));segments=np.split(idx,np.where(np.diff(idx)>1)[0]+1)if len(idx) else[];mid=source.mean();segments=[v for v in segments if len(v)>=8 and X[v[0]]<mid<X[v[-1]]];edges.append([int(X[segments[0][0]]),int(X[segments[0][-1]]+1)]if len(segments)==1 else None)
 records.append(dict(zM=rec['zM'],sourceBounds=source.tolist(),priorBounds=edges[0],candidateBounds=edges[1],priorWidthError=abs((edges[0][1]-edges[0][0])-(source[1]-source[0]))if edges[0]else None,candidateWidthError=abs((edges[1][1]-edges[1][0])-(source[1]-source[0]))if edges[1]else None))
 print(records[-1],flush=True)
valid=[r for r in records if r['priorBounds'] and r['candidateBounds']];e0=float(np.mean([r['priorWidthError']for r in valid]))if valid else None;e1=float(np.mean([r['candidateWidthError']for r in valid]))if valid else None;reduction=(e0-e1)/e0 if e0 and e1 is not None else None;metrics={}
for name in ('roi','boundary','sky'):
 mask=M[name];a=float(np.mean(abs(I[0][mask]-I[2][mask])));b=float(np.mean(abs(I[1][mask]-I[2][mask])));metrics[name]=dict(pixels=int(mask.sum()),priorMae=a,candidateMae=b,relativeChange=(b-a)/a)
delta=abs(I[1]-I[0]);outside=M['outside'];outMean=float(delta[outside].mean());outStrong=float(np.mean(delta[outside].max(1)>G['strongDelta']));passed=len(valid)>=G['minActualDetectedUpperLevels']and reduction is not None and reduction>=G['minActualWidthMaeReduction']and metrics['roi']['relativeChange']<=G['maxSourceRoiRelativeRegression']and metrics['boundary']['relativeChange']<=G['maxBoundaryRelativeRegression']and outMean<=G['maxOutsideMeanDelta']and outStrong<=G['maxOutsideStrongFraction'];report=dict(row=72,records=records,detectedLevels=len(valid),priorWidthMaePx=e0,candidateWidthMaePx=e1,widthReduction=reduction,metrics=metrics,outsideMeanDelta=outMean,outsideStrongFraction=outStrong,passedNumeric=bool(passed),limits='Actual rendered silhouette threshold and fixed source-color masks. Visual review and translated actual required; source color is uncalibrated. No global scene quality claim.');(P/'magnolia-q72-actual-metrics-private.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
# Same crop in all three actual/source references, label clearly.
R=(int(min(r['sourceBounds'][0]for r in records))-30, int(min(r['scanY']for r in D['sourceWidthRecords'])*.8)-35,int(max(r['sourceBounds'][1]for r in records))+30,int(max(r['scanY']for r in D['sourceWidthRecords'])*.8)+50);out=Image.new('RGB',((R[2]-R[0])*3*2,(R[3]-R[1])*2+25));dr=ImageDraw.Draw(out)
for k,(im,label)in enumerate(zip((p,q,s),('Actual prior','Actual taper','Withheld photograph'))):
 z=im.crop(R).resize(((R[2]-R[0])*2,(R[3]-R[1])*2),Image.Resampling.NEAREST);out.paste(z,(k*z.width,25));dr.text((k*z.width+5,5),label,fill='white')
out.save(P/'magnolia-q72-actual-comparison-private.jpg',quality=96)
