"""Global physical diffuse calibration from three frozen training renders;
no held-out photos, no finished-image postprocessing."""
import numpy as np,json
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/ground-calibration-446')
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
rat=[];rows=[]
for q in json.load(open(p/'cases.json')):
 n=q['name'];A=np.asarray(Image.open(p/(n+'-ref.png')).convert('RGB'),dtype=float)/255;B=np.asarray(Image.open(p/(n+'-render.png')).convert('RGB'),dtype=float)/255;m=np.asarray(Image.open(p/(n+'-mask.png')).convert('L'))>127
 a,b=lin(A),lin(B);ok=m&(a.min(2)>.025)&(b.min(2)>.025)&(a.max(2)<.8)&(b.max(2)<.8);v=a[ok]/b[ok];rat.append(v);rows.append({'name':n,'pixels':int(ok.sum()),'trainingMedianLinearRGBRatio':np.median(v,axis=0).tolist(),'trainingMAE':float(np.abs(A-B)[m].mean())})
gain=np.clip(np.median(np.concatenate(rat),axis=0),.70,1.65);(p/'fit-report.json').write_text(json.dumps({'cases':rows,'globalLinearDiffuseGain':gain.tolist(),'limits':'Fit using three existing frozen training photos only; actual holdout appearance test required. No post-processing gain to finished render.'},indent=2))
