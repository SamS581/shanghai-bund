"""Fixed source-pose A/B of conditional geometry-only water height.
Water phase is not exact. Contact strip derives from source-only training
bank line; metrics complement visual check, do not establish realism."""
import json,numpy as np
from pathlib import Path
from scipy.ndimage import binary_erosion
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-waterline-anchored-datum-fit-private.json'));C={q['row']:q for q in json.load(open(R/'original-corridor-middle-pudong-holdout-cameras-private.json'))};theta,dist,z=D['bankLine'];n=np.array([np.cos(theta),0,np.sin(theta)]);v=np.array([-np.sin(theta),0,np.cos(theta)]);P=n*dist+np.array([0,z,0]);out=[];S=Image.new('RGB',(1320,600),'#222');dr=ImageDraw.Draw(S)
for j,i in enumerate((72,85)):
 c=C[i];assert c['part']=='holdout';o=np.asarray(c['cameraLocalM']);A=np.asarray(c['cameraFrame']);project=lambda p:((p-o)@A.T)[:2]/((p-o)@A.T)[2]*c['focalPx']+c['principal'];p0,p1=project(P-v*40),project(P+v*40);line=np.cross([*p0,1],[*p1,1]);line/=np.linalg.norm(line[:2])
 a=np.asarray(Image.open(R/f'original-corridor-middle-pudong-{i}-holdout-source-private.jpg').convert('RGB').resize((880,560),Image.Resampling.LANCZOS),dtype=float)/255.;b=np.asarray(Image.open(R/f'original-corridor-middle-pudong-{i}-prior-actual-private.png').convert('RGB'),dtype=float)/255.;q=np.asarray(Image.open(R/f'original-corridor-middle-water-datum-{i}-water-datum-actual-private.png').convert('RGB'),dtype=float)/255.;assert a.shape==b.shape==q.shape
 y,x=np.indices(a.shape[:2]);x=(x+.5)*1100/880;y=(y+.5)*700/560;contact=(abs(line[0]*x+line[1]*y+line[2])<12)&(x>min(p0[0],p1[0])+3)&(x<max(p0[0],p1[0])-3)
 water=(y>=425)&(y<=550);lum=a@np.array([.2126,.7152,.0722]);neutral=binary_erosion(water&(np.ptp(a,axis=2)<.12)&(lum>.25)&(lum<.72),iterations=3);assert neutral.sum()>8000 and contact.sum()>150
 def m(mask):return dict(pixels=int(mask.sum()),priorMAE=float(abs(a-b)[mask].mean()),candidateMAE=float(abs(a-q)[mask].mean()),actualPairMeanChange=float(abs(b-q)[mask].mean()))
 rec=dict(row=i,contact=m(contact),water=m(water),neutral=m(neutral),upper=m(y<240));out.append(rec);print(rec,flush=True)
 for k,(im,title)in enumerate(((a,'source'),(b,'prior actual'),(q,'new datum actual'))):
  x0=440*k;y0=300*j;S.paste(Image.fromarray((im*255).astype(np.uint8)).resize((440,280)),(x0,y0+20));dr.text((x0+4,y0+2),f'{i} {title}',fill='white')
# Contact image metrics include existing incomplete architecture; require
# source-consistency and no visible upper-sky regression. Actual walking
# view still necessary for optional selection.
contactBefore=np.mean([r['contact']['priorMAE'] for r in out]);contactAfter=np.mean([r['contact']['candidateMAE'] for r in out]);gate=bool(contactAfter<=1.03*contactBefore and all(r['neutral']['candidateMAE']<=1.03*r['neutral']['priorMAE'] and r['upper']['actualPairMeanChange']<.005 for r in out))
report=dict(views=out,meanContactPriorMAE=float(contactBefore),meanContactCandidateMAE=float(contactAfter),sourceImageNonRegressionGate=gate,limits='Fixed contact strip from source-only anchored bank line. Existing distant structure incomplete; exact contact is not inferred from pixel score. Visual integrated walk test mandatory.')
(R/'original-corridor-middle-water-datum-ab-metrics-private.json').write_text(json.dumps(report,indent=2));S.save(R/'original-corridor-middle-water-datum-ab-comparison-private.jpg',quality=95);print('gate',gate)
