"""Independent whole-photo check of the 1557 measured line-height
candidates, without re-fitting from holdout colors. Positive local
intensity contrast is necessary evidence, not full-image fidelity."""
import cv2,numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'ifc-luminous-bands-1557';a=json.load(open(P/'ifc-night-facades-1556/ifc-night-1556-public.json'));bands=json.load(open(D/'ifc-bands-1557-public.json'))['towers'];allc=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));rc=np.array([945.974,-50.304]);files={f.stem:f for fo in[P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')};hold=[q for q in allc if q['sequence']=='r2KyS04ZVvRltxAJsOonIe' and q['role']=='appearance-reserve' and q['id']in files and abs(np.linalg.norm(np.array(q['candidateCameraLocalM'],float)[[0,2]]-rc)-58.75)<4.25];cv2.setNumThreads(2);rows=[]
for k in np.linspace(0,len(hold)-1,min(12,len(hold))).astype(int):
 q=hold[k];C=np.array([q['candidateCameraLocalM'][0],8.67,q['candidateCameraLocalM'][2]]);R=np.array(q['rotationCameraToWorld']);im=cv2.imread(str(files[q['id']]),cv2.IMREAD_REDUCED_COLOR_2);gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f4')/255;H,W=gray.shape
 def sample(P):
  p=(P-C)@R;d=np.linalg.norm(p,axis=-1);x=(np.mod(np.arctan2(p[...,0],-p[...,2]),2*np.pi)*W/(2*np.pi)-.5).astype('f4');y=((.5-np.arcsin(np.clip(p[...,1]/d,-1,1))/np.pi)*H-.5).astype('f4');return cv2.remap(gray,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 def check(z,Y):
  p=np.array(z['startXZ']);b=np.array(z['endXZ']);e=b-p;L=np.linalg.norm(e);xz=p+np.linspace(.18,.82,40)[:,None]*e;pts=np.stack(np.broadcast_arrays(xz[None,:,0],Y[:,None],xz[None,:,1]),-1);c0=sample(pts);l=(sample(pts+[0,-1.1,0])+sample(pts+[0,1.1,0]))*.5;return np.median(c0-l,axis=1)
 vals=[];basevals=[]
 for z in a['faces']:
  if z['sourceViews']<3:continue
  p=np.array(z['startXZ']);b=np.array(z['endXZ']);e=b-p;n=np.array([e[1],-e[0]])/np.linalg.norm(e);v=C[[0,2]]-(p+b)/2;inc=v@n/np.linalg.norm(v)
  if inc<.45:continue
  yy=np.array([b['heightAboveGradeM']+z['bottomY']for b in bands[z['tower']]['bands']]);yy=yy[(yy>z['bottomY']+20)&(yy<z['topY']-6)]
  if len(yy)<5:continue
  vals.extend(check(z,yy));basevals.extend(check(z,np.linspace(yy.min(),yy.max(),len(yy))))
 if vals:
  v=np.array(vals);b=np.array(basevals);rows.append({'holdoutIndex':int(k),'lineChecks':len(v),'candidatePositiveContrastFraction':float((v>.015).mean()),'uniformPositiveContrastFraction':float((b>.015).mean()),'candidateMedianContrast':float(np.median(v)),'uniformMedianContrast':float(np.median(b))})
print(rows,flush=True);rep={'rows':rows,'whollyReservedFrames':len(rows),'candidateMeanPositiveFraction':float(np.mean([r['candidatePositiveContrastFraction']for r in rows])),'uniformMeanPositiveFraction':float(np.mean([r['uniformPositiveContrastFraction']for r in rows])),'candidateMeanMedianContrast':float(np.mean([r['candidateMedianContrast']for r in rows])),'uniformMeanMedianContrast':float(np.mean([r['uniformMedianContrast']for r in rows])),'limits':'Fixed 1557 candidate lines compared with same number evenly spaced across measured vertical bounds, both on same physical approximate envelope. Positive contrast is evaluated on entirely withheld source photos; no independent brightness calibration or full visual fidelity claim.'};(D/'ifc-band-holdout-1558-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k!='rows'},flush=True)
