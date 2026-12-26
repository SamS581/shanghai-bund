"""Triangulate two corresponding visible cornice corners of the mapped
Jin Yan building in actual registered west-shore photographs. Train60/65
(and73 right only); source62 explicitly reserved for validation. Pixel
anchors manually marked on fixed native rectilinear crops, not exact survey.
Fit one rigid horizontal translation and a common cornice elevation."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-jinyan-roof-correspondence-1677';O.mkdir(exist_ok=True);S=J/'signal-west-native-facade-1674'
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];direction=np.array([-25.,-2.,5.]);f=direction/np.linalg.norm(direction);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
# Map geometry corners extracted from actual CP813 1156865542 mesh.
p0=np.array([[147.768,28.5,565.483],[138.663,28.5,556.024]])
obs=[{60:[29,74],65:[219,70],62:[89,72]},{60:[181,91],65:[349,87],73:[565,128],62:[230,92]}]
fit=[]
for oi in obs:
 A=[];b=[]
 for i,uv in oi.items():
  if i==62:continue
  x,y=uv;ray=f+(x+.5-450)/600*r+(300-y-.5)/600*u;ray/=np.linalg.norm(ray);P=np.eye(3)-np.outer(ray,ray);A.append(P);b.append(P@C[i])
 fit.append(np.linalg.lstsq(np.vstack(A),np.concatenate(b),rcond=None)[0])
fit=np.array(fit);shift=np.mean(fit[:,[0,2]]-p0[:,[0,2]],0);h=fit[:,1].mean();p1=p0.copy();p1[:,[0,2]]+=shift;p1[:,1]=h
def project(p,c):
 q=p-c;return np.array([449.5+600*(q@r)/(q@f),299.5-600*(q@u)/(q@f)])
rows=[]
for j,oi in enumerate(obs):
 for i,uv in oi.items():
  a=project(p0[j],C[i]);b=project(p1[j],C[i])
  rows.append({'corner':j,'camera':i,'role':'candidate-reserve' if i==62 else 'fit','markedPhotoXY':uv,'priorProjectedXY':a.tolist(),'candidateProjectedXY':b.tolist(),'priorPixelError':float(np.linalg.norm(a-uv)),'candidatePixelError':float(np.linalg.norm(b-uv))})
rpt={'mapWay':'1156865542','name':'金延大楼','priorCornersXYZ':p0.tolist(),'triangulatedCorniceXYZ':fit.tolist(),'fittedCornersXYZ':p1.tolist(),'rigidHorizontalShiftXZ':shift.tolist(),'oldCorniceY':28.5,'newCorniceY':float(h),'fixedBaseY':-5.58,'horizontalShiftM':float(np.linalg.norm(shift)),'trainingMarks':sum(t['role']=='fit'for t in rows),'reservedMarks':sum(t['role']=='candidate-reserve'for t in rows),'rows':rows,'limits':'Two manually marked matching outer wall-cornice corners. Candidate fits one horizontal translation and common height, not an architectural survey. Roof additions and window pattern are not yet fully modeled. Source62 excluded from this geometry fit, not whole-photo prior holdout.'}
(O/'jinyan-roof-correspondence-public.json').write_text(json.dumps(rpt,indent=2));print(json.dumps(rpt,indent=2))
for i in(60,62,65,73):
 im=Image.open(S/f'source{i}-west-photo-private.jpg').convert('RGB');dr=ImageDraw.Draw(im)
 for q in rows:
  if q['camera']!=i:continue
  x,y=q['markedPhotoXY'];u0,v0=q['priorProjectedXY'];u1,v1=q['candidateProjectedXY']
  dr.ellipse((x-4,y-4,x+4,y+4),outline=(255,223,50),width=2);dr.line([(u0,v0),(x,y)],fill=(255,40,60),width=2);dr.ellipse((u1-4,v1-4,u1+4,v1+4),outline=(20,245,140),width=2)
 im.save(O/f'source{i}-roof-mark-diagnostic-private.jpg',quality=93)
