"""Recover the actual lit Customs House clock dial radius and texture using
native training photos. Only the visible east/front clock face is fitted;
other dials reuse the shared design on approximate side orientations."""
import numpy as np,json,cv2,math
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387');D=p/'west-landmarks-483';rows=json.load(open(D/'manifest.json'))['sources'][:5];A=json.load(open(p/'west-landmarks-483-fit.json'));C=np.array(A['customsFrontClockCenter']['worldM']);T=np.array(A['customsFlagpoleBase']['worldM']);normal=C-T;normal[1]=0;normal/=np.linalg.norm(normal);tangent=np.cross([0.,1.,0.],normal);tangent/=np.linalg.norm(tangent);up=np.array([0.,1.,0.])
def proj(P,q):
 R=np.array(q['rotationWorldToCamera']);X=(P-np.array(q['cameraWorldM']))@R.T;fx,fy,cx,cy=np.array(q['intrinsicsNormalized'])*1024;return np.stack([X[:,0]/X[:,2]*fx+cx,X[:,1]/X[:,2]*fy+cy],-1)
im=[];masks=[]
for q in rows:
 I=np.asarray(Image.open(q['key'] and D/(q['key']+'.jpg')).convert('RGB'));uv=proj(C[None],q)[0];yy,xx=np.mgrid[:1024,:1024];roi=(abs(xx-uv[0])<34)&(abs(yy-uv[1])<34);x=I.astype('i2');mask=roi&(x[:,:,0]>145)&(x[:,:,1]>145)&(x[:,:,0]-x[:,:,2]>27)&(x[:,:,1]-x[:,:,2]>18)
 im.append(I);masks.append(mask)
angles=np.linspace(0,2*np.pi,128,endpoint=False);scores=[]
for r in np.arange(1.7,3.21,.025):
 P=C+r*(np.cos(angles)[:,None]*tangent+np.sin(angles)[:,None]*up);v=[]
 for q,m in zip(rows,masks):
  a=np.zeros(m.shape,'u1');cv2.fillPoly(a,[np.round(proj(P,q)).astype('i4')],1);a=a>0;v.append(float(np.sum(a&m)/max(1,np.sum(a|m))))
 scores.append((float(np.median(v)),float(r),v))
score,r,ious=max(scores,key=lambda x:x[0]);N=256;yy,xx=np.mgrid[:N,:N].astype('f4');U=((xx+.5)/N*2-1);V=(1-(yy+.5)/N*2);W=C+r*(U[...,None]*tangent+V[...,None]*up);# use front-most source by face normal angle
w=[]
for i,q in enumerate(rows):
 v=np.array(q['cameraWorldM'])-C;cos=float(v@normal/np.linalg.norm(v));w.append(max(cos,0)**3/np.linalg.norm(v)**2)
i=int(np.argmax(w));q=rows[i];uv=proj(W.reshape(-1,3),q).reshape(N,N,2).astype('f4');rgb=cv2.remap(im[i],uv[...,0],uv[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT);alpha=np.uint8((U*U+V*V<=1)*255)
Image.fromarray(np.dstack([rgb,alpha])).save(D/'clock-face-dusk.png');report={'frontClockCenterM':C.tolist(),'faceNormalWorld':normal.tolist(),'estimatedRadiusM':r,'medianTrainingYellowDialIoU':score,'sourcePerViewIoU':ious,'textureSource':q['key'],'textureResolution':N,'limits':'Radius estimated from lit dial segmentation, actual native training color rectified onto metric disk. Clock hands fixed capture instant; night emission and daytime color estimated. Other side dials reuse the design.'};(p/'west-clock-483-face-report.json').write_text(json.dumps(report,indent=2));print(report)
