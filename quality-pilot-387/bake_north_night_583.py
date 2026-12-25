"""Local night appearance atlas from actual 2025 CC-BY night photograph.
Pose candidate constrained by measured historic architecture, not globally
validated. Source masks exclude sky/trees/adjacent buildings; no fill invented.
Sample counts are resampled texels, not source resolution."""
import cv2,numpy as np,json
from PIL import Image,ImageOps
from pathlib import Path
cv2.setNumThreads(1)
p=Path('quality-pilot-387');out=p/'north-night-583';out.mkdir(exist_ok=True);q=p/'commons-walk-572';D=json.load(open(p/'north-landmarks-575/landmarks-fit-private.json'));P=lambda k:np.array(D[k]['worldM']);M=json.load(open(q/'night-bund-2025-west-calibration-582-constrained-private.json'));C=np.array(M['cameraWorldM']);R=np.array(M['R']);f=M['focalPx'];A=np.array(ImageOps.exif_transpose(Image.open(q/'night-bund-2025.jpg')).convert('RGB'));H,W=A.shape[:2];sx=W/1200;sy=H/800
def bake(name,X,poly,domain,details,fadePx=3):
 Y=(X-C)@R.T;uv=Y[:,:,:2]/Y[:,:,2:]*f+[600,400];u=(uv[:,:,0]*sx-.5).astype('f4');v=(uv[:,:,1]*sy-.5).astype('f4');rgb=cv2.remap(A,u,v,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
 mask=np.zeros((H,W),'u1');cv2.fillPoly(mask,[np.round(np.array(poly)*[sx,sy]).astype('i4')],255);dist=cv2.distanceTransform(mask,cv2.DIST_L2,3);alpha=cv2.remap(np.clip(dist/(fadePx*min(sx,sy)),0,1),u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*domain
 im=np.dstack([rgb,np.round(255*alpha).astype('u1')]);Image.fromarray(im).save(out/(name+'-rgba.png'));count=int((alpha>.05).sum());print(name,count,flush=True);return dict(name=name,texture=str(out/(name+'-rgba.png')),resampledSupportedTexels=count,totalTexels=int(alpha.size),sourcePolygon=poly,**details)
a=P('bankChinaEastRoofSouthCorner');b=P('bankChinaEastRoofNorthCorner');c=P('bankChinaSouthRoofWestCorner');w=P('bankChinaEastCenterTopWindow');t=b-a;t[1]=0;L=np.linalg.norm(t);t/=L;n=np.array([-t[2],0,t[0]]);depth=-np.dot(c-a,n);off=np.dot(w-a,n);orig=a+n*off;orig[1]=0
def face(name,origin,axis,normal,length,poly):
 u0,u1=.35,length-.35;v0,v1=22.,58.9;U,V=np.meshgrid(np.linspace(u0,u1,round((u1-u0)*30)),np.linspace(v1,v0,round((v1-v0)*30)));X=origin+U[:,:,None]*axis+V[:,:,None]*[0,1,0];return bake(name,X,poly,np.ones_like(U),dict(originWorldM=origin.tolist(),axisWorld=axis.tolist(),normalWorld=normal.tolist(),uBounds=[u0,u1],vBounds=[v0,v1]))
bankE=face('bank-east-upper-night',orig,t,n,L,[(719,377),(751,377),(755,510),(723,512)])
# south face depth is measured cornice, wall inset approximate .35m.
origS=a+n*off+t*.35;origS[1]=0
bankS=face('bank-south-upper-night',origS,-n,-t,depth-.4,[(686,377),(715,375),(720,511),(702,509),(698,436),(688,404)])
pa=P('peaceEastRoofSouthCorner');pb=P('peaceEastRoofNorthCorner');peak=P('peaceLanternBaseRoofPeak');pt=pb-pa;pt[1]=0;pt/=np.linalg.norm(pt);pn=np.array([-pt[2],0,pt[0]]);pd=2*abs(np.dot(peak-(pa+pb)/2,pn));pc=pa-pn*pd
def roof(name,a,b,c,poly):
 U,V=np.meshgrid(np.linspace(0,1,360),np.linspace(1,0,460));X=a+U[:,:,None]*(b-a)+V[:,:,None]*(c-(a+b)/2);domain=((U>=V*.5)&(U<=1-V*.5)).astype('f4')
 return bake(name,X,poly,domain,dict(southCorner=a.tolist(),northCorner=b.tolist(),peak=c.tolist()),fadePx=1.5)
peaceE=roof('peace-east-roof-night',pa,pb,peak,[(654,361),(677,397),(679,400),(662,399)])
peaceS=roof('peace-south-roof-night',pc,pa,peak,[(653,361),(634,397),(662,399)])
center=(a+b)/2-n*depth*.5
report={'source':'Ernest Jourdier, Bund at night Shanghai.jpg (2025), CC BY 4.0. https://commons.wikimedia.org/wiki/File:Bund_at_night_Shanghai.jpg','bankEast':bankE,'bankSouth':bankS,'peaceEast':peaceE,'peaceSouth':peaceS,'roadsideRoofObservation':{'bankRoofGreenIlluminationObserved':True,'peaceRoofGreenIlluminationObserved':True,'estimatedBankRoofPeakY':64.6,'estimatedPeakSourcePx':[713,359],'basis':'Single constrained source projection over measured roof center; inferred central hip roof height, not multiview measured.'},'limits':'Approximate constrained source outside route, focal constraint at bound. Source radiance not absolute photometry; masks and atlas candidate only, no selection until actual rendered comparison.'}
(out/'bake-report-private.json').write_text(json.dumps(report,indent=2))
