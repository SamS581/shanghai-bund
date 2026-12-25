"""Bake upper Bank of China east facade and Peace Hotel east roof from a real
licensed overcast photograph into local measured plane coordinates.
Source masks manually exclude sky, trees, adjoining facades, and roof edges.
No hallucinated regions; unobserved texels transparent. Source pose is
approximate and must be validated in translated rendered views."""
import cv2,numpy as np,json
from pathlib import Path
from PIL import Image,ImageOps
cv2.setNumThreads(1)
p=Path('quality-pilot-387');q=p/'commons-day-568';out=p/'north-facades-578';out.mkdir(exist_ok=True)
D=json.load(open(p/'north-landmarks-575/landmarks-fit-private.json'));P=lambda k:np.array(D[k]['worldM'])
M=json.load(open(q/'walkway-2019-1-calibration-576-constrained-private.json'));C=np.array(M['cameraWorldM']);R=np.array(M['R']);f=M['focalPx']
A=np.array(ImageOps.exif_transpose(Image.open(q/'walkway-2019-1.jpg')).convert('RGB'));H,W=A.shape[:2];sx=W/1200;sy=H/800
def proj(X):
 v=(X-C)@R.T;uv=v[:,:,:2]/v[:,:,2:]*f+[600,400];return (uv[:,:,0]*sx-.5).astype('f4'),(uv[:,:,1]*sy-.5).astype('f4')
def bake(name,X,poly,domain,details,fadePx=14):
 u,v=proj(X);rgb=cv2.remap(A,u,v,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
 mask=np.zeros((H,W),'u1');cv2.fillPoly(mask,[np.round(np.array(poly)*[sx,sy]).astype('i4')],255)
 dist=cv2.distanceTransform(mask,cv2.DIST_L2,3);alpha=np.clip(dist/(fadePx*min(sx,sy)),0,1)
 # Preserve actual edges without contaminating texture samples outside source.
 alpha=cv2.remap(alpha,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*domain
 im=np.dstack([rgb,np.round(255*alpha).astype('u1')]);Image.fromarray(im).save(out/(name+'-rgba.png'))
 pixels=int((alpha>.05).sum());print(name,im.shape,pixels,flush=True)
 return dict(name=name,texture=str(out/(name+'-rgba.png')),validPixels=pixels,totalPixels=int(alpha.size),coverage=float((alpha>.05).mean()),**details)
# Upper tower East face: use the measured window center to determine the actual
# vertical face plane, rather than extruding from a cornice.
a=P('bankChinaEastRoofSouthCorner');b=P('bankChinaEastRoofNorthCorner');w=P('bankChinaEastCenterTopWindow');t=b-a;t[1]=0;L=np.linalg.norm(t);t/=L;n=np.array([-t[2],0,t[0]]);offset=float(np.dot(w-a,n));origin=a+n*offset;origin[1]=0
u0,u1=.25,L-.25;v0,v1=26.,59.25;W0,H0=round((u1-u0)*36),round((v1-v0)*36)
U,V=np.meshgrid(np.linspace(u0,u1,W0),np.linspace(v1,v0,H0));X=origin+U[:,:,None]*t+V[:,:,None]*[0,1,0]
# Deliberately conservative visible east-facing upper shaft, excluding
# cornice/side planes and foreground trees. Coordinates at 1200x800.
bankpoly=[(870,248),(936,205),(944,310),(950,423),(892,443),(876,403)]
bank=bake('bank-east-upper',X,bankpoly,np.ones((H0,W0),'f4'),dict(originWorldM=origin.tolist(),axisWorld=t.tolist(),normalWorld=n.tolist(),uBounds=[u0,u1],vBounds=[v0,v1],physicalPlaneOffsetFromEaveM=offset,assumedTopWallY=v1,sourcePolygon=bankpoly),fadePx=5)
# Peace roof measured triangular East-facing plane. Use barycentric texture
# coordinates; source crop is actual copper roof, no neighboring pixels.
a=P('peaceEastRoofSouthCorner');b=P('peaceEastRoofNorthCorner');c=P('peaceLanternBaseRoofPeak')
W1,H1=450,580;U,V=np.meshgrid(np.linspace(0,1,W1),np.linspace(1,0,H1));X=a+U[:,:,None]*(b-a)+V[:,:,None]*(c-(a+b)/2)
domain=((U>=V*.5)&(U<=1-V*.5)).astype('f4')
# mask interior roof face only; photo shows the east plane to left of hip.
peacepoly=[(783,342),(811,331),(812,288),(807,287),(786,331)]
peace=bake('peace-east-roof',X,peacepoly,domain,dict(southCorner=a.tolist(),northCorner=b.tolist(),peak=c.tolist(),sourcePolygon=peacepoly),fadePx=2)
rep={'source':'Balon Greyjoy, 20191112 Bund walkway-1, CC0. Native training triangulation from Mapillary CC BY-SA 4.0.','bank':bank,'peace':peace,'limits':'Upper shaft plane and triangular east roof baked exactly from masked photo samples. Height extent approximate, camera focal/height constrained at bounds, source outside north route. No invented color in holes, no actual 3D model selection until real render checked.'}
(out/'bake-report-private.json').write_text(json.dumps(rep,indent=2))
