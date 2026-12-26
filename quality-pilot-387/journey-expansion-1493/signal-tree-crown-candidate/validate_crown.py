from fit_crown import *
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
rpolys={
87:[[519,264],[551,275],[567,292],[566,310],[597,321],[602,348],[580,359],[604,384],[601,416],[567,434],[555,460],[517,467],[503,451],[518,434],[486,416],[481,384],[498,369],[485,344],[477,315],[480,300],[505,316],[526,299]],
92:[[506,249],[534,255],[560,276],[578,300],[570,322],[582,345],[572,360],[589,378],[579,403],[555,414],[547,431],[508,435],[482,421],[487,401],[479,379],[486,356],[507,341],[489,321],[478,298],[503,295],[526,312]],
97:[[518,300],[542,298],[556,309],[562,330],[554,343],[573,355],[573,375],[552,394],[551,408],[515,416],[493,407],[502,391],[488,376],[491,354],[499,337],[510,325]],
82:[[520,310],[545,312],[553,327],[565,338],[570,353],[566,365],[583,380],[572,396],[555,409],[549,439],[522,440],[510,428],[498,413],[501,396],[507,378],[499,361],[499,345],[512,337]]
}
poses=json.load(open(cc.P/'camera-registration-1505/journey-registered-poses-1505-private.json'))
a=np.load(cc.O/'young-tree-crown-geometry-v1-private.npz');v=a['V'];f=a['F'];m=a['M'];lp=np.load(cc.O/'leaf-centers-private.npz')['P']
def score(c,im,poly,name):
 rgb=im.astype(float);r,g,b=rgb.transpose(2,0,1);pm=np.zeros(im.shape[:2],np.uint8);cv2.fillPoly(pm,[np.array(poly,np.int32)],1)
 cm=((r-b>11)&(g-b>10)&(r<g*1.55)&(g<r*1.55)&(g>30)&(r<200)&(pm>0)).astype('uint8')
 cm=cv2.morphologyEx(cm,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
 p=proj(c,v).round().astype(np.int32); pred=np.zeros_like(cm)
 for tri in p[f[m>0]]:cv2.fillConvexPoly(pred,tri,1)
 # Exact geometric leaf mask rasterized as projected triangles. Dilation only for uncertainty.
 d=cv2.dilate(cm,np.ones((9,9),np.uint8));qd=cv2.dilate(pred,np.ones((9,9),np.uint8))
 uv=proj(c,lp);xy=np.round(uv).astype(int);s=d[xy[:,1],xy[:,0]]
 pb=cv2.boundingRect(pred);cb=cv2.boundingRect(cm)
 out=im.copy();out[(pred>0)&(d==0)]=[230,60,20];out[(pred>0)&(d>0)]=[90,240,90]
 Image.fromarray(out).save(cc.O/f'crown-validation-{name}-private.jpg',quality=90)
 return dict(leafCenterOliveSupportWithin4pxFraction=float(s.mean()),projectedLeafPixels=int(pred.sum()),sourceColorPixels=int(cm.sum()),projectedPixelsNearObservedColor=float((pred*d).sum()/pred.sum()),sourceColorNearProjectedLeafFraction=float((cm*qd).sum()/cm.sum()),projectedBoundsLTRB=[pb[0],pb[1],pb[0]+pb[2]-1,pb[1]+pb[3]-1],sourceColorBoundsLTRB=[cb[0],cb[1],cb[0]+cb[2]-1,cb[1]+cb[3]-1],bboxAbsEdgeMedianPx=float(np.median(np.abs(np.array([pb[0],pb[1],pb[0]+pb[2]-1,pb[1]+pb[3]-1])-np.array([cb[0],cb[1],cb[0]+cb[2]-1,cb[1]+cb[3]-1])))))
rr={}
for i in [60,62,64,65,66,68,69,70]:rr[f'refined-{i}']=score(cc.C[i],np.array(Image.open(cc.O/f'crown-source-{i}-private.jpg')),polys[i],f'refined-{i}')
for i in rpolys:
 p=poses[i];rr[f'whole-reserve-{i}']=score(np.array(p['candidateCameraLocalM']),np.array(Image.open(cc.O/f'crown-reserve-{i}-private.jpg')),rpolys[i],f'whole-reserve-{i}')
# Horizontal separation from actual upper source path and route. No claim lower path.
footprint=v[:,[0,2]].mean(0)
def clearance(line):
 line=np.array(line);d=line[1:]-line[:-1];t=np.clip(np.sum((footprint-line[:-1])*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-9),0,1);return float(max(0,np.linalg.norm(footprint-line[:-1]-t[:,None]*d,axis=1).min()-2.6))
route=json.load(open(cc.P/'journey-contract-1496-public.json'))['routeGeometry'][0]['polylineXZ']
lo=cc.C[50:75][:,[0,2]]
rr['planarClearance']={'conservativeCrownFootprintRadiusM':2.6,'upperTrainingPathDistanceM':clearance(lo),'mappedUpperRouteCenterDistanceM':clearance(route)}
rr['notes']='Training masks selected manually before geometry; reserved masks independent segmentation estimates. Supports color silhouettes, not depth, and reserves unrefined pose. Actual photo colors may include background due to incomplete narrow foliage pixel isolation. Projection only; no rendered photometric assessment.'
(cc.O/'crown-validation-public.json').write_text(json.dumps(rr,indent=2))
for k,val in rr.items():print(k,val if not isinstance(val,dict) else {i:round(j,3) if isinstance(j,float) else j for i,j in val.items()})
