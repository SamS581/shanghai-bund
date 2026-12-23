"""Owner's high-resolution 2025 skyline: independent depth sweeps from
five calibrated photographs at distinct positions. Strict static-building
masks, cross-source & cross-depth checks; no raw owner images published."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from scipy.ndimage import median_filter
p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(3)
views=json.load(open('data/reconstruction/owner-skyline-refined.json'))['views']
# manually observed roof outlines on the original 800×600 preview.
# omit foreground lamps/people, water, boats. Segmentation is conservative.
polys=[
 [(100,395),(102,355),(127,348),(144,314),(175,340),(176,351),(203,328),(231,329),(240,245),(233,230),(244,215),(247,165),(251,215),(264,223),(255,248),(257,331),(273,332),(283,306),(305,326),(316,354),(333,345),(335,302),(351,302),(353,361),(382,361),(398,325),(404,276),(425,276),(434,313),(443,274),(459,263),(462,240),(485,239),(492,310),(505,305),(519,172),(535,174),(550,294),(574,292),(582,309),(604,309),(611,286),(647,287),(657,318),(674,329),(690,346),(700,356),(700,396)],
 [(91,405),(93,349),(115,342),(125,322),(143,340),(154,353),(176,344),(201,335),(212,252),(212,238),(225,219),(229,145),(232,220),(244,235),(235,250),(233,330),(253,334),(275,313),(295,325),(309,355),(321,356),(324,310),(341,308),(345,365),(373,365),(395,326),(400,285),(416,284),(428,325),(430,280),(451,273),(457,250),(481,247),(490,319),(510,310),(514,182),(532,182),(547,307),(575,306),(591,318),(613,298),(638,297),(643,330),(661,340),(683,369),(695,406)],
 [(1,425),(25,378),(42,374),(71,393),(93,366),(104,318),(109,267),(105,250),(117,243),(132,158),(136,158),(126,243),(143,252),(138,270),(131,338),(127,358),(149,351),(155,362),(178,345),(190,335),(207,340),(227,323),(252,347),(253,301),(268,299),(275,354),(303,357),(322,302),(343,300),(349,296),(368,295),(375,324),(395,346),(410,301),(426,285),(428,272),(449,270),(453,330),(468,309),(479,205),(493,206),(503,320),(528,322),(533,346),(541,326),(555,329),(564,358),(590,363),(594,374),(620,373),(643,396),(651,425)],
 [(0,407),(24,395),(41,379),(74,382),(100,350),(118,347),(139,270),(132,256),(142,247),(151,157),(154,158),(155,245),(164,256),(156,275),(153,323),(170,350),(189,352),(211,340),(230,320),(247,333),(263,328),(279,359),(295,359),(302,347),(316,349),(319,397),(349,378),(353,283),(376,279),(395,295),(406,335),(427,295),(447,270),(459,273),(466,263),(477,248),(499,244),(507,305),(519,305),(526,172),(543,173),(554,303),(580,304),(598,325),(614,339),(633,343),(645,367),(660,365),(673,390),(685,410)],
 [(0,415),(23,377),(42,368),(65,380),(82,309),(89,264),(80,255),(88,245),(103,150),(106,152),(102,244),(114,252),(107,274),(103,336),(123,358),(151,352),(155,338),(182,339),(190,317),(204,327),(229,326),(250,348),(263,321),(278,321),(279,354),(310,358),(314,290),(336,288),(344,282),(362,287),(373,319),(396,321),(403,312),(411,338),(429,302),(441,302),(454,288),(459,252),(473,247),(478,308),(495,307),(498,170),(512,171),(523,303),(549,301),(559,316),(581,333),(594,340),(608,348),(615,353),(631,363),(647,366),(665,407)]
]
# Some landmark areas may be occluded by close lamps: explicit exclusion.
excludes=[[],[],[(0,230,30,300),(675,298,708,435)],[(132,290,160,425),(470,320,492,425),(745,330,770,425)],[(120,315,151,430),(500,320,526,425),(735,331,755,425)]]
W,H=800,600;scale=.8;w,h=640,480;top=90;bottom=348;hh=bottom-top
ims=[];Ks=[];mask=[];Rs=[];Cs=[]
for i,v in enumerate(views):
 f=v['focalPixels']*scale;K=np.array([[f,0,400*scale],[0,f,300*scale],[0,0,1.]])
 maps=cv2.initUndistortRectifyMap(K,np.array([v['radial'],0,0,0,0]),None,K,(w,h),cv2.CV_32FC1)
 fn=next((a.prepared/'images').rglob(v['name']+'.jpg'));im=cv2.resize(cv2.imread(str(fn)),(w,h),interpolation=cv2.INTER_AREA);ims.append(cv2.remap(im,*maps,cv2.INTER_LINEAR))
 m=np.zeros((h,w),np.uint8);cv2.fillPoly(m,[np.rint(np.array(polys[i])*scale).astype(np.int32)],255)
 for x0,y0,x1,y1 in excludes[i]:cv2.rectangle(m,(round(x0*scale),round(y0*scale)),(round(x1*scale),round(y1*scale)),0,-1)
 mask.append(cv2.remap(m,*maps,cv2.INTER_NEAREST)>0);Ks.append(K);Rs.append(np.array(v['worldToCamera']));Cs.append(np.array(v['cameraLocalM']))
def normalized(g):
 mu=cv2.boxFilter(g,-1,(9,9));std=np.sqrt(np.maximum(cv2.boxFilter(g*g,-1,(9,9))-mu*mu,.000065));return (g-mu)/std,std
G=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)/255 for im in ims];raw=[]
levels=np.geomspace(380,2400,155).astype(np.float32)
for i,v in enumerate(views):
 K=Ks[i].copy();K[1,2]-=top;inv=np.linalg.inv(K);nr,tex=normalized(G[i][top:bottom]);cost=np.empty((len(levels),hh,w),np.float32)
 rotations=[(j,Rs[j]@Rs[i].T,Rs[j]@(Cs[i]-Cs[j])) for j in range(5) if j!=i]
 for k,d in enumerate(levels):
  errors=[]
  for j,rot,tr in rotations:
   M=Ks[j]@(rot+np.outer(tr,[0,0,1])/d)@inv
   src=cv2.warpPerspective(G[j],M,(w,hh),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
   valid=cv2.warpPerspective(mask[j].astype(np.uint8),M,(w,hh),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
   ng,_=normalized(src);e=cv2.boxFilter(np.minimum(abs(ng-nr),2.4),-1,(7,7));errors.append(np.where(valid,e,3))
  er=np.sort(np.array(errors),axis=0);cost[k]=.4*er[0]+.6*er[1]
 ix=cost.argmin(0);best=np.take_along_axis(cost,ix[None],0)[0]
 second=np.min(np.where(abs(np.arange(len(levels))[:,None,None]-ix)>3,cost,np.inf),axis=0)
 dep=levels[ix];med=median_filter(dep,5);m=mask[i][top:bottom]
 valid=m&(ix>0)&(ix<len(levels)-1)&(best<.86)&(second-best>.055)&(tex>.015)&(abs(dep-med)<.12*med)
 yy,xx=np.mgrid[top:bottom,0:w];rays=np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(Ks[i]).T
 X=(rays*dep[...,None])@Rs[i]+Cs[i];raw.append((dep,valid,m,X));print(v['name'],'candidates',int(valid.sum()),'of',int(m.sum()),flush=True)
 del cost
rows=[]
for i,(dep,valid,m,X) in enumerate(raw):
 agree=np.zeros(dep.shape,np.int8)
 for j,(od,ok,_,_) in enumerate(raw):
  if i==j:continue
  q=(X-Cs[j])@Rs[j].T;z=q[...,2];xy=q[...,:2]/np.maximum(z[...,None],.001);px=(xy[...,0]*Ks[j][0,0]+Ks[j][0,2]).astype('float32');py=(xy[...,1]*Ks[j][1,1]+Ks[j][1,2]-top).astype('float32')
  good=cv2.remap(ok.astype(np.uint8),px,py,cv2.INTER_NEAREST)>0;other=cv2.remap(od,px,py,cv2.INTER_NEAREST);agree+=good&(abs(other-z)<np.maximum(25,.07*z))
 valid&=(agree>=1)&(X[...,1]>0);_,lab,st,_=cv2.connectedComponentsWithStats(valid.astype(np.uint8));valid=(lab>0)&(st[lab,cv2.CC_STAT_AREA]>=9)
 row={'name':views[i]['name'],'selectedPixels':int(m.sum()),'supportedPixels':int(valid.sum()),'supportFraction':float(valid.sum()/m.sum()),'medianForwardDepthM':float(np.median(dep[valid])) if valid.any() else None,'twoOtherDepthMaps':int((valid&(agree>=2)).sum())}
 print(row,flush=True);rows.append(row);color=cv2.applyColorMap(np.uint8(np.clip((dep-380)/1800,0,1)*255),cv2.COLORMAP_TURBO);color[~valid]=0;cv2.imwrite(str(a.out/f'depth-{i}.jpg'),color)
 np.savez_compressed(a.out/f'dense-{i}.npz',depth=dep,valid=valid,mask=m,world=X,K=Ks[i],R=Rs[i],C=Cs[i],top=top,rgb=ims[i][top:bottom])
(a.out/'metrics.json').write_text(json.dumps({'source':'Owner-authorized 2025 photos','views':rows,'levelsM':[380,2400],'limits':'Manually selected static skyline areas, two-source photometric and independent-depth agreement. Estimated intrinsics and GPS. No raw photos included.'},indent=2)+'\n')
