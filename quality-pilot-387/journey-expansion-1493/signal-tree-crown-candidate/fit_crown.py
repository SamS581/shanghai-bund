import crop_context as cc
import numpy as np, cv2, json
from PIL import Image,ImageDraw
cc.F=850; T=[191,-1.5,547.8]
polys={
64:[[492,242],[529,252],[555,258],[575,280],[554,306],[565,328],[595,331],[601,349],[579,385],[607,399],[604,444],[559,455],[549,475],[520,489],[477,481],[465,462],[503,454],[471,442],[462,406],[477,382],[491,362],[487,338],[453,314],[445,297],[464,299],[498,320],[523,306]],
65:[[487,258],[524,268],[543,271],[559,269],[590,282],[568,299],[556,331],[591,330],[604,352],[590,366],[569,384],[614,407],[609,432],[574,444],[550,456],[544,483],[509,485],[470,490],[466,468],[503,458],[476,431],[463,401],[485,382],[499,370],[475,350],[455,326],[447,306],[470,298],[487,321],[519,309]],
66:[[495,259],[524,266],[546,272],[572,279],[592,272],[602,294],[572,320],[562,330],[593,333],[609,351],[583,375],[608,398],[612,422],[587,440],[553,452],[550,476],[489,487],[482,465],[507,448],[473,428],[466,401],[480,381],[500,370],[483,351],[462,328],[461,306],[480,301],[503,318],[524,306]],
68:[[519,285],[548,285],[550,310],[569,311],[572,334],[559,349],[589,357],[595,377],[579,393],[570,423],[550,433],[550,465],[522,470],[506,461],[500,442],[511,432],[499,419],[494,394],[480,374],[496,358],[486,344],[487,317],[507,310]],
69:[[519,293],[544,297],[556,319],[565,328],[573,341],[567,355],[590,361],[582,381],[566,397],[564,415],[551,431],[551,450],[519,452],[500,431],[497,414],[507,397],[494,381],[491,349],[497,331],[513,325]],
70:[[520,303],[545,303],[553,324],[571,329],[566,353],[584,358],[580,378],[564,397],[558,416],[548,439],[518,440],[506,425],[494,410],[497,386],[507,374],[498,354],[500,338],[513,330]],
62:[[504,276],[533,285],[551,301],[574,304],[567,328],[577,351],[569,374],[584,389],[581,413],[555,432],[555,447],[518,450],[491,437],[481,426],[500,410],[489,392],[493,369],[500,352],[481,333],[482,319],[507,325]],
60:[[517,293],[538,295],[562,308],[560,332],[571,349],[562,361],[576,376],[577,399],[550,417],[549,435],[520,438],[499,429],[495,413],[506,393],[499,375],[487,351],[494,321],[510,330]]
}
def mask(i):
 im=np.array(Image.open(cc.O/f'crown-source-{i}-private.jpg'))
 rgb=im.astype(float); r,g,b=rgb.transpose(2,0,1)
 m=np.zeros(im.shape[:2],np.uint8); cv2.fillPoly(m,[np.int32(polys[i])],1)
 v=(r-b>11)&(g-b>10)&(r<g*1.55)&(g<r*1.55)&(g>30)&(r<200)
 col=(m*v).astype('uint8')
 # 3 px support uncertainty; removes isolated color specks.
 col=cv2.morphologyEx(col,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
 dil=cv2.dilate(col,np.ones((7,7),np.uint8))
 return im,m,col,dil
def proj(c,p):
 f,r,u=cc.basis(c,T);d=p-c
 return np.stack([cc.F*(d@r)/(d@f)+cc.W/2-.5,cc.H/2-cc.F*(d@u)/(d@f)-.5],1)
def data():
 x,y,z=np.meshgrid(np.arange(188.7,193.2,.08),np.arange(-4.65,1,.08),np.arange(545.3,550.3,.08),indexing='ij');p=np.stack([x,y,z],-1).reshape(-1,3)
 scores=[];colors=[]
 for i in [64,65,66,68,69,70,62,60]:
  im,m,col,dil=mask(i);uv=proj(cc.C[i],p).round().astype(int);u=np.clip(uv[:,0],0,1079);v=np.clip(uv[:,1],0,719)
  scores.append(dil[v,u]);colors.append(im[v,u])
  viz=im.copy(); viz[col>0]=(np.array([255,170,0])*.6+viz[col>0]*.4).astype('uint8')
  cv2.imwrite(str(cc.O/f'crown-mask-{i}-private.jpg'),viz[:,:,::-1])
 sc=np.array(scores);co=np.array(colors)
 sel=(sc[:3].sum(0)>=2)&(sc[3:6].sum(0)>=2)
 # restrict disconnected evidence to plausible central radius and connected supported voxels
 d=np.linalg.norm(p[:,[0,2]]-[191.08,547.94],axis=1)
 sel&=d<2.25
 print('selected',sel.sum(),p[sel].min(0),p[sel].max(0),'holdout projection scores',sc[6:,sel].mean(1))
 np.savez_compressed(cc.O/'crown-samples-private.npz',P=p[sel],scores=sc[:,sel],colors=co[:,sel])
 report={'trainingCameras':[64,65,66,68,69,70],'independentRefinedCameras':[62,60],'voxelPitchM':.08,'supportRule':'≥2 color-silhouette cameras from each of views64–66 and 68–70; bounded radius 2.25m around measured trunk. Manual polygon, olive channel thresholds and 3px dilation; not direct depth.','samples':int(sel.sum()),'boundMinXYZ':p[sel].min(0).tolist(),'boundMaxXYZ':p[sel].max(0).tolist(),'independentSupportFraction':sc[6:,sel].mean(1).tolist()}
 (cc.O/'crown-fit-public.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':data()
