from pathlib import Path
import sys,json,numpy as np,cv2
from PIL import Image
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O.parent/'signal-plaza-paving-bands-candidate'))
from sweep_surface import *
O=Path(__file__).resolve().parent
cv2.setNumThreads(1)
tar=json.load(open(O/'target-cameras-private.json'));targets=tar['targets'];F=tar['F'];R0=json.load(open(O/'tree-anchor-fits-public.json'))
# Individually annotated polygon masks enclosing only the targeted crown's observable leaf region. Bare upper twigs on B/D excluded from color fit.
# Split training views by their actual positions across the path, not random views.
P={
'B':{61:[[495,265],[555,262],[582,288],[604,326],[594,383],[565,412],[520,429],[480,391],[469,345],[490,310]],
62:[[473,265],[528,258],[582,290],[604,341],[585,388],[557,421],[517,429],[479,402],[464,355],[477,311]],
64:[[496,205],[543,206],[570,247],[615,277],[613,338],[599,405],[560,451],[514,445],[466,413],[459,364],[481,315],[478,267]],
65:[[498,198],[548,200],[583,237],[614,276],[601,326],[601,382],[566,437],[512,443],[465,414],[464,360],[481,315],[482,258]],
66:[[485,210],[537,215],[568,260],[595,299],[583,353],[591,384],[552,431],[508,435],[463,410],[473,360],[470,298]],
68:[[516,250],[554,252],[578,283],[586,319],[576,378],[555,428],[514,432],[477,405],[483,353],[497,300]]},
'C':{60:[[501,170],[554,167],[583,200],[601,244],[593,298],[580,352],[571,407],[521,429],[474,407],[458,361],[470,309],[469,244]],
62:[[485,145],[548,150],[578,197],[599,245],[580,310],[581,370],[561,425],[509,437],[466,405],[450,357],[461,305],[459,236]],
63:[[511,135],[560,142],[587,186],[608,234],[600,289],[590,350],[571,433],[518,445],[481,413],[470,367],[478,315],[485,249]],
64:[[510,143],[566,137],[607,184],[624,242],[602,299],[595,338],[579,419],[540,448],[494,434],[462,390],[472,330],[482,273],[488,218]],
65:[[507,155],[558,144],[588,185],[612,227],[605,278],[588,330],[576,421],[526,443],[481,424],[465,373],[475,325],[481,252],[493,208]],
66:[[485,169],[541,154],[568,191],[597,235],[596,290],[581,342],[564,421],[517,437],[476,422],[460,378],[467,330],[472,271],[481,218]]},
'D':{57:[[489,185],[535,190],[555,222],[567,275],[562,334],[542,405],[509,423],[462,409],[448,365],[456,316],[456,262]],
59:[[473,187],[520,203],[553,232],[563,279],[552,332],[536,408],[499,428],[455,410],[443,356],[452,302],[455,245]],
61:[[477,182],[520,191],[561,219],[592,260],[579,316],[565,378],[550,437],[507,443],[469,413],[461,363],[465,310],[466,244]],
62:[[501,219],[552,213],[597,245],[619,291],[606,339],[585,396],[559,441],[515,447],[471,419],[467,365],[479,307],[486,259]],
63:[[522,219],[566,216],[609,251],[625,293],[615,335],[591,394],[561,440],[514,439],[483,412],[477,368],[484,315],[499,267]],
65:[[532,212],[575,202],[618,241],[633,280],[622,324],[606,377],[575,425],[528,438],[492,404],[484,359],[499,308],[507,251]]},
'E':{55:[[497,164],[542,160],[568,203],[581,244],[573,305],[555,377],[535,415],[488,426],[454,393],[448,346],[459,295],[469,242],[482,197]],
57:[[498,145],[545,151],[576,193],[596,244],[586,307],[566,373],[543,420],[496,432],[463,403],[451,358],[460,307],[472,240],[480,192]],
59:[[508,158],[551,156],[578,203],[596,256],[589,310],[569,377],[541,423],[497,429],[468,405],[451,363],[462,303],[474,248],[486,198]],
60:[[517,168],[558,166],[587,207],[609,249],[598,311],[578,367],[546,429],[497,436],[465,412],[458,363],[468,310],[481,257],[494,213]],
61:[[520,175],[563,177],[596,214],[617,266],[603,314],[581,374],[557,423],[510,431],[477,405],[466,361],[480,307],[493,253],[507,209]],
63:[[527,195],[577,190],[609,229],[636,272],[620,330],[597,385],[563,426],[516,433],[484,409],[472,363],[484,311],[500,259],[512,223]]},
'F':{54:[[455,237],[489,229],[527,246],[555,285],[551,338],[534,392],[505,428],[464,428],[436,404],[421,358],[433,303]],
55:[[459,233],[506,237],[543,265],[562,307],[548,357],[527,415],[486,431],[445,409],[431,360],[439,313]],
57:[[470,232],[513,242],[548,275],[569,312],[552,362],[532,420],[489,431],[451,414],[441,367],[446,311]],
59:[[475,246],[519,243],[550,277],[570,323],[554,365],[534,422],[492,430],[455,409],[450,361],[454,314]],
60:[[486,254],[531,247],[563,281],[588,323],[566,371],[545,419],[501,433],[465,413],[456,371],[462,322]],
63:[[498,255],[542,253],[578,281],[597,326],[578,373],[554,414],[518,425],[478,412],[464,369],[477,319]]}
}
# Crown upper limits from visible silhouette, lower leaves just at tie. Physical branch tips for sparse B can extend above leaf hull.
radius={'B':2.0,'C':2.0,'D':1.85,'E':1.9,'F':1.55}
upper={'B':1.9,'C':2.0,'D':1.9,'E':2.15,'F':.9}
def proj(k,i,q):return projection(C[i],q,np.array(targets[k]),F)
result={}
def mask(k,i):
 im=np.array(Image.open(O/f'{k}-{i}-source-private.jpg'))
 r,g,b=im.astype(float).transpose(2,0,1)
 poly=np.zeros(im.shape[:2],np.uint8);cv2.fillPoly(poly,[np.int32(P[k][i])],1)
 if k=='E':m=(g-b>9)&(r-b>0)&(g>=.83*r)&(r<1.60*g)&(g<1.85*r)&(g>34)&(r<205)
 else:m=(r-b>11)&(g-b>9)&(r<1.75*g)&(g<1.45*r)&(g>33)&(r<210)
 c=(poly*m).astype(np.uint8);c=cv2.morphologyEx(c,cv2.MORPH_OPEN,np.ones((2,2),np.uint8));dil=cv2.dilate(c,np.ones((7,7),np.uint8))
 viz=im.copy();viz[c>0]=np.uint8(.45*im[c>0]+.55*np.array([250,170,10]))
 Image.fromarray(viz).save(O/f'{k}-{i}-mask-private.jpg',quality=90)
 return im,c,dil
for k,dct in P.items():
 root=np.array(R0[k]['freeRootXYZ']);tie=np.array(R0[k]['tieXYZ']);r=radius[k];y0=tie[1]-.3
 lo=np.array([root[0]-r,y0,root[2]-r]);hi=np.array([root[0]+r,upper[k],root[2]+r]);x,y,z=np.meshgrid(*(np.arange(a,b,.10)for a,b in zip(lo,hi)),indexing='ij');q=np.stack([x,y,z],-1).reshape(-1,3)
 # leave selected views in source groups; exact camera pose footprint makes each leaf envelope distinct.
 ids=list(dct);SS=[];CC=[]
 for i in ids:
  im,c,dm=mask(k,i);uv=np.rint(proj(k,i,q)).astype(int);xx=np.clip(uv[:,0],0,W-1);yy=np.clip(uv[:,1],0,H-1);SS.append(dm[yy,xx]);CC.append(im[yy,xx])
 scores=np.array(SS);colors=np.array(CC)
 radial=np.linalg.norm(q[:,[0,2]]-root[[0,2]],axis=1)
 sel=(scores[:3].sum(0)>=2)&(scores[3:].sum(0)>=2)&(scores.sum(0)>=5)&(radial<=r)
 # Tree B intentionally sparse: source bare crown above lower leaves, do not fill it with rear-tree foliage.
 if k=='B':sel&=(q[:,1]<=.6)
 if sel.sum()<100:
  print('rejected low volume',k,int(sel.sum()),flush=True);continue
 points=q[sel];co=colors[:,sel];sc=scores[:,sel]
 np.savez_compressed(O/f'{k}-crown-support-private.npz',P=points,colors=co,scores=sc)
 r0={'trainingIds':ids,'supportRule':'manual source crop polygon + olive/green color, 3px mask dilation, ≥2 of each position group and ≥5 of six','supportedVoxelCount':int(sel.sum()),'volumePitchM':.1,'minXYZ':points.min(0).tolist(),'maxXYZ':points.max(0).tolist(),'boundedHorizontalRadiusM':r,'note':'Color/silhouette occupancy, not surveyed leaves; B upper sparse/bare branches excluded from leaf support.'};result[k]=r0;print(k,r0,flush=True)
(O/'crown-fit-public.json').write_text(json.dumps(result,indent=2))
(O/'crown-polygons-private.json').write_text(json.dumps(P,indent=2))
