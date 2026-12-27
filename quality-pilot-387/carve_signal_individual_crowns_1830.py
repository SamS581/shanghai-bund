"""Instance-specific silhouette constraints from 4 training photos.
Approximate hand outlines identify the two distinct rooted crowns, allowing occluded margin.
They are not measured surfaces: prune only strongly inconsistent inferred cells.
"""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFilter
import numpy as np,json
from scipy.ndimage import distance_transform_edt
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-tree-fine-evidence-1814';T=J/'signal-tree-instance-training-1826';O=J/'signal-tree-fine-evidence-1830';O.mkdir(exist_ok=True)
# Hand annotation of individual trees on four training images, not reserve images.
outlines={
73:{
'A':[(280,155),(303,163),(318,187),(330,157),(350,151),(377,172),(387,202),(385,241),(396,272),(383,313),(371,351),(360,388),(320,389),(300,364),(280,337),(264,306),(272,263),(271,222)],
'B':[(409,164),(435,149),(464,153),(486,161),(506,160),(536,166),(565,160),(580,190),(580,228),(573,275),(568,320),(550,352),(527,389),(468,400),(430,393),(404,367),(390,335),(384,302),(396,251),(400,208)]},
75:{
'A':[(250,126),(275,117),(302,139),(308,174),(323,133),(352,117),(377,136),(389,173),(385,204),(405,223),(410,280),(389,330),(367,375),(340,403),(293,403),(280,372),(250,349),(229,318),(202,288),(218,242),(243,218),(247,178)],
'B':[(428,145),(457,128),(485,143),(504,164),(501,212),(529,177),(561,173),(593,148),(609,176),(600,218),(586,260),(562,302),(549,348),(533,392),(496,409),(446,402),(419,369),(412,331),(410,278),(411,225)]},
76:{
'A':[(238,122),(269,145),(281,190),(298,139),(335,116),(355,133),(370,166),(382,211),(409,236),(406,274),(385,311),(359,359),(351,394),(303,401),(274,373),(256,341),(230,314),(207,285),(213,245),(236,216)],
'B':[(407,138),(436,141),(460,154),(487,153),(507,183),(520,204),(556,175),(588,173),(610,200),(592,228),(565,264),(563,318),(544,361),(517,399),(481,407),(438,394),(409,369),(395,325),(393,264),(407,218)]},
77:{
'A':[(249,109),(279,100),(290,126),(309,153),(315,125),(342,113),(368,134),(382,176),(381,210),(385,251),(375,286),(360,331),(345,382),(340,405),(287,400),(256,368),(239,331),(223,299),(220,260),(225,215),(237,183)],
'B':[(434,146),(466,143),(490,163),(514,193),(519,232),(544,192),(563,171),(579,197),(584,228),(576,273),(559,314),(531,354),(508,393),(466,406),(433,394),(408,370),(396,337),(384,300),(387,242),(406,210)]}}
cams={r['row']:r for r in json.load(open(T/'crown-training-cameras-public.json'))['views']};mont=Image.new('RGB',(1600,1300),'#222222')
masks={}
for k,(row,polys) in enumerate(outlines.items()):
 q=cams[row];im=Image.open(T/f'{row}-source-private.jpg');dr=ImageDraw.Draw(im)
 for n,poly in polys.items():
  m=Image.new('L',(q['W'],q['H']));ImageDraw.Draw(m).polygon(poly,fill=1);a=np.asarray(m)>0;dist=distance_transform_edt(~a);masks[(row,n)]=dist
  dr.line(poly+[poly[0]],width=3,fill='#ff962c'if n=='A'else '#00e1ff')
 dr.text((10,10),str(row),fill='white');mont.paste(im,(k%2*800,k//2*650))
mont.save(O/'training-instance-outline-review-private.jpg',quality=92)
records=[]
for n in 'AB':
 s=np.load(A/f'tree-{n}-fine-private.npz');P=s['P'];ds=s['distanceMeasured'];inside=[];margin=[]
 for row in outlines:
  q=cams[row];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=P-C;z=v@f;xy=np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1);xy=np.rint(xy).astype(int);ok=(z>0)&(xy[:,0]>=0)&(xy[:,0]<q['W'])&(xy[:,1]>=0)&(xy[:,1]<q['H']);d=np.full(len(P),1000.);d[ok]=masks[(row,n)][xy[ok,1],xy[ok,0]];inside.append(d<=6);margin.append(d<=13)
 inside=np.array(inside).sum(0);margin=np.array(margin).sum(0)
 old=s['keep'];keep=old&((inside>=3)|((ds<.32)&(margin>=2))|((margin==4)&(inside>=2)))
 record={k:s[k]for k in s.files};record['keep']=keep;np.savez_compressed(O/f'tree-{n}-fine-private.npz',**record)
 records.append({'name':n,'priorKept':int(old.sum()),'keptAfterIndividualSilhouettes':int(keep.sum()),'nearMeasuredKept':int((keep&(ds<.29)).sum()),'removedInferred':int((old&~keep).sum()),'newBoundsXYZ':[P[keep].min(0).tolist(),P[keep].max(0).tolist()]})
(O/'instance-crown-public.json').write_text(json.dumps({'trainingRows':list(outlines),'limits':'Approximate hand silhouettes in four training photos, intersections allow margin and measured support. Occlusions and pose uncertainty remain; these are inferred individual volumes rather than surveyed crown surfaces.','outlines':outlines,'records':records},indent=2));print(records)
