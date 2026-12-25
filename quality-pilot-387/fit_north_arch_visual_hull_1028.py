"""Training-only multi-view silhouette volume of the north city arched crown.
Use seven manually bounded source roof silhouettes and mapped tower vicinity.
A visual hull is a conservative outer volume; unseen backside inferred."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import label,binary_opening,binary_closing
p=Path(__file__).resolve().parent/'north-context-1016';Q={q['name']:q for q in json.load(open(p/'views-1016-private.json'))}
# Conservative shape outline of crown only; exclude flat side of taller
# adjacent tower and lower building walls. Source roof base is not a survey.
polys={
'train--189':[(35,193),(38,178),(49,161),(63,148),(78,136),(95,127),(108,121),(117,125),(129,136),(140,155),(147,177),(152,192)],
'train--142':[(44,207),(46,188),(58,174),(71,158),(90,150),(109,143),(117,146),(129,158),(140,177),(150,199),(151,207)],
'train--91':[(58,221),(62,204),(74,189),(92,176),(110,167),(126,163),(139,168),(149,184),(155,205),(160,221)],
'train--21':[(67,239),(74,223),(85,209),(101,197),(121,187),(128,188),(139,199),(148,216),(158,233),(160,239)],
'train-59':[(90,254),(93,240),(103,224),(120,213),(140,202),(146,201),(156,212),(164,231),(171,251),(171,254)],
'train-150':[(112,267),(117,253),(130,238),(145,222),(161,214),(169,216),(180,232),(185,253),(191,267)],
'train-250':[(135,271),(138,258),(148,243),(163,230),(173,226),(181,229),(191,245),(198,261),(203,271)]}
xs=np.arange(60,151,.8);ys=np.arange(86,145,.8);zs=np.arange(-820,-670,.8);Y,Z,X=np.meshgrid(ys,zs,xs,indexing='ij');P=np.stack([X,Y,Z],-1);votes=np.zeros(P.shape[:-1],'u1')
# Silhouette masks dilated by 1 pixel for approximate manual outline.
masks={}
for k,poly in polys.items():
 q=Q[k];assert q['role']=='train';h,w=q['shape'];m=Image.new('L',(w,h));ImageDraw.Draw(m).polygon(poly,fill=255);M=np.array(m)>0;masks[k]=M
 V=(P-np.array(q['C']))@np.array(q['R']).T;pos=V[...,2]>0;u=np.rint(V[...,0]/np.maximum(V[...,2],.01)*q['F']+w/2-.5).astype(int);v=np.rint(V[...,1]/np.maximum(V[...,2],.01)*q['F']+h/2-.5).astype(int);good=pos&(u>=0)&(u<w)&(v>=0)&(v<h);u=np.clip(u,0,w-1);v=np.clip(v,0,h-1);votes+=good&M[v,u]
# Use strict full-view support and largest coherent component. Also report
# the six-view volume to quantify uncertainty rather than force a shape.
raw=votes==len(polys);cc,n=label(raw);count=np.bincount(cc.ravel());count[0]=0;keep=cc==count.argmax() if n else raw
# Remove isolated tendrils but do not expand the hull outside all silhouettes.
bounds=lambda q:[P[q].min(0).tolist(),P[q].max(0).tolist()] if q.any() else None
out={'trainingViews':len(polys),'strictVoxels':int(keep.sum()),'strictBoundsM':bounds(keep),'sixViewVoxels':int((votes>=6).sum()),'sixViewBoundsM':bounds(votes>=6),'voxelStepM':.8,'trainingPolygons':polys,'limits':'Fixed manually segmented source crown visual hull only, all rays training. Hidden backside shape ambiguous, estimated voxel scale. No claim of confirmed map identity or exact roof.'};(p/'arch-hull-1028-public.json').write_text(json.dumps(out,indent=2));print(out)
np.savez_compressed(p/'arch-hull-1028-private.npz',xyz=P[keep],support=votes[keep],sixViewXYZ=P[votes>=6]);grid=Image.new('RGB',(1800,640*4));ft=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17)
for i,k in enumerate(polys):
 im=Image.open(p/(k+'-private.png')).convert('RGB');d=ImageDraw.Draw(im);pts=P[keep];q=Q[k];v=(pts-q['C'])@np.array(q['R']).T;uv=v[:,:2]/v[:,2:]*q['F']+np.array(q['shape'][::-1])/2;d.line(polys[k]+[polys[k][0]],fill='yellow',width=2)
 if len(pts):
  for j in range(0,len(pts),max(1,len(pts)//1800)):
   x,y=uv[j];d.point((x,y),fill='cyan')
 d.text((5,5),k+' yellow source contour / cyan strict shared hull',fill='white',font=ft,stroke_width=2,stroke_fill='black');grid.paste(im,(i%2*900,i//2*640))
grid.save(p/'arch-hull-1028-proof-private.jpg',quality=91)
