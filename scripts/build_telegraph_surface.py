"""Build a sparse, actual capture-based facade patch from four-view SfM.
This is a filtered 2.5D Delaunay surface (not dense MVS / Gaussian splatting).
The photo texture comes from registered frame 02; do not fill unobserved gaps.
"""
import sys,json,math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFilter
import numpy as np,pycolmap as c
from scipy.spatial import Delaunay
r=c.Reconstruction(sys.argv[1]);source=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
stats=json.loads((out/'telegraph-alignment.json').read_text());t=stats['transform'];S=float(t['scale'])
B=np.asarray(t['basis_sfm']);C=np.asarray(t['world_basis']);center=np.asarray(t['world_center']);shift=np.asarray(t['local_shift'])
p=list(r.points3D.values());xyz=np.asarray([a.xyz for a in p]);local=(xyz-np.asarray(t['origin_sfm']))@B*S-shift
world=local@C.T+center
im=next(a for a in r.images.values() if a.name=='02.jpg');cam=r.cameras[im.camera_id];pose=im.cam_from_world()
xcam=xyz@pose.rotation.matrix().T+pose.translation
pixels=cam.img_from_cam(xcam)
# Source photo mask manually conservatively traced on a 1200x900 preview.
photo=Image.open(source/'02.jpg').convert('RGB');w,h=photo.size;mask=Image.new('L',(w,h),0);draw=ImageDraw.Draw(mask)
def poly(points,value):draw.polygon([(round(x*w/1200),round(y*h/900)) for x,y in points],fill=value)
poly([(222,246),(267,202),(299,186),(404,185),(429,223),(552,221),(587,214),(624,220),(763,221),(789,184),(908,183),(943,219),(960,245),(984,468),(997,488),(1007,714),(172,716),(184,494),(197,480)],255)
# Static foreground light pole, glare around its top; lower cars/people excluded.
poly([(440,349),(481,349),(488,447),(480,716),(441,716),(442,443)],0)
poly([(164,703),(1013,703),(1013,755),(164,755)],0)
mask=mask.filter(ImageFilter.GaussianBlur(2));photo.putalpha(mask);photo.thumbnail((1600,1600));photo.save('public/photos/telegraph-capture-night.webp','WEBP',quality=86,method=6)
alpha=np.array(mask)
pix=np.round(pixels).astype(int)
good=(abs(local[:,0])<=stats['mapped_width_m']/2+.5)&(local[:,1]>0.8)&(local[:,1]<25)&(abs(local[:,2])<=2)&(xcam[:,2]>0)&(pix[:,0]>=0)&(pix[:,0]<w)&(pix[:,1]>=0)&(pix[:,1]<h)
good &= np.array([a.track.length()>=3 for a in p])
good &= alpha[np.clip(pix[:,1],0,h-1),np.clip(pix[:,0],0,w-1)]>180
inds=np.flatnonzero(good)
# Keep one point per 9 cm planar cell, favour longer tracks and lower residuals.
cells={}
for i in inds:
 key=tuple(np.floor(local[i,:2]/.09).astype(int))
 score=(p[i].track.length(),-p[i].error,local[i,2])
 if key not in cells or score>cells[key][0]:cells[key]=(score,i)
selected=np.array([v[1] for v in cells.values()]);q=local[selected];v=world[selected];uv=pixels[selected]/np.array([w,h]);uv[:,1]=1-uv[:,1]
tri=Delaunay(q[:,:2]).simplices
keep=[]
for f in tri:
 a,b,d=q[f]
 lengths=[np.linalg.norm(a-b),np.linalg.norm(a-d),np.linalg.norm(b-d)]
 if max(lengths)>1.15 or np.ptp(q[f,2])>.70:continue
 cross=(b[0]-a[0])*(d[1]-a[1])-(b[1]-a[1])*(d[0]-a[0])
 if abs(cross)<.0008:continue
 # east-facing normal: local basis right x up -> normal.
 if cross<0:f=f[[0,2,1]]
 keep.append(f.tolist())
faces=np.array(keep,int)
area=float(sum(np.linalg.norm(np.cross(v[f[1]]-v[f[0]],v[f[2]]-v[f[0]]))*.5 for f in faces))
mesh={'source':'Chainwit., 2024 telegraph building photos 01–04, CC BY 4.0','alignment':'Approximate map width and photo-anchor registration; not surveyed','positions':np.round(v,3).ravel().tolist(),'uv':np.round(uv,6).ravel().tolist(),'indices':faces.ravel().tolist(),'stats':{'selected_vertices':len(v),'triangles':len(faces),'surface_area_m2':round(area,2),'triangulation_max_edge_m':1.15,'max_depth_span_m':.70}}
(out/'telegraph-capture-surface.json').write_text(json.dumps(mesh,separators=(',',':'))+'\n')
print(json.dumps(mesh['stats'],indent=2))
