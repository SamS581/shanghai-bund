import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,median_filter,gaussian_filter
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import binary_closing,binary_erosion,label
D=Path(__file__).resolve().parent;J=D.parent
P=J/'signal-tower-daylight-candidate-1709/geometry-recovery-private'
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
def unit(a):return a/np.linalg.norm(a)
def basis(c):
 f=unit(np.array([153.,16.,500.])-c);r=unit(np.cross(f,[0,1.,0]));u=np.cross(r,f);return f,r,u
def project(c,q,W=750,H=550,F=430):
 f,r,u=basis(c);p=np.asarray(q)-c;return np.stack([W/2-.5+F*p@r/(p@f),H/2-.5-F*p@u/(p@f)],-1)
def ray(c,p):
 f,r,u=basis(c);x,y=p;return unit(f+(x-374.5)/430*r+(274.5-y)/430*u)
def tri(o):
 A=np.zeros((3,3));b=np.zeros(3)
 for i,p in o.items():
  r=ray(C[i],p);M=np.eye(3)-np.outer(r,r);A+=M;b+=M@C[i]
 return np.linalg.solve(A,b)
# Manually trace only the continuous dark canopy above saplings, lights, and road activity.
# All reserve masks measured independently and not consulted by training fitting.
poly={
55:[[601,382],[612,378],[622,381],[633,370],[645,366],[654,363],[664,367],[676,364],[687,363],[695,368],[705,362],[719,367],[731,362],[740,370],[749,377],[749,420],[735,427],[720,430],[709,431],[694,427],[680,430],[667,426],[651,429],[636,420],[625,415],[614,405],[605,397]],
58:[[530,380],[536,371],[543,372],[550,364],[558,362],[568,358],[579,352],[590,355],[600,352],[610,357],[622,353],[635,357],[646,360],[659,366],[669,374],[680,376],[690,370],[702,369],[716,368],[727,373],[740,377],[749,383],[749,402],[735,403],[720,407],[706,406],[689,407],[677,402],[663,406],[650,404],[635,405],[622,406],[610,402],[595,405],[582,403],[568,405],[552,400],[540,394]],
62:[[463,354],[476,348],[485,344],[495,340],[505,339],[515,341],[523,337],[534,340],[546,341],[557,347],[568,350],[576,352],[587,350],[598,352],[608,353],[620,359],[631,369],[635,376],[628,381],[615,382],[604,379],[592,382],[579,381],[565,381],[553,378],[541,380],[529,378],[515,383],[503,381],[490,377],[479,375],[469,369]],
65:[[420,345],[430,339],[441,335],[452,331],[464,332],[477,332],[489,337],[500,344],[507,345],[518,342],[529,345],[538,347],[548,354],[552,362],[545,368],[532,367],[519,370],[508,368],[496,370],[485,371],[473,368],[462,367],[449,368],[438,364],[426,359]],
68:[[404,335],[412,329],[422,322],[432,320],[442,320],[453,322],[465,326],[476,332],[485,337],[494,335],[504,333],[515,339],[523,345],[526,352],[518,357],[506,357],[493,357],[480,356],[468,358],[456,356],[442,356],[428,355],[418,350],[410,346]],
69:[[402,333],[410,326],[423,319],[432,315],[443,317],[454,318],[465,322],[475,328],[484,334],[494,332],[505,330],[515,338],[524,345],[525,350],[518,354],[506,354],[494,355],[482,355],[470,354],[457,353],[446,355],[433,353],[420,351],[411,345]],
}
rp=[[535,414],[545,407],[556,413],[568,400],[580,395],[592,399],[604,395],[615,399],[628,395],[640,402],[651,408],[663,410],[674,415],[685,417],[696,412],[708,409],[720,415],[730,419],[742,425],[753,434],[755,440],[747,446],[733,445],[718,448],[705,446],[690,444],[675,445],[660,447],[645,445],[629,443],[613,447],[597,444],[581,444],[566,439],[553,435],[541,428]]
train=[55,58,62,65,68]
ims={};masks={};gray={}
for i in train+[69]:
 im=np.asarray(Image.open(P/f'capture-{i}-private.jpg').convert('RGB'));ims[i]=im
 mk=Image.new('L',(im.shape[1],im.shape[0]));ImageDraw.Draw(mk).polygon([tuple(q)for q in poly[i]],fill=255);m=np.asarray(mk)>0
 R,G,B=im.transpose(2,0,1).astype(float)
 dark=(G<105)&(R<90)&(B<85)&(G>=B*.84)&(G>=R*.87)
 m=m&dark;m=binary_closing(m,iterations=1)&m
 masks[i]=m
 yy,xx=np.indices(m.shape)
 grid=((xx%50>=48)|(xx%50<=2)|(yy%50>=48)|(yy%50<=2))
 g=im@np.array([.30,.59,.11]);g[grid]=median_filter(g,size=7)[grid]
 gray[i]=g
 Image.fromarray(m.astype(np.uint8)*255).save(D/f'crown-mask-{i}-private.png')
print('mask areas',[(i,int(masks[i].sum()))for i in masks])
# Epipolar multi-view plane sweep. Patch matching on 7x7 source neighborhoods scaled by camera-forward depth ratio.
# Only accept points with agreement of at least two different target baselines and isolated NCC peak.
off=np.array([(x,y)for y in range(-3,4)for x in range(-3,4)],float)
def ncc(a,b):
 a=a-a.mean(-1,keepdims=True);b=b-b.mean(-1,keepdims=True)
 return np.sum(a*b,axis=-1)/(np.sqrt(np.sum(a*a,axis=-1)*np.sum(b*b,axis=-1))+1e-8)
def pch(i,xy,scale=1):
 q=np.asarray(xy)[...,None,:]+off*np.asarray(scale)[...,None,None]
 return map_coordinates(gray[i],[q[...,1],q[...,0]],order=1,mode='nearest')
tracks=[]
for i in [55,58,62,65]:
 yy,xx=np.where(binary_erosion(masks[i],iterations=3));pick=(xx%3==0)&(yy%3==0);xx=xx[pick];yy=yy[pick]
 others=[j for j in train if abs(j-i)>=3]
 for x,y in zip(xx,yy):
  if min(x%50,50-x%50,y%50,50-y%50)<4:continue
  ref=pch(i,[x,y])
  if np.std(ref)<5:continue
  rr=ray(C[i],[x,y]);dist=np.arange(25,180,.65);Q=C[i]+dist[:,None]*rr
  keep=(Q[:,0]>65)&(Q[:,0]<155)&(Q[:,1]>-1)&(Q[:,1]<19)&(Q[:,2]>365)&(Q[:,2]<470)
  Q=Q[keep];dist=dist[keep]
  if len(Q)<15:continue
  f0=basis(C[i])[0];dd0=(Q-C[i])@f0
  vals=[];uvs=[]
  for j in others:
   uv=project(C[j],Q);ij=np.rint(uv).astype(int);valid=(ij[:,0]>=4)&(ij[:,0]<746)&(ij[:,1]>=4)&(ij[:,1]<546);k=np.flatnonzero(valid);valid[k]&=masks[j][ij[k,1],ij[k,0]]
   dd=(Q-C[j])@basis(C[j])[0];scale=np.clip(dd0/dd,.35,2.8)
   score=ncc(ref,pch(j,uv,scale));score[~valid]=-1;vals.append(score);uvs.append(uv)
  a=np.array(vals)
  if len(a)<2:continue
  sorted_a=np.sort(a,axis=0);s=sorted_a[-2:].mean(0);best=int(np.argmax(s));peak=s[best];secondary=np.max(s[np.abs(dist-dist[best])>4]) if np.any(np.abs(dist-dist[best])>4)else -1
  if peak<.78 or peak-secondary<.055 or sorted_a[-2,best]<.70:continue
  # Require two other baselines' independently selected depth peaks within 3m
  sel=[]
  for k,j in enumerate(others):
   q=int(np.argmax(a[k]))
   if a[k,best]>.70 and abs(dist[q]-dist[best])<3:sel.append(k)
  if len(sel)<2:continue
  tracks.append((Q[best],i,[others[k]for k in sel],float(peak),float(peak-secondary),[x,y]))
 print('after ref',i,'tracks',len(tracks),flush=True)
np.savez_compressed(D/'canopy-depth-patch-support-private.npz',P=np.array([t[0]for t in tracks]),ref=np.array([t[1]for t in tracks]),score=np.array([t[3]for t in tracks]),margin=np.array([t[4]for t in tracks]))
print('tracks total',len(tracks))
