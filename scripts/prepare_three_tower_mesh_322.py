"""Create upper structural surfaces from calibrated approximate tower
proxies. Restrict vertical extent so low structures are never invented
behind other buildings. Real source projection/occlusion validation follows."""
import json,numpy as np
from pathlib import Path
from landmark_depth_proxies import mesh
P,F=mesh();axes=np.array([[1446.49533333,462.26766667],[1607.05285714,347.28857143],[1453.86185185,271.00222222]])
dist=np.linalg.norm(P[:,None,[0,2]]-axes[None,:,:],axis=2);groups=np.argmin(dist,axis=1);use=dist.min(1)<110
m=json.load(open('three-towers-320/triangulated.json'));allP=[];allF=[];G=[];report=[]
for i,(key,H,bottom) in enumerate([('ShanghaiRoof',632,310),('SWFCroof',492,260),('JinMaoTip',420.5,300)]):
 target=np.array(m[key]['worldM']);sel=use&(groups==i);V=P.copy();V[np.ix_(sel,[0,2])]+=target[[0,2]]-axes[i];V[sel,1]*=target[1]/H;tr=F[sel[F].all(1)];start=len(allP);count=0
 for ix in tr:
  # Sutherland-Hodgman clip to minimum height.
  poly=V[ix];poly2=[]
  for a,b in zip(poly,np.roll(poly,-1,axis=0)):
   ina=a[1]>=bottom;inb=b[1]>=bottom
   if ina:poly2.append(a)
   if ina!=inb:poly2.append(a+(b-a)*(bottom-a[1])/(b[1]-a[1]))
  if len(poly2)<3:continue
  for j in range(1,len(poly2)-1):
   a,b,c=np.array([poly2[0],poly2[j],poly2[j+1]])
   k=max(1,int(np.ceil(max(np.linalg.norm(a-b),np.linalg.norm(b-c),np.linalg.norm(c-a))/2.5)))
   idx={}
   for u in range(k+1):
    for v in range(k+1-u):idx[u,v]=len(allP);allP.append(a+(b-a)*u/k+(c-a)*v/k);G.append(i)
   for u in range(k):
    for v in range(k-u):
     allF.append([idx[u,v],idx[u+1,v],idx[u,v+1]]);count+=1
     if v<k-u-1:allF.append([idx[u+1,v],idx[u+1,v+1],idx[u,v+1]]);count+=1
 report.append({'tower':key,'minHeightM':bottom,'vertices':len(allP)-start,'triangles':count,'calibratedRoofHeightM':float(target[1]),'limits':'Upper inferred parametric structure only, no hidden lower base or source texture yet.'})
out=Path('three-tower-upper-322');out.mkdir(exist_ok=True);np.savez_compressed(out/'geometry.npz',vertices=np.asarray(allP,'f4'),triangles=np.asarray(allF,'u4'),group=np.asarray(G,'i2'));(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
