"""Source-fitted raised terrace and rail/floor candidates. No photo pixels embedded.
Projection and point-fit diagnostics are reproducible from existing camera/map network.
"""
from pathlib import Path
import numpy as np,json,xml.etree.ElementTree as ET
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent;J=D.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));f=np.array(cfg['targetXYZ'])-cfg['actualWalkingHeightCameraXYZ'];f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
def proj(P,i):
 d=P-C[i];return np.column_stack([449.5+600*d@r/(d@f),449.5-600*d@u/(d@f)]),d@f
O=json.load(open(J/'journey-map-plan-1493-public.json'))['originWGS84'];scale=np.array([O['metersPerDegLon'],-O['metersPerDegLat']]);origin=np.array([O['lon'],O['lat']]);R=ET.parse(J/'map/journey-corridor.osm').getroot();N={n.get('id'):(np.array([float(n.get('lon')),float(n.get('lat'))])-origin)*scale for n in R.findall('node')};way=R.find("way[@id='160033684']");bank=np.array([N[n.get('ref')]for n in way.findall('nd')])

from scipy.optimize import least_squares
# actual cropped pixel coordinates measured in 900x900 projection.
south_top={65:[[650,663],[710,661],[745,660],[800,658],[830,658],[860,657]],66:[[475,675],[500,674],[525,673],[550,673],[575,672],[600,671],[650,669],[675,669],[700,668],[725,666],[750,666],[775,665],[800,664]],67:[[40,724],[70,723],[100,722],[130,722],[160,720],[200,718],[260,716],[290,715],[320,714],[350,712],[380,711],[400,710]],68:[[15,760],[35,759],[60,758],[85,756],[110,755],[135,754],[160,753],[185,752],[210,750],[235,749],[250,748]]}
south_low={65:[[650,690],[710,687],[800,684],[830,683],[860,682]],66:[[475,704],[500,704],[550,703],[575,702],[600,701],[650,698],[675,698],[700,697],[725,696],[750,695],[775,694],[800,693]],67:[[40,758],[70,756],[100,755],[130,754],[160,753],[200,751],[260,749],[290,747],[320,746],[350,745],[380,744],[400,743]],68:[[15,795],[35,794],[60,792],[85,791],[110,790],[135,789],[160,788],[185,786],[210,784],[235,783],[250,782]]}
south_foot={65:[[650,708],[710,705],[800,702],[830,701],[860,700]],66:[[475,729],[500,727],[550,726],[575,725],[600,724],[650,722],[675,721],[700,719],[725,717],[750,716],[775,715],[800,714]],67:[[40,780],[70,779],[100,778],[130,778],[160,776],[200,774],[260,772],[290,770],[320,768],[350,766],[380,764],[400,763]],68:[[15,815],[35,814],[60,812],[85,811],[110,810],[135,808],[160,807],[185,805],[210,804],[235,803],[250,802]]}
def fitseg(j,obs,train,reserve,inset=.15):
 a,b=bank[j:j+2];d0=b-a;L=np.linalg.norm(d0);d0/=L;n=np.array([-d0[1],d0[0]]);P0=a+n*inset
 def P(s,y,dx=0):
  xz=P0+s*d0+dx*n;return np.array([xz[0],y,xz[1]])
 def line(y,i,dx=0):
  q,_=proj(np.array([P(2,y,dx),P(13,y,dx)]),i);v=q[1]-q[0];return q[0],np.array([-v[1],v[0]])/np.linalg.norm(v)
 def err(y,i,O,dx=0):
  q,n=line(y,i,dx);return (np.array(O[i])-q)@n
 def fun(ys,ids):return np.concatenate([err(y,i,o,dx)for i in ids for y,o,dx in zip(ys,obs,[0,0,.17])])
 ys=least_squares(lambda y:fun(y,train),[-3,-3.8,-4.1],loss='soft_l1',f_scale=.8).x
 def station(x,i):
  Q=P(0,ys[0])-C[i];d=np.array([d0[0],0,d0[1]]);alpha=(x-449.5)/600;return (alpha*Q@f-Q@r)/(d@r-alpha*d@f)
 print('SEG',j, 'Y',ys,'train med/p90',np.median(abs(fun(ys,train))),np.percentile(abs(fun(ys,train)),90),'reserve',np.median(abs(fun(ys,reserve))),np.max(abs(fun(ys,reserve))))
 for i in train+reserve:print(i,'med',np.median(abs(fun(ys,[i]))),'errs',[np.round(err(y,i,o,dx),1).tolist()for y,o,dx in zip(ys,obs,[0,0,.17])], 's',min(station(x,i)for x,y in obs[0][i]),max(station(x,i)for x,y in obs[0][i]))
 return ys
fitseg(69,(south_top,south_low,south_foot),[66,67,68],[65])
fitseg(68,(south_top,south_low,south_foot),[66,67,68],[65])
# Source fit with exact bank segment and one shared horizontal cross section.
# Allow a constant nonnegative 0.0–1.0m setback; or small linear variation
# across actual observed 0–7m span. No arbitrary extrapolation.
A,B=bank[69:71];d0=B-A;L=np.linalg.norm(d0);d0/=L;n=np.array([-d0[1],d0[0]])
def P(s,y,off0,off1):
 xz=A+s*d0+(off0+(off1-off0)*s/7)*n
 return np.array([xz[0],y,xz[1]])
def line(y,i,z,dx=0):
 Q=np.array([P(0,y,z[0]+dx,z[1]+dx),P(7,y,z[0]+dx,z[1]+dx)])
 a0,b=proj(Q,i)[0];v=b-a0;return a0,np.array([-v[1],v[0]])/np.linalg.norm(v)
def fun(z,ids):
 err=[]
 for i in ids:
  for y,o,dx in zip(z[2:],(south_top,south_low,south_foot),(0,0,.17)):
   a0,n0=line(y,i,z,dx);err.extend((np.array(o[i])-a0)@n0)
 return np.array(err)
for hi in (.5,1.,2.):
 z=least_squares(lambda z:fun(z,[66,67,68]),[.15,.15,-3,-3.7,-4.1],bounds=([0,0,-6,-7,-8],[hi,hi,-.5,-1,-2]),loss='soft_l1',f_scale=.8).x
 print('setbacks',hi,z,'trainmed',np.median(abs(fun(z,[66,67,68]))),'res',np.median(abs(fun(z,[65]))),np.max(abs(fun(z,[65]))))
# Free plane source-only: fit arbitrary small line angle and offset from segment69 start.
A=bank[69];d0=bank[70]-A;d0/=np.linalg.norm(d0);theta0=np.arctan2(d0[1],d0[0])
def funfree(z,ids):
 theta,off,*ys=z;dx=np.array([np.cos(theta),np.sin(theta)]);nn=np.array([-dx[1],dx[0]]);P=A+off*nn
 E=[]
 for i in ids:
  for y,o,ds in zip(ys,(south_top,south_low,south_foot),(0,0,.17)):
   a,b=proj(np.array([[P[0]+ds*nn[0],y,P[1]+ds*nn[1]],[P[0]+7*dx[0]+ds*nn[0],y,P[1]+7*dx[1]+ds*nn[1]]]),i)[0];v=b-a;N=np.array([-v[1],v[0]])/np.linalg.norm(v);E.extend((np.array(o[i])-a)@N)
 return np.array(E)
for bound in [3,10]:
 z=least_squares(lambda z:funfree(z,[66,67,68]),[theta0,0,-3,-3.7,-4.1],bounds=([.6,-bound,-6,-7,-8],[1.5,bound,2,1,0]),loss='soft_l1',f_scale=.8).x
 print('free',bound,z,'med',np.median(abs(funfree(z,[66,67,68]))),'reserve',np.median(abs(funfree(z,[65]))),np.max(abs(funfree(z,[65]))))
z=least_squares(lambda z:funfree(z,[66,67,68]),[theta0,0,-3,-3.7,-4.1],bounds=([.6,-10,-6,-7,-8],[1.5,10,2,1,0]),loss='soft_l1',f_scale=.8).x
theta,off,*ys=z;dd=np.array([np.cos(theta),np.sin(theta)]);nn=np.array([-dd[1],dd[0]]);P0=A+off*nn
def stfree(x,i):
 Q=np.array([P0[0],ys[0],P0[1]])-C[i];d=np.array([dd[0],0,dd[1]]);al=(x-449.5)/600;return (al*Q@f-Q@r)/(d@r-al*d@f)
for i in [65,66,67,68]:print('free span',i,min(stfree(x,i)for x,y in south_top[i]),max(stfree(x,i)for x,y in south_top[i]))
print('axis',P0,dd,nn,'projected endpoints',P0+0*dd,P0+7*dd)
# mapped nearby way identities and topology
for w2 in R.findall('way'):
 tags={x.get('k'):x.get('v')for x in w2.findall('tag')};h=tags.get('highway')
 if h not in ('footway','steps','pedestrian','path','service','cycleway'):continue
 Q=np.array([N[x.get('ref')]for x in w2.findall('nd')]);dist=np.linalg.norm(Q[:,None]-np.array([P0+s*dd for s in np.linspace(-5,14,20)])[None,:,:],axis=2).min()
 if dist<10:print('near way',w2.get('id'),round(dist,2),tags,Q.tolist()[:10])
# Approximate matched kink locations from enlarged source photo; training 64-66, reserve67.
def fitpoint(obs,ids):
 def fun(P):return np.concatenate([proj(P[None],i)[0][0]-obs[i]for i in ids])
 sol=least_squares(fun,[215,-1.5,538],loss='linear');P=sol.x
 return P,{i:np.linalg.norm(proj(P[None],i)[0][0]-xy)for i,xy in obs.items()}
for key,ob in [
 ('upper_kink', {64:[797,652],65:[646,663],66:[457,675],67:[43,724]}),
 ('lower_kink',{64:[726,679],65:[551,693],66:[350,700]}),
 ('stone_pier_top_near_corner',{64:[720,680],65:[546,693],66:[347,698]}),
 ('upper_stair_curb_kink',{64:[797,686],65:[646,697],66:[457,715],67:[43,770]})]:
 P,E=fitpoint(ob,[64,65,66]);print(key,P,E,'relative upperline s',np.dot(P[[0,2]]-P0,dd),'side',np.dot(P[[0,2]]-P0,nn))
ob={64:[797,652],65:[646,663],66:[457,675],67:[43,724]}
pt,E=fitpoint(ob,[64,66,67]);print('kink strict-res65',pt,E,'side',np.dot(pt[[0,2]]-P0,nn))
# Fit line plus kink constraints, keep entire source65 out.
def joint(z,weight):
 theta,off,yt,yl,yf,sk=z;dx=np.array([np.cos(theta),np.sin(theta)]);nn=np.array([-dx[1],dx[0]]);P=A+off*nn;XZ=P+sk*dx;kink=np.array([XZ[0],yt,XZ[1]])
 return np.r_[funfree(z[:5],[66,67,68]),weight*np.concatenate([proj(kink[None],i)[0][0]-ob[i]for i in [64,66,67]])]
for wgt in [2.,4.,8.]:
 zJ=least_squares(lambda z:joint(z,wgt),[z[0],z[1],z[2],z[3],z[4],1.],bounds=([.6,-10,-6,-7,-8,-5],[1.5,10,2,1,0,6]),loss='soft_l1',f_scale=1.2).x
 th,of,yt,yl,yf,sk=zJ;ddJ=np.array([np.cos(th),np.sin(th)]);nnJ=np.array([-ddJ[1],ddJ[0]]);Pj=A+of*nnJ;K=Pj+sk*ddJ;k=np.array([K[0],yt,K[1]])
 print('joint',wgt,zJ,'trainline',np.median(abs(funfree(zJ[:5],[66,67,68]))),'reserve65 line',np.median(abs(funfree(zJ[:5],[65]))),'kink',{i:round(np.linalg.norm(proj(k[None],i)[0][0]-o),1)for i,o in ob.items()},'kinkXYZ',k)
# Matched lower/upper corner fit with visible positive stair climb.
U={64:[797,652],65:[646,663],66:[457,675],67:[43,724]};Lo={64:[726,679],65:[551,693],66:[350,700]}
def fitclimb(rise):
 def fun(z):
  L=z[:3];K=np.array([z[3],L[1]+rise,z[4]])
  return np.r_[np.concatenate([proj(L[None],i)[0][0]-Lo[i]for i in [64,66]]),np.concatenate([proj(K[None],i)[0][0]-U[i]for i in [64,66,67]])]
 z0=least_squares(fun,[215.9,-2,536.8,217.3,538.0],loss='linear').x
 L0=z0[:3];K=np.array([z0[3],L0[1]+rise,z0[4]])
 e={f'lower_{i}':np.linalg.norm(proj(L0[None],i)[0][0]-o) for i,o in Lo.items()};e.update({f'upper_{i}':np.linalg.norm(proj(K[None],i)[0][0]-o)for i,o in U.items()})
 return L0,K,e
for rise in [.25,.45,.55,.65,.75,.85]:
 l0,k0,e=fitclimb(rise);print('climb',rise,l0,k0,'plan',np.linalg.norm(k0[[0,2]]-l0[[0,2]]),'errors',e)
near_top={65:[[750,729],[790,728],[810,727],[830,725],[850,725],[870,723],[890,723]],66:[[500,750],[530,750],[560,749],[600,746],[650,744],[700,742],[800,737],[850,734],[880,733]],67:[[20,823],[60,820],[100,819],[140,817],[180,813],[220,812],[260,810],[300,808],[350,805],[400,802],[500,796]],68:[[20,877],[60,874],[100,872],[140,870],[180,868],[220,865],[260,862],[300,860],[350,855],[400,853]]}
def fnnear(z,ids):
 theta,off,y=z;dx=np.array([np.cos(theta),np.sin(theta)]);nn=np.array([-dx[1],dx[0]]);P=A+off*nn
 err=[]
 for i in ids:
  a,b=proj(np.array([[P[0],y,P[1]],[P[0]+7*dx[0],y,P[1]+7*dx[1]]]),i)[0];v=b-a;N=np.array([-v[1],v[0]])/np.linalg.norm(v);err.extend((np.array(near_top[i])-a)@N)
 return np.array(err)
for init in [[theta0,8,-1],[theta0,10,-1],[theta0,4,-1]]:
 zN=least_squares(lambda z:fnnear(z,[66,67,68]),init,bounds=([.6,-5,-6],[1.5,25,4]),loss='soft_l1',f_scale=.8).x
 th,of,y=zN;dx=np.array([np.cos(th),np.sin(th)]);nnJ=np.array([-dx[1],dx[0]]);pn=A+of*nnJ
 print('near fit',zN,pn,dx,'train',np.median(abs(fnnear(zN,[66,67,68]))),'res65',np.median(abs(fnnear(zN,[65]))),np.max(abs(fnnear(zN,[65]))),'plan dist from free outer',float(np.dot(pn-P0,nn)))
# Upper/inland near railing post feet visible on planar paved landing.
near_base={65:[[765,803],[885,799]],66:[[500,838],[630,828],[750,820],[865,812]],67:[[435,887]]}
def nerr(y,ids):
 return np.array([e for i in ids for e in (lambda q,v:(np.array(near_base[i])-q)@np.array([-v[1],v[0]])/np.linalg.norm(v))(*((lambda ab:(ab[0],ab[1]-ab[0]))(proj(np.array([[pn[0],y,pn[1]],[pn[0]+7*dx[0],y,pn[1]+7*dx[1]]]),i)[0])))])
yn=least_squares(lambda y:nerr(float(y[0]),[66,67]),[-2.2],loss='soft_l1',f_scale=.8).x[0]
print('near base y',yn,'height',zN[-1]-yn,'train base',nerr(yn,[66,67]),'reserve base',nerr(yn,[65]),'outer floor Y',ys[-1])
for i in [65,66,67,68]:
 vals=[]
 for x,y in near_top[i]:
  Q=np.array([pn[0],zN[-1],pn[1]])-C[i];d3=np.array([dx[0],0,dx[1]]);aa=(x-449.5)/600;se=(aa*Q@f-Q@r)/(d3@r-aa*d3@f);xz=pn+se*dx;vals.append(np.dot(xz-P0,dd))
 print('near projected stations relative far',i,min(vals),max(vals))

# Final chosen line-only models and observed bounded span. Preserve point-kink
# alternatives separately; no artificial attachment to old bank-constrained rail.
D=Path(__file__).resolve().parent;J=D.parent
zFar=least_squares(lambda z:funfree(z,[66,67,68]),[theta0,0,-3,-3.7,-4.1],bounds=([.6,-10,-6,-7,-8],[1.5,10,2,1,0]),loss='soft_l1',f_scale=.8).x
th,off,yFtop,yFlow,yFfoot=zFar;dF=np.array([np.cos(th),np.sin(th)]);nF=np.array([-dF[1],dF[0]]);pF=A+off*nF
zN=least_squares(lambda z:fnnear(z,[66,67,68]),[theta0,8,-1],bounds=([.6,-5,-6],[1.5,25,4]),loss='soft_l1',f_scale=.8).x
th,off,yNtop=zN;dN=np.array([np.cos(th),np.sin(th)]);nN=np.array([-dN[1],dN[0]]);pN=A+off*nN
# Recover same fitted foot from the fixed near line. Two later front posts and
# 65 untouched near post feet support the inferred terrace width/level.
def nerror(y,ids):
 err=[]
 for i in ids:
  q=proj(np.array([[pN[0],y,pN[1]],[pN[0]+7*dN[0],y,pN[1]+7*dN[1]]]),i)[0];v=q[1]-q[0];nn0=np.array([-v[1],v[0]])/np.linalg.norm(v);err.extend((np.array(near_base[i])-q[0])@nn0)
 return np.array(err)
yNfoot=least_squares(lambda y:nerror(float(y[0]),[66,67]),[-2.2],loss='soft_l1',f_scale=.8).x[0]
def station_on_line(x,i,p,d,y):
 Q=np.array([p[0],y,p[1]])-C[i];D3=np.array([d[0],0,d[1]]);a=(x-449.5)/600
 return (a*Q@f-Q@r)/(D3@r-a*D3@f)
farSupport={str(i):[float(min(station_on_line(x,i,pF,dF,yFtop)for x,y in south_top[i])),float(max(station_on_line(x,i,pF,dF,yFtop)for x,y in south_top[i]))]for i in (65,66,67,68)}
nearSupport={}
for i in (65,66,67,68):
 sr=[station_on_line(x,i,pN,dN,yNtop)for x,y in near_top[i]];v=[float(np.dot(pN+s*dN-pF,dF))for s in sr];nearSupport[str(i)]=[min(v),max(v)]
s0=.97;s1=7.34
assert farSupport['66'][0]<=s0 and farSupport['68'][1]>=s1 and nearSupport['66'][0]<=s0 and nearSupport['68'][1]>=s1
# Plane between parallel, independently source-fitted railing lines.
def nearAt(s):
 t=(s-np.dot(pN-pF,dF))/np.dot(dN,dF)
 return pN+t*dN
Far=np.array([pF+s*dF for s in [s0,s1]]);Near=np.array([nearAt(s)for s in [s0,s1]])
W=np.linalg.norm(Near-Far,axis=1);area=(s1-s0)*np.mean(W)
# Provisional deck uses exact 2 source lines; cross-level difference deliberately
# visible, not a survey slope. Floor inset prevents overlap with curb/rail.
MAT=[
 {'name':'far charcoal rectangular steel rail','rgb':[.045,.050,.052],'roughness':.39,'metallic':.68},
 {'name':'six thin dark metal infill rods','rgb':[.115,.119,.12],'roughness':.42,'metallic':.68},
 {'name':'stone curb gray','rgb':[.41,.41,.385],'roughness':.88,'metallic':0.},
 {'name':'slightly lighter curb coping','rgb':[.49,.48,.45],'roughness':.83,'metallic':0.},
 {'name':'near charcoal cap / painted uprights','rgb':[.058,.061,.073],'roughness':.39,'metallic':.68},
 {'name':'nominal cool grey stone landing paving','rgb':[.43,.435,.43],'roughness':.86,'metallic':0.},
 {'name':'earth/concrete terrace foundation','rgb':[.36,.355,.34],'roughness':.90,'metallic':0.},
 {'name':'source-visible dark grey landing stripe hypothesis','rgb':[.27,.29,.30],'roughness':.83,'metallic':0.}
]
V=[];F=[];M=[];UV=[];components=[]
def add(v,faces,mat,label):
 v=np.asarray(v,float);t=np.array([(face[0],face[j],face[j+1])for face in faces for j in range(1,len(face)-1)],int)
 e=np.sort(np.r_[t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]],axis=1);assert np.all(np.unique(e,axis=0,return_counts=True)[1]==2),label
 q=v-v.mean(0)
 # Every primitive is convex: orient every triangle against its component center,
 # then validate directed shared edge cancellation independently.
 normal0=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]])
 reverse=np.einsum('ij,ij->i',normal0,q[t].mean(1))<0
 t[reverse]=t[reverse,::-1]
 ed=np.r_[t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]
 key=np.ravel_multi_index((np.minimum(ed[:,0],ed[:,1]),np.maximum(ed[:,0],ed[:,1])),(len(v),len(v)))
 _,iv=np.unique(key,return_inverse=True);assert np.max(abs(np.bincount(iv,weights=np.where(ed[:,0]<ed[:,1],1,-1))))==0,label
 vol=np.einsum('ij,ij->i',q[t[:,0]],np.cross(q[t[:,1]],q[t[:,2]])).sum()/6;assert vol>1e-10,label
 uv=np.array([np.column_stack([(v[k,[0,2]]-pF)@dF,v[k,1]-yFfoot])for k in t.ravel()]).reshape(len(t),3,2) if False else np.array([np.column_stack([(v[k][:,[0,2]]-pF)@dF,v[k][:,1]-yFfoot])for k in t])
 off=len(V);V.extend(v.tolist());F.extend((t+off).tolist());M.extend([mat]*len(t));UV.extend(uv.tolist());components.append(label)
def box(P0,axis,n,a,b,y0,y1,d0,d1,mat,label):
 def point(s,y,q):
  xz=P0+s*axis+q*n;return [xz[0],y,xz[1]]
 v=[point(s,y,q)for y in (y0,y1)for s,q in [(a,d0),(b,d0),(b,d1),(a,d1)]]
 add(v,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],mat,label)
def save(file):
 v=np.asarray(V,np.float32);f=np.asarray(F,np.int32);m=np.asarray(M,np.int16);uv=np.asarray(UV,np.float32);area=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1);assert (area>1e-8).all()
 np.savez_compressed(D/file,V=v,F=f,M=m,UV=uv)
 result=dict(vertices=len(v),triangles=len(f),closedComponents=len(components),boundsXYZ=[v.min(0).tolist(),v.max(0).tolist()],minTriangleDoubleAreaM2=float(area.min()))
 V.clear();F.clear();M.clear();UV.clear();components.clear();return result
# Far dark rail, six horizontal rods with source-visible low stone curb.
box(pF,dF,nF,s0,s1,yFtop-.028,yFtop+.028,-.04,.04,0,'far thick rounded rectangular top')
for j in range(1,7):
 y=yFtop+(yFlow-yFtop)*j/7
 box(pF,dF,nF,s0,s1,y-.007,y+.007,-.01,.01,1,'far visible wire line')
box(pF,dF,nF,s0,s1,yFlow-.015,yFlow+.015,-.02,.02,0,'far lower rail')
for s in np.linspace(s0+.03,s1-.03,9):
 box(pF,dF,nF,s-.027,s+.027,yFlow-.02,yFtop+.01,-.034,.034,0,'far post estimate')
farMesh=save('raised-far-guard-unselected.npz')
box(pF,dF,nF,s0,s1,yFfoot,yFlow-.035,-.13,.17,2,'far stone curb')
box(pF,dF,nF,s0,s1,yFlow-.035,yFlow+.004,-.14,.18,3,'far curb coping')
farCurb=save('raised-far-curb-unselected.npz')
# Near guard from source lines: feet visible on near foreground wall coping.
ns=[float(np.dot(nearAt(s)-pN,dN)) for s in [s0,s1]]
box(pN,dN,nN,*ns,yNtop-.029,yNtop+.029,-.04,.04,4,'near darker metal top')
for j in range(1,7):
 y=yNtop+(yNfoot+.05-yNtop)*j/7
 box(pN,dN,nN,*ns,y-.007,y+.007,-.01,.01,1,'near visible thin horizontal infill')
for s in np.linspace(ns[0]+.03,ns[1]-.03,8):
 box(pN,dN,nN,s-.032,s+.032,yNfoot,yNtop+.01,-.035,.035,4,'near estimated post')
 box(pN,dN,nN,s-.045,s+.045,yNfoot,yNfoot+.04,-.05,.05,0,'near dark foot plate')
nearMesh=save('raised-near-guard-unselected.npz')
# Inferred visual-only floor strip bounded by both independent physical lines.
# Keep outer edge within far curb front, near edge reaches under known post feet.
# Y interpolated from the two inferred levels; do NOT claim actual walking grade.
farEdge=Far+nF*.17;nearEdge=Near
Q=np.array([farEdge[0],farEdge[1],nearEdge[1],nearEdge[0]])
YY=np.array([yFfoot,yFfoot,yNfoot,yNfoot])
v=np.vstack([np.column_stack([Q[:,0],YY,Q[:,1]]),np.column_stack([Q[:,0],YY-.18,Q[:,1]])])
add(v,[(0,1,2,3),(7,6,5,4),(3,0,4,7),(0,1,5,4),(1,2,6,5),(2,3,7,6)],5,'raised landing slab, source-bounded but level interpolated')
floorMesh=save('raised-landing-strip-unselected.npz')
# Metric plan UV for actual stone material hooks; lower shell uses material6.
file=D/'raised-landing-strip-unselected.npz';z0=np.load(file);Z={k:z0[k]for k in z0.files};XP=Z['V'][Z['F']][:,:,[0,2]]-pF
Z['UV']=np.stack([XP@dF,XP@nF],axis=2).astype(np.float32);Z['M'][2:]=6;np.savez_compressed(file,**Z)

# Measured step-side top-rail point diagnostic with visible 3-riser rise hypothesis.
# It is separate because it does not weld to the better fitted straight rail.
L0,K,e=fitclimb(.45);rise=K[1]-L0[1];delta=K[[0,2]]-L0[[0,2]];lrun=np.linalg.norm(delta);sd=delta/lrun;sn=np.array([-sd[1],sd[0]])
# Only diagonal side rail, no invented full-width stair flight or route grade.
# A sloped beam along point-supported endpoints: profile thickness prior .055m.
# Build actual top/side closed mesh, respecting measured diagonal in 3D.
def beam(a,b,r0,mat,label):
 a,b=np.asarray(a),np.asarray(b);d=(b-a)/np.linalg.norm(b-a);up=np.array([0.,1.,0.]);side=np.cross(d,up);side/=np.linalg.norm(side);v=np.cross(side,d);vtx=[c+u*side*r0+w*v*r0 for c in (a,b)for u,w in ((-1,-1),(1,-1),(1,1),(-1,1))]
 add(vtx,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],mat,label)
beam(L0,K,.028,0,'separate sloped stair-side top rail with 0.45m climb hypothesis')
# Lowest rods and foot unobserved enough to remain separate optional geometry.
for j in range(1,7):
 a=L0-np.array([0,.09*j,0]);b=K-np.array([0,.09*j,0]);beam(a,b,.009,1,'inferred parallel inclined rod')
stairRail=save('separate-stair-side-inclined-rail-unselected.npz')
# Bank reference exact segment and actual setback distances across modeled strip.
def bankdist(q):
 dd=np.diff(bank,axis=0);t=np.clip(np.sum((q-bank[:-1])*dd,axis=1)/np.sum(dd*dd,axis=1),0,1);return float(np.linalg.norm(q-(bank[:-1]+t[:,None]*dd),axis=1).min())
pointErrors={k:float(v)for k,v in e.items()}
report=dict(status='unselected source-fitted inland raised terrace rails and bounded visual landing; not shore edge or navigable stair/route',
 sourceMap='© OSM contributors ODbL1.0 way160033684; exact map segment69 used only as geographic reference for inland arrangement',
 sourceImages={'trainingFar':[66,67,68],'trainingNear':[66,67,68],'untouchedReserveForBoth':[65],'nearBaseTraining':[66,67],'nearBaseReserve':[65]},perspective900wide={'W':900,'H':900,'F':600,'calibration':'same 1559 corrected C/R and 1666 orientation; larger vertical crop, y old+150'},
 farRail=dict(anchorXZ=pF.tolist(),tangentXZ=dF.tolist(),inlandSetbackAtMapVertexM=float(zFar[1]),topY=float(yFtop),lowestMetalY=float(yFlow),curbFootY=float(yFfoot),extentSourceStationsM=farSupport,chosenEndpointsXZ=Far.tolist(),trainingMedianPx=float(np.median(abs(funfree(zFar,[66,67,68])))),reserveMedianPx=float(np.median(abs(funfree(zFar,[65])))),reserveMaxPx=float(np.max(abs(funfree(zFar,[65])))),bankDistancesAtEndpointsM=[bankdist(q)for q in Far]),
 nearRail=dict(anchorXZ=pN.tolist(),tangentXZ=dN.tolist(),topY=float(yNtop),visiblePostFootY=float(yNfoot),extentSourceStationsRelativeFarM=nearSupport,chosenEndpointsXZ=Near.tolist(),trainingMedianPx=float(np.median(abs(fnnear(zN,[66,67,68])))),reserveMedianPx=float(np.median(abs(fnnear(zN,[65])))),reserveMaxPx=float(np.max(abs(fnnear(zN,[65])))),postFootTrainingErrorsPx=nerror(yNfoot,[66,67]).tolist(),postFootReserveErrorsPx=nerror(yNfoot,[65]).tolist()),
 landing=dict(lengthM=s1-s0,widthMAtEnds=W.tolist(),grossAreaM2=float(area),curbInsetM=.17,floorBoundaryXYZ=v.tolist() if False else [[float(x),float(y),float(z)]for (x,z),y in zip(Q,YY)],floorCrossHeightDifferenceM=float(yFfoot-yNfoot),nominalCrossSlopePct=[float((yFfoot-yNfoot)/w*100)for w in W],terrainClipRingXZ=Q.tolist(),nominalRaisedAbovePriorCentralCurbedDeckM=float(yFfoot-(-2.7017730629861343)),notNavigable=True),
 separateStairSide=dict(lowerTopXYZ=L0.tolist(),upperTopXYZ=K.tolist(),nominalRiseM=float(rise),nominalRunM=float(lrun),fittingTrainingLower=[64,66],fittingTrainingUpper=[64,66,67],sameFeatureReserve=[65],pointErrorsPx=pointErrors,upperKinkDistanceToIndependentFarLineM=float(abs(np.dot(K[[0,2]]-pF,nF))),reasonSeparated='Source point fit differs from independent straight-line solution near upper kink by meters; no welded stair or landing access created. 0.45m climb is consistent with three visible noses but counted risers/width unverified. Only the sloped guard diagnostic is built; actual staircase tread geometry remains unresolved.'),
 rejectedBankExtrusion=dict(actualSegment=69,reason='Forcing observed far raised rail to outer mapped shoreline yields lower, not higher, deck; train 7.77px, reserve65 15.04px, contradicts rising stair photographs. Preserved distinction.'),
 materials=MAT,meshes=dict(farGuard=farMesh,farCurb=farCurb,nearGuard=nearMesh,landingFloor=floorMesh,separateStairSideRail=stairRail),
 limitations=['Floor is bounded by adjacent observed guard line extents, not a scanned real surface. The ~0.19m cross-height discrepancy is unresolved pose/grade uncertainty; cross-slope interpolation is visual only. No collision/navigation extension.','No opening or continuous joining inferred to the older bank-aligned 7.77m deck or real ferry landing. The visual staircase transition remains separate; no unsupported steps or crossing.','No protected image copied; independent 65 whole-photo reserve for both straight-line rails. No actual renderer/test or shared scene changes.'])
(D/'raised-terrace-rail-and-landing-public.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items()if k not in('materials','limitations')},indent=2))
