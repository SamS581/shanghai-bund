from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));f=np.array(cfg['targetXYZ'])-cfg['actualWalkingHeightCameraXYZ'];f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
def proj(P,i):
 d=P-C[i];return np.column_stack([449.5+600*d@r/(d@f),449.5-600*d@u/(d@f)]),d@f
obs={64:[[800,710],[825,721],[850,733],[875,741]],65:[[642,718],[665,736],[691,756],[715,779],[736,795]],66:[[458,730],[467,752],[477,775],[486,798],[495,819]]}
def fit(z,ids):
 x,y,zz,a=z;D=np.array([np.cos(a),0,np.sin(a)]);Q=np.array([x,y,zz]);A=np.stack([Q,Q+D])
 E=[]
 for i in ids:
  p,_=proj(A,i);v=p[1]-p[0];n=np.array([-v[1],v[0]])/np.linalg.norm(v);E.extend((np.array(obs[i])-p[0])@n)
 return np.array(E)
# constrain arbitrary point near expected far side; free line has one null dimension
z=least_squares(lambda z:fit(z,[64,66]),[216,-2,538,-.6],bounds=([210,-5,530,-2],[223,1,547,1]),loss='soft_l1',f_scale=2.).x
print(z,'train',fit(z,[64,66]),'reserve',fit(z,[65]))
D=np.array([np.cos(z[3]),0,np.sin(z[3])]);Q=z[:3];print('normal',np.array([-D[2],0,D[0]]),'dot along rail',D[[0,2]]@np.array([.54,.84]))
for i in obs:
 q=Q-C[i];v=D
 out=[]
 for x,y in obs[i]:
  a=(x-449.5)/600;b=(449.5-y)/600
  k1=(v@r-a*(v@f));k2=(v@u-b*(v@f));v1=a*(q@f)-q@r;v2=b*(q@f)-q@u
  s=(k1*v1+k2*v2)/(k1*k1+k2*k2);P=Q+s*D;out.append(P.tolist())
 print(i,out[0],out[-1])
# exact previously marked guard lines, no map data needed.
fartop={65:[[650,663],[710,661],[745,660],[800,658],[830,658],[860,657]],66:[[475,675],[500,674],[525,673],[550,673],[575,672],[600,671],[650,669],[675,669],[700,668],[725,666],[750,666],[775,665],[800,664]],67:[[40,724],[70,723],[100,722],[130,722],[160,720],[200,718],[260,716],[290,715],[320,714],[350,712],[380,711],[400,710]],68:[[15,760],[35,759],[60,758],[85,756],[110,755],[135,754],[160,753],[185,752],[210,750],[235,749],[250,748]]}
farlow={65:[[650,690],[710,687],[800,684],[830,683],[860,682]],66:[[475,704],[500,704],[525,703],[550,702],[575,702],[600,701],[650,698],[675,698],[700,697],[725,696],[750,695],[775,694],[800,693]],67:[[40,758],[70,756],[100,755],[130,754],[160,753],[200,751],[260,749],[290,747],[320,746],[350,745],[380,744],[400,743]],68:[[15,795],[35,794],[60,792],[85,791],[110,790],[135,789],[160,788],[185,786],[210,784],[235,783],[250,782]]}
farfoot={65:[[650,708],[710,705],[800,702],[830,701],[860,700]],66:[[475,729],[500,727],[525,726],[550,725],[575,725],[600,724],[650,722],[675,721],[700,719],[725,717],[750,716],[775,715],[800,714]],67:[[40,780],[70,779],[100,778],[130,778],[160,776],[200,774],[260,772],[290,770],[320,768],[350,766],[380,764],[400,763]],68:[[15,815],[35,814],[60,812],[85,811],[110,810],[135,808],[160,807],[185,805],[210,804],[235,803],[250,802]]}
near_top={65:[[750,729],[790,728],[810,727],[830,725],[850,725],[870,723],[890,723]],66:[[500,750],[530,750],[560,749],[600,746],[650,744],[700,742],[800,737],[850,734],[880,733]],67:[[20,823],[60,820],[100,819],[140,817],[180,813],[220,812],[260,810],[300,808],[350,805],[400,802],[500,796]],68:[[20,877],[60,874],[100,872],[140,870],[180,868],[220,865],[260,862],[300,860],[350,855],[400,853]]}
# true stripe endpoints constrained by source 64+66, 65 reserved.
far=np.array([217.3236,z[1],537.984]);near=np.array([215.0131,z[1],539.5554]);along=np.array([-D[2],0,D[0]])
def err_guard(params,anchor,obs,ids):
 angle, lateral,*ys=params;axis=np.array([np.cos(angle),0,np.sin(angle)]);normal=np.array([-axis[2],0,axis[0]]);res=[]
 for i in ids:
  for y,ob in zip(ys,obs):
   A=anchor+lateral*normal;A[1]=y;pp,_=proj(np.stack([A,A+axis*6]),i);v=pp[1]-pp[0];nn=np.array([-v[1],v[0]])/np.linalg.norm(v);res.extend((np.array(ob[i])-pp[0])@nn)
 return np.array(res)
ang=np.arctan2(along[2],along[0])
for key,A,OBS,guess in [('far',far,[fartop,farlow,farfoot],[-1.8,-2.3,-2.6]),('near',near,[near_top],[-1.8])]:
 for bound in [.25,.6,1.2]:
  S=least_squares(lambda x:err_guard(x,A,OBS,[66,67,68]),[ang,0,*guess],bounds=([ang-.20,-bound,*([-4]*len(guess))],[ang+.20,bound,*([1]*len(guess))]),loss='soft_l1',f_scale=1.5).x
  print(key,bound,S,'train',np.median(abs(err_guard(S,A,OBS,[66,67,68]))),'reserve65',np.median(abs(err_guard(S,A,OBS,[65]))))
# lower nose source landmarks. Source 66 partially obscured so weight lower.
# Index=step down and toward opposite direction of upper terrace.
obs_lower={
 64:[[[780,717],[805,729],[828,742],[872,767]],[[773,729],[805,746],[848,773],[892,805]]],
 65:[[[621,725],[642,743],[665,760],[688,782],[717,820]],[[603,735],[626,753],[652,775],[673,799],[695,829]]],
 66:[[[445,777],[453,797],[460,814],[467,833]],[[422,793],[428,812],[434,829],[442,847]]]
}
def lower_error(params,ids):
 run,rise=params;E=[]
 for i in ids:
  for j,line in enumerate(obs_lower[i],1):
   A=Q-along*run*j;A[1]-=rise*j;p,_=proj(np.stack([A,A+D]),i);v=p[1]-p[0];nn=np.array([-v[1],v[0]])/np.linalg.norm(v);E.extend((np.array(line)-p[0])@nn*(.45 if i==66 else 1.))
 return np.array(E)
for train in [[64],[64,66]]:
 s=least_squares(lambda x:lower_error(x,train),[.31,.15],bounds=([.15,.08],[.65,.3]),loss='soft_l1',f_scale=1.5).x
 print('stairs',train,s,'trainmed',np.median(abs(lower_error(s,train))),'reserve65',lower_error(s,[65]),'reserve66',lower_error(s,[66]))
# Joint geometry: common direction; small offset around observed stripe ends.
def joint_guard(x,ids):
 a,lf,ln,yt,yl,yfoot,ynt=x
 return np.r_[err_guard([a,lf,yt,yl,yfoot],far,[fartop,farlow,farfoot],ids),err_guard([a,ln,ynt],near,[near_top],ids),5*(yfoot-(Q[1]+.10))]
sv=least_squares(lambda x:joint_guard(x,[66,67,68]),[1.05,.2,.2,-1.8,-2.2,-2.58,-1.8],bounds=([ang-.2,-.30,-.30,-3,-3,-3.2,-3],[ang+.2,.30,.30,0,0,-1,0]),loss='soft_l1',f_scale=1.2).x
print('JOINT',sv,'train',np.median(abs(joint_guard(sv,[66,67,68])[:-1])),'reserve65',np.median(abs(joint_guard(sv,[65])[:-1])))
a,lf,ln,yt,yl,yfoot,ynt=sv;axis=np.array([np.cos(a),0,np.sin(a)]);normal=np.array([-axis[2],0,axis[0]])
Fa=far+lf*normal;Na=near+ln*normal
def observed_stations(A,y,obs,ii):
 A=A.copy();A[1]=y;d0=A-C[ii];v=axis;out=[]
 for x,z in obs[ii]:
  alpha=(x-449.5)/600;beta=(449.5-z)/600
  k1=(v@r-alpha*(v@f));k2=(v@u-beta*(v@f));v1=alpha*(d0@f)-d0@r;v2=beta*(d0@f)-d0@u
  out.append((k1*v1+k2*v2)/(k1*k1+k2*k2))
 return min(out),max(out)
far_ext={i:observed_stations(Fa,yt,fartop,i)for i in [65,66,67,68]};near_ext={i:observed_stations(Na,ynt,near_top,i)for i in [65,66,67,68]};end=min(max(v[1]for i,v in far_ext.items() if i!=65),max(v[1]for i,v in near_ext.items() if i!=65))
print('EXT',far_ext,near_ext,'overlap end',end)
O=J/'signal-stair-coherent-1703';O.mkdir(exist_ok=True)
report={'referenceProjection':{'size':[900,900],'focalPx':600,'train':[64,66,67,68],'reserveWholePhoto':65},'topWarningStripe':{'pointXYZ':Q.tolist(),'axisSideways':D.tolist(),'Y':Q[1],'farObservedXYZ':far.tolist(),'nearObservedXYZ':near.tolist(),'widthM':float(np.linalg.norm(far-near)),'trainMedianPx':float(np.median(abs(fit(z,[64,66])))),'reserve65MedianPx':float(np.median(abs(fit(z,[65]))))},'lowerNosings':{'steps':3,'runM':float(s[0]),'riserM':float(s[1]),'totalRiseM':float(s[1]*3),'totalRunM':float(s[0]*3),'trainMedianWeightedPx':float(np.median(abs(lower_error(s,[64,66])))),'reserve65MedianPx':float(np.median(abs(lower_error(s,[65])))),'limits':'Manually marked lower noses partly occluded, 66 lower measurements downweighted. 3 risers count from actual visual evidence, final lower deck grade extrapolated by one riser.'},'connectedGuardFit':{'axis':axis.tolist(),'farAnchorXYZ':Fa.tolist(),'nearAnchorXYZ':Na.tolist(),'farTopY':float(yt),'farLowestMetalY':float(yl),'farCurbFootY':float(yfoot),'nearTopY':float(ynt),'trainMedianPx':float(np.median(abs(joint_guard(sv,[66,67,68])[:-1]))),'reserveMedianPx':float(np.median(abs(joint_guard(sv,[65])[:-1]))),'farSupportedStations':far_ext,'nearSupportedStations':near_ext,'commonEndM':float(end),'limits':'Joint anchored to actual stripe endpoints with <=0.30m lateral shifts, less source line accuracy than unconstrained rail; physically coherent hypothesis, not a measured terrace floor. No navigation or accessibility claim.'}}
# separately reproduce actual reprojection diagnostics
(O/'stair-fit-1703-public.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
