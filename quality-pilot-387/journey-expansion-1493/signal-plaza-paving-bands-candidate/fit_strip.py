from fit_plaza import *
# Near corners fixed from independently triangulated grade landmarks, with tolerance through loss.
# Use clear far corners visible outside foreground occlusions. Reject p57 as blocked by stair; reserve p58/65 and b71/72.
tracks2={
0:b(G['tracks']['band_end_far']),1:b(G['tracks']['band_end_near']),
2:p({59:[537,408],60:[543,403],61:[550,398],62:[546,396],63:[552,398]}),
3:p({59:[641,438],60:[647,426],61:[656,416],62:[649,410],63:[654,411]})}
# Line samples are visual edge locations, not pixel correspondence along line.
# Avoid people, rail, stones/walls and use points inside visible image.
edge={
(0,2):{('b',64):[[206,482],[795,482]],('b',65):[[242,507],[950,445]],('b',66):[[291,519],[950,400]],('b',68):[[462,501],[972,288]],('b',69):[[493,481],[812,341]],('b',70):[[508,451],[820,320]],('p',59):[[50,486],[470,421]],('p',60):[[50,496],[475,419]],('p',63):[[125,594],[420,454]]},
(1,3):{('b',64):[[100,623],[854,629]],('b',65):[[189,668],[942,589]],('b',66):[[312,670],[1000,522]],('b',68):[[591,577],[937,365]],('b',69):[[613,535],[900,353]],('p',59):[[130,540],[624,441]],('p',60):[[130,545],[630,430]],('p',63):[[450,589],[630,438]]},
(2,3):{('p',59):[[594,423],[641,438]],('p',60):[[587,413],[647,426]],('p',61):[[590,403],[655,416]],('p',62):[[583,400],[649,411]],('p',63):[[590,404],[654,411]],('b',69):[[980,267],[1025,269]],('b',70):[[925,281],[973,283]]}}
prior=[np.array(G['fits']['band_end_far']['xyz']),np.array(G['fits']['band_end_near']['xyz'])]
# Independent physically coherent quadrilateral: rectangle XY plan, elevation affine on s,t (source support)
d=prior[1]-prior[0];theta=np.arctan2(-d[0],d[2]) # forward (sin theta?, define u as [-sin?]); use normalized along vector near->far
u0=unit(np.array([176.9,518.1])-prior[0][[0,2]]);ang=np.arctan2(u0[1],u0[0]);v0=np.array([-u0[1],u0[0]])
# v0 points riverward (east/north)
assert np.dot(v0,d[[0,2]])>0
x0=[prior[0][0],prior[0][2],ang,37.0,np.linalg.norm(d[[0,2]]),-6.35,.012,-.015]
def corners(x):
 X,Z,th,L,Wid,Y,ss,tt=x;u=np.array([np.cos(th),np.sin(th)]);v=np.array([-u[1],u[0]])
 def xyz(s,t):
  xz=np.array([X,Z])+u*s+v*t
  return np.array([xz[0],Y+ss*s+tt*t,xz[1]])
 return np.array([xyz(0,0),xyz(0,Wid),xyz(L,0),xyz(L,Wid)])
def line_distance(p,a,b):return np.cross(b-a,p-a)/np.linalg.norm(b-a)
def fun(x):
 q=corners(x);err=[]
 for i,o in tracks2.items():
  for (k,ci),xy in o.items():err.extend((project(ci,q[i],k)-xy))
 for (a,b),o in edge.items():
  for (k,ci),xy in o.items():
   ab=project(ci,q[[a,b]],k)
   for xyi in xy:err.append(float(line_distance(np.array(xyi),*ab))*.7)
 # fit previous near corners softly in metric units: not shift existing local plane only for wider candidate
 err.extend((q[:2]-prior).ravel()*18)
 return np.array(err)
opt=least_squares(fun,x0,bounds=([195,547,-2.4,32,2.3,-6.6,-.035,-.08],[199,552,-1.9,41,4.5,-6.0,.035,.08]),loss='soft_l1',f_scale=2)
x=opt.x;q=corners(x);print('params',x,'corners',q,'med all',np.median(abs(fun(x))))
rep={'paramsX_Z_theta_Length_Width_Y_SlopeAlong_SlopeAcross':x.tolist(),'cornersNearFarLandwardRiverwardXYZ':q.tolist(),'medianAbsoluteComponentErrorPx':float(np.median(abs(fun(x)))),'pointResiduals':{},'edgeResiduals':{}}
for i,o in tracks2.items():
 rep['pointResiduals'][i]={f'{k}{ci}':float(np.linalg.norm(project(ci,q[i],k)-xy))for (k,ci),xy in o.items()}
for (a,b),o in edge.items():
 rep['edgeResiduals'][f'{a}-{b}']={f'{k}{ci}':[float(line_distance(np.array(xyi),*project(ci,q[[a,b]],k)))for xyi in xy]for(k,ci),xy in o.items()}
(O/'strip-fit-public.json').write_text(json.dumps(rep,indent=2))
print(json.dumps(rep,indent=1))
# Render projected lines with depth clipping to 0.15m in front of camera.
for kind,ids in [('b',[64,65,66,68,69,70,71,72]),('p',[57,58,59,60,61,62,63,64,65])]:
 prefix='bench' if kind=='b' else 'planter';folder=J/('signal-lower-planter-candidate'if kind=='b'else'signal-flower-planter-candidate')
 for i in ids:
  im=Image.open(folder/f'{prefix}-view-{i}-private.jpg');dr=ImageDraw.Draw(im)
  target=BT if kind=='b'else PT;f,r,u=basis(C[i],target)
  for a,b in [(0,1),(0,2),(1,3),(2,3)]:
   pa,pb=q[a].copy(),q[b].copy();za=(pa-C[i])@f;zb=(pb-C[i])@f
   if za<=.15 and zb<=.15:continue
   if za<=.15:pa=pa+(pb-pa)*(.15-za)/(zb-za)
   if zb<=.15:pb=pb+(pa-pb)*(.15-zb)/(za-zb)
   pts=project(i,np.array([pa,pb]),kind);dr.line([tuple(p)for p in pts],fill='lime',width=2)
  im.save(O/f'strip-fit-{kind}{i}-private.jpg')
