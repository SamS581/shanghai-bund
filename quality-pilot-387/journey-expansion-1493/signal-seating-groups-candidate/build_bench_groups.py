from pathlib import Path
import sys,json,numpy as np
import cv2
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O.parent/'signal-plaza-paving-bands-candidate'))
import sweep_surface as G
# Use shared physical primitive implementation without running prior geometry builder.
src=(O.parent/'signal-lower-planter-candidate/build_fixture.py').read_text().split("r=json.load(open(O/'bench-regular-fit-private.json'))")[0]
exec(src);O=Path(__file__).resolve().parent
B=json.load(open(O/'bench-grade-fits-public.json'));trees=json.load(open(O/'five-young-tree-groups-geometry-v1-public.json'))['groups']
grade=G.grade;P=json.load(open(O.parent/'signal-plaza-paving-bands-candidate/continuous-plaza-geometry-v1-public.json'))
bounds=P['candidateRectanglesST'][1]['bounds']; xmin,xmax,ymin,ymax=map(float,bounds)
pad=np.array([[xmin,ymin],[xmax,ymin],[xmax,ymax],[xmin,ymax]],dtype='f4');floor=np.array([[xmin,ymin],[xmax,ymin],[xmax,0],[xmin,0]],dtype='f4')
def toST(p):d=np.array(p)[[0,2]]-G.a;return np.array([d@G.u,d@G.v])
def q(st,y):zz=G.xz(np.array(st));return np.array([zz[0],y,zz[1]])
# Authored timber color channel varies per plank, based on same captured warm/dark appearance;
# no actual source image embedded. Preserve distinct dimensions and location.
timber=[addmat(f'weathered dark reddish timber board {i}',rgb,.81)for i,rgb in enumerate([(.30,.183,.114),(.34,.218,.143),(.37,.242,.159),(.32,.193,.122),(.40,.27,.18)])]
edge=addmat('dark timber weathered vertical edge',(.23,.137,.084),.86)
base=addmat('shadowed charcoal stone/timber pedestal, approximate',(.046,.043,.039),.88)
seam=addmat('deep narrow plank gaps',(.085,.051,.03),.88)
rng=np.random.default_rng(1160)
def arm(a0,d,e,y,N):
 # Board seams and shadow backing give physically separate plank solids.
 for j in range(N):
  gap=.009/max(.1,np.linalg.norm(e))
  j0=j/N+(gap/2 if j else 0);j1=(j+1)/N-(gap/2 if j+1<N else 0);p=a0+e*j0
  z=q(p,y);dd=q(p+d,y)-z;ee=q(p+e*(j1-j0),y)-z
  poly=np.array([z,z+dd,z+dd+ee,z+ee]);extrude(poly,.077,timber[int(rng.integers(0,len(timber)))],edge)
 p=q(a0,y-.024);dd=q(a0+d,y-.024)-p;ee=q(a0+e,y-.024)-p
 extrude(np.array([p,p+dd,p+dd+ee,p+ee]),.053,seam,edge)
def pedestal(a0,d,e,y):
 pts=np.array([a0,a0+d,a0+d+e,a0+e]);floorY=float(grade(pts).min())-.065
 # Lower grade varies centimeter-scale; bury supports by 6.5 cm to avoid floating.
 p=q(a0,y);dd=q(a0+d,y)-p;ee=q(a0+e,y)-p;box(p,dd,ee,y,floorY,base)
def pdist(poly,p):
    return max(0.,-cv2.pointPolygonTest(np.array(poly,dtype='f4'),tuple(map(float,p)),True))
def dpoly(a,b):
    return min([pdist(a,p)for p in b]+[pdist(b,p)for p in a])
def outer_area(arms,region):
    return sum(max(0.,cv2.contourArea(np.array(p,dtype='f4'))-cv2.intersectConvexConvex(np.array(p,dtype='f4'),region)[0])for p in arms)
audit={};benchPol={}
for k,fit in B.items():
 s,t,y,L,S,wl,ws,ang=fit['parameters'];a0=np.array([s,t]);d=np.array([np.sin(ang),-np.cos(ang)]);e=np.array([np.cos(ang),np.sin(ang)])
 arm(a0,d*L,e*wl,y,max(3,int(round(wl/.105))))
 arm(a0+e*wl,e*(S-wl),d*ws,y,max(4,int(round(ws/.115))))
 for pos in [.24,L*.51,L-.27]:
  pedestal(a0+d*(pos-.16)+e*.065,d*.32,e*max(.18,wl-.13),y-.077)
 pedestal(a0+e*(S-.33)+d*.075,e*.28,d*max(.18,ws-.15),y-.077)
 # Thin recessed dark skirt as visible under woody edge; not solid low floating block.
 p0=a0+d*.08+e*.055;z=q(p0,y);dd=q(p0+d*(L-.16),y)-z;ee=q(p0+e*.035,y)-z;box(z,dd,ee,y-.077,y-.17,base)
 p0=a0+e*wl+d*.055;z=q(p0,y);dd=q(p0+e*(S-wl-.04),y)-z;ee=q(p0+d*.035,y)-z;box(z,dd,ee,y-.077,y-.17,base)
 poly=np.array([a0,a0+d*L,a0+d*L+e*wl,a0+d*ws+e*wl,a0+d*ws+e*S,a0+e*S]);benchPol[k]=poly
 arms=[np.array([a0,a0+d*L,a0+d*L+e*wl,a0+e*wl]),np.array([a0+e*wl,a0+d*ws+e*wl,a0+d*ws+e*S,a0+e*S])]
 allpts={i:toST(t['renderGroundRootXYZ'])for i,t in trees.items()};allpts['A']=toST([190.918,-6.293,547.786])
 gaps={i:float(pdist(poly,p))for i,p in allpts.items()}
 pitgaps={i:gaps[i]-(trees[i]['pitRadiusM'] if i!='A' else .4)for i in gaps}
 audit[k]={'sourceFit':fit,'planAreaM2':float(cv2.contourArea(poly.astype('f4'))),'areaOutsideCandidatePadAndSeparatorM2':float(outer_area(arms,floor)),'treeCenterMinimumDistanceM':min(gaps.values()),'treePitEdgeMinimumDistanceM':min(pitgaps.values()),'treeCenterDistancesM':gaps,'note':'Distinct seat top placement from individual source observations. Wood planks, edges, dark base support shape approximate. Supports descend below selected local grade. Small top overhang beyond paving allowed; does not assert publicly accessible navigation.'}
# Existing A bench and geometry check.
basepol=json.load(open(O.parent/'signal-lower-planter-candidate/bench-regular-fit-private.json'))['points'];oldA=toST(basepol['outer_elbow_top'])
for k,poly in benchPol.items():
 audit[k]['minimumSeparationToOtherNewSeatsM']=min(dpoly(poly,p)for i,p in benchPol.items()if i!=k)
 audit[k]['distanceToPriorBenchOuterElbowM']=float(pdist(poly,oldA))
# Tree footprint envelope and seat clearance.
treeaudit={}
for k,t in trees.items():
 p=toST(t['renderGroundRootXYZ']);radius=t['pitRadiusM'];tt=np.linspace(0,2*np.pi,64,endpoint=False);pit=p+radius*np.c_[np.cos(tt),np.sin(tt)];support=p+max(.65,radius+.18)*np.c_[np.cos(tt),np.sin(tt)]
 treeaudit[k]={'rootST':p.tolist(),'radiusM':radius,'pitOutsidePadM2':float(outer_area([pit],pad)),'supportEnvelopeOutsidePadM2':float(outer_area([support],pad)),'minDistanceAmongTreeRootsM':min(float(np.linalg.norm(p-toST(j['renderGroundRootXYZ'])))for i,j in trees.items()if i!=k),'nearestNewSeatEdgeM':min(pdist(poly,p)for poly in benchPol.values()),'note':'Support-envelope radius conservative; footprint clearance only, not walkable route certification.'}
save('four-located-seating-groups',{'name':'Four distinct observed L-shaped timber/stone seating groups BC-through-EF on Signal Plaza','groupFitAndPlacement':audit,'treePlacementAndClearance':treeaudit,'limits':'Individual top positions, orientation, and visible endpoints source constrained. Inferred same-style hidden widths/board/pedestal shapes. EF constrained physical grade and lower confidence. No public access assumption. No source pixels. No heavy rendering undertaken.'})
