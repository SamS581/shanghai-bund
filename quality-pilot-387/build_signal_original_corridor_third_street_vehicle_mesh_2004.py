"""Original unbranded stationary street traffic visual proxies.
These are nonfunctional exterior scene meshes, not vehicle CAD. Inferred
from the generic sedan/bus silhouettes visible in training imagery, with
physical-looking coachwork, tinted glazing, wheel wells and lamps.
No exact vehicles, plates, or source people are reproduced."""
import bpy,numpy as np,math
from mathutils import Vector
def material(name,c,rough=.35,metal=0.,emit=0.):
 m=bpy.data.materials.new(name);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=tuple(c)+(1,);p.inputs['Roughness'].default_value=rough;p.inputs['Metallic'].default_value=metal;p.inputs['Emission Color'].default_value=tuple(c)+(1,);p.inputs['Emission Strength'].default_value=emit
 if p.inputs.get('Coat Weight'):p.inputs['Coat Weight'].default_value=.22 if metal>.1 else .0
 return m
def mesh(col,name,v,f,mat,smooth=False):
 m=bpy.data.meshes.new(name);m.from_pydata(v,[],f);m.update();o=bpy.data.objects.new(name,m);col.objects.link(o);m.materials.append(mat)
 if smooth:
  for p in m.polygons:p.use_smooth=True
 return o
def rounded_box(col,name,c,dim,r,mat):
 x,y,z=c;a,b,h=np.array(dim)/2;v=[(x+sx*a,y+sy*b,z+sz*h)for sz in(-1,1)for sx,sy in((-1,-1),(1,-1),(1,1),(-1,1))];o=mesh(col,name,v,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],mat)
 bevel=o.modifiers.new('Rounded painted exterior edge','BEVEL');bevel.width=r;bevel.segments=3;return o
def wheel(col,x,y,z,r,tire,hub,axisWidth=.20):
 # Revolved tire profile with a rounded tread and visible sidewall.
 profile=[(-.5,.71),(-.48,.84),(-.36,.98),(-.18,1.),(.18,1.),(.36,.98),(.48,.84),(.5,.71)];v=[(x+r*rr*math.cos(a),y+axisWidth*d,z+r*rr*math.sin(a))for d,rr in profile for a in np.linspace(0,2*np.pi,40,endpoint=False)];f=[(i*40+j,i*40+(j+1)%40,(i+1)*40+(j+1)%40,(i+1)*40+j)for i in range(len(profile)-1)for j in range(40)];mesh(col,'Modeled tread and sidewall',v,f,tire,True)
 side=1 if y>0 else -1;yy=y+side*axisWidth*.51;v=[(x,yy,z)]+[(x+r*.69*math.cos(a),yy,z+r*.69*math.sin(a))for a in np.linspace(0,2*np.pi,40,endpoint=False)];mesh(col,'Wheel alloy disk',v,[(0,1+j,1+(j+1)%40)for j in range(40)],hub)
 for a in np.linspace(0,2*np.pi,5,endpoint=False):
  t=np.array([math.cos(a),0,math.sin(a)]);n=np.array([-math.sin(a),0,math.cos(a)]);c=np.array([x,yy+side*.008,z]);v=[c+t*k*r+n*j*r for k,j in ((.12,-.07),(.66,-.035),(.66,.035),(.12,.07))];mesh(col,'Alloy wheel spoke',v,[(0,1,2,3)],hub)
def car(name,color,suv=False,illuminated=True):
 col=bpy.data.collections.new(name);paint=material(name+' metallic paint',color,.26,.48);glass=material(name+' dark reflective automotive glazing',(.025,.038,.045),.15,.24);black=material(name+' black rubber and trim',(.009,.011,.012),.77);hub=material(name+' alloy wheel',(.29,.31,.32),.29,.78);white=material(name+' white lamp',(.95,.88,.70),.21,0,3.2 if illuminated else 0);red=material(name+' tail lamp',(.55,.015,.012),.24,0,1.7 if illuminated else 0);dark=material(name+' dark grille trim',(.018,.020,.024),.40,.18)
 L=4.65 if not suv else 4.83;w=.93 if not suv else 1.0;r=.34 if not suv else .37;wheelX=1.38 if not suv else 1.43;floor=.26 if not suv else .31;belt=.99 if not suv else 1.10
 # Lengthwise body sections. Increase side sill locally over tire arch;
 # no flat slab projecting through the visible tires.
 xs=np.linspace(-L/2,L/2,81);v=[]
 for x in xs:
  edge=abs(x)/(L/2);width=w*(.75+.25*np.sin(np.pi*(1-edge)*.5)**.5);top=belt-(.18 if suv else .21)*edge**5;arch=max([math.sqrt(max(0,(r+.065)**2-(x-z)**2))+r if abs(x-z)<r+.065 else floor for z in (-wheelX,wheelX)])
  low=max(floor,arch);z0=min(low,top-.065)
  v.extend([(x,-width*.86,z0),(x,-width, min(top-.04,z0+.14)),(x,-width*.98,top-.13),(x,-width*.78,top),(x,0,top+.035),(x,width*.78,top),(x,width*.98,top-.13),(x,width,min(top-.04,z0+.14)),(x,width*.86,z0)])
 f=[(9*i+j,9*i+j+1,9*(i+1)+j+1,9*(i+1)+j)for i in range(len(xs)-1)for j in range(8)];f+=[tuple(range(8,-1,-1)),tuple(range((len(xs)-1)*9,len(xs)*9))];mesh(col,name+' sculpted painted body',v,f,paint,True)
 # Cabin with sloped front/rear glazing, raised body-color roof, B pillars.
 roof=1.52 if not suv else 1.77;rear=-1.29;front=1.18;topRear=-.84 if suv else -.64;topFront=.62;windowWidth=w*.82;roofWidth=w*.65
 cabin=[(rear,-windowWidth,belt+.01),(front,-windowWidth,belt+.01),(topFront,-roofWidth,roof),(topRear,-roofWidth,roof),(rear,windowWidth,belt+.01),(front,windowWidth,belt+.01),(topFront,roofWidth,roof),(topRear,roofWidth,roof)]
 mesh(col,name+' curved tinted glasshouse',cabin,[(0,1,2,3),(4,7,6,5),(1,5,6,2),(0,3,7,4)],glass)
 rounded_box(col,name+' painted roof',((topRear+topFront)/2,0,roof+.016),(topFront-topRear+.08,2*roofWidth+.07,.055),.024,paint)
 for sign in (-1,1):
  y=sign*windowWidth;rounded_box(col,name+' b-pillar',(0.06,sign*(roofWidth+windowWidth)/2,(belt+roof)/2),(.105,.035,roof-belt),.01,black)
  for x in (-.45,.66):
   rounded_box(col,name+' slim exterior door handle',(x,sign*(w*.99),belt-.10),(.15,.026,.028),.007,hub)
  rounded_box(col,name+' side mirror',(.78,sign*(w+.093),belt+.15),(.18,.20,.10),.035,paint)
  for x in (-wheelX,wheelX):wheel(col,x,sign*w*.91,r,r,black,hub)
  rounded_box(col,name+' headlamp',(L/2-.045,sign*w*.57,belt-.18),(.065,.42,.13),.025,white)
  rounded_box(col,name+' tail lamp',(-L/2+.045,sign*w*.57,belt-.15),(.065,.40,.135),.024,red)
 rounded_box(col,name+' dark front grille',(L/2-.035,0,belt-.32),(.07,.88,.17),.026,dark)
 rounded_box(col,name+' rear dark bumper insert',(-L/2+.04,0,belt-.40),(.065,.98,.09),.025,black)
 return col
def bus(name,illuminated=True):
 col=bpy.data.collections.new(name);paint=material(name+' warm white bus body',(.65,.68,.66),.40,.16);trim=material(name+' muted red lower panel',(.38,.027,.025),.36,.18);glass=material(name+' dark glass',(.022,.037,.046),.20,.19);black=material(name+' rubber and wheel wells',(.01,.013,.014),.76);hub=material(name+' wheel metal',(.27,.29,.30),.34,.72);white=material(name+' warm headlamp',(.94,.88,.73),.26,0,3.2 if illuminated else 0);red=material(name+' rear lamp',(.50,.02,.01),.28,0,1.8 if illuminated else 0)
 rounded_box(col,name+' long white body',(0,0,1.75),(10.3,2.45,2.55),.24,paint);rounded_box(col,name+' rounded roof',(0,0,3.13),(10.08,2.44,.34),.17,paint);rounded_box(col,name+' deep red base',(0,0,.75),(10.25,2.48,.65),.16,trim)
 for sign in (-1,1):
  for x in np.linspace(-4.2,4.2,7):
   rounded_box(col,name+' individual side window',(x,sign*1.239,2.19),(1.22,.055,1.07),.065,glass)
  for x in (-3.4,3.4):wheel(col,x,sign*1.16,.49,.49,black,hub,.27)
  rounded_box(col,name+' front white lamp',(5.19,sign*.81,.91),(.06,.37,.22),.04,white);rounded_box(col,name+' rear red lamp',(-5.19,sign*.84,.99),(.06,.27,.34),.04,red)
 rounded_box(col,name+' sweeping front windshield',(5.17,0,2.29),(.065,2.17,1.15),.09,glass);rounded_box(col,name+' rear window',(-5.17,0,2.26),(.065,2.10,1.05),.07,glass);return col
