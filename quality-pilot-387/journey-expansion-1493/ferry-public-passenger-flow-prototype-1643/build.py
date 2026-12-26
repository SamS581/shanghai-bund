"""Isolated historical-photo-informed ferry passenger boarding archetypes.

This is NOT an as-surveyed 2026 terminal, not a confirmed map-space connection,
and not an engineering gangway design. Local X points waterward, Y up,
Z transverse. No photo pixels embedded.
"""
from pathlib import Path
import json, math, hashlib, importlib.util
import numpy as np
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent
def unit(a):return a/np.linalg.norm(a)
def norm(a):return np.linalg.norm(a)
class Mesh:
    def __init__(self): self.v=[]; self.f=[]
    def part(self,name,material,v,f):
        i=len(self.v);self.v.extend(v);self.f.extend((name,material,tuple(i+j+1 for j in q))for q in f)
    def beam(self,name,a,b,w,h,mat):
        # Oriented rectangular beam with local vertical normal.
        d=b-a; u=unit(d); v=unit(np.array([-u[2],0,u[0]])) if norm(u[[0,2]])>1e-9 else np.array([1.,0.,0.])
        q=np.cross(v,u);v*=w/2;q*=h/2
        vv=[p+s*v+t*q for p in (a,b)for s,t in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        self.part(name,mat,vv,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
    def rail(self,name,a,b,h=1.1):
        up=np.array([0,h,0])
        for level in [.5,1.0]:self.beam(name,a+up*level,b+up*level,.045,.045,'rail')
        n=max(1,math.ceil(norm(b-a)/1.5))
        for i in range(n+1):
            p=a+(b-a)*i/n;self.beam(name,p,p+up,.05,.05,'rail')
    def write(self,path):
        with open(path,'w') as f:
            f.write('mtllib berth.mtl\n# geometry-only authored prototype; shared X east Y up Z south\n')
            for v in self.v:f.write('v %.7f %.7f %.7f\n'%tuple(v))
            prev=None
            for name,m,indices in self.f:
                if (name,m)!=prev:f.write(f'g {name}\nusemtl {m}\n');prev=(name,m)
                f.write('f '+' '.join(map(str,indices))+'\n')
    def material(self):return len(self.v),len(self.f)
DECK=.84
WATER=-2.0                 # synthetic datum, shared with previous model via offset only
R=.675                      # test radius, not a regulatory standard
HEIGHT=1.95
BRIDGE_W=2.3
TIMES=[-1.5,-.75,0,.75,1.5] # synthetic tide perturbations
MATS={
 'paving':(.47,.49,.49,.84,.02), 'light_paving':(.54,.55,.55,.86,.02), 'joint':(.22,.24,.25,.93,0),
 'stone':(.52,.54,.53,.81,0), 'steel':(.30,.33,.34,.42,.78), 'stainless':(.64,.66,.68,.27,.83),
 'darksteel':(.12,.14,.15,.47,.63), 'deck':(.36,.36,.35,.85,.10), 'antislip':(.23,.25,.26,.91,.15),
 'rubber':(.05,.06,.06,.94,0), 'blue':(.025,.12,.44,.49,.15), 'roof':(.19,.23,.26,.55,.39),
 'white':(.91,.91,.88,.53,0), 'screen':(.05,.09,.13,.22,.04), 'red':(.66,.035,.03,.55,.02),
 'green':(.03,.29,.13,.58,0),'maroon':(.30,.075,.043,.61,.28),'wood':(.34,.19,.13,.84,0),'lightwood':(.43,.24,.15,.79,0),'blue_canopy':(.16,.42,.50,.6,.14),'gray_panel':(.34,.40,.42,.62,.16),'waterline':(.5,.075,.043,.62,.13),'cream':(.8,.78,.64,.65,0),'warm':(.96,.86,.68,.36,0),'orange':(.86,.26,.02,.55,0)}
def write_materials():
    materials={}
    with open(P/'passenger-flow.mtl','w') as f:
        for k,(r,g,b,rough,metal) in MATS.items():
            f.write(f'newmtl {k}\nKd {r} {g} {b}\nKs {.08+metal*.35} {.08+metal*.35} {.08+metal*.35}\nNs {(1-rough)*100:.3f}\n')
            if k in ['warm','red','green']:f.write('Ke .13 .08 .03\n')
            materials[k]={'baseColorCandidate':[r,g,b],'roughness':rough,'metallic':metal,'emissionCandidate':1.6 if k=='warm' else 0}
    (P/'materials.json').write_text(json.dumps(materials,indent=2))
def norm(a):return np.linalg.norm(a)
def xyz(x,y,z):return np.array([x,y,z],dtype=float)
def point_segment_distance(p,a,b):
    d=b-a;t=np.clip(np.dot(p-a,d)/max(float(d@d),1e-12),0,1)
    return float(norm(p-a-t*d))
class Model:
    def __init__(self,name,tide,L):
        self.name=name;self.tide=tide;self.L=L;self.M=Mesh();self.obs=[];self.signs=[]
        self.y=WATER+DECK+tide
        # one rigid bridge per pedestrian lane; width is independently authored.
        self.rlen=math.hypot(L,WATER+DECK)
        self.roller=12+math.sqrt(self.rlen**2-self.y**2)
        self.pontoon0=12+L-.6;self.pontoon1=12+L+9
    def box(self,name,x0,x1,y0,y1,z0,z1,mat,check=False,phase='all'):
        v=[xyz(x,y,z) for x,y,z in [(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)]]
        self.M.part(name,mat,v,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
        if check:self.obs.append({'name':name,'box':(x0,x1,y0,y1,z0,z1),'phase':phase})
    def beam(self,n,a,b,w,h,mat):
        self.M.beam(n,np.array(a,dtype=float),np.array(b,dtype=float),w,h,mat)
    def rail(self,name,a,b,railmat='stainless',h=1.08):
        a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
        for height in [.52,h]:
            self.beam(name,a+[0,height,0],b+[0,height,0],.035,.035,railmat)
        for t in np.linspace(0,1,max(1,math.ceil(norm(b-a)/1.25))+1):
            v=a+t*(b-a);self.beam(name,v,v+[0,h+.01,0],.049,.049,railmat)
        self.obs.append({'name':name,'segment':(a,b),'radius':.04,'height':h+.04,'phase':'all'})
    def stone_floor(self):
        self.box('lower_threshold_slab',-2,12,-.18,-.009,-6.3,6.3,'joint')
        for i,x in enumerate(np.arange(-2,12,.48)):
            for j,z in enumerate(np.arange(-6.3,6.3,.48)):
                self.box('granite_tile',x+.003,min(x+.48,12)-.003,-.01,0,z+.003,min(z+.48,6.3)-.003,'light_paving' if (i+3*j)%19==0 else 'paving')
        # Under-promenade concrete ceiling, not a geographic level claim.
        if self.name=='jinling':
            self.box('under_promenade_candidate',-.6,10.5,2.95,3.22,-6.3,6.3,'stone')
            for x in np.arange(.2,10.4,1.7):
                self.box('ceiling_light',x,x+.68,2.89,2.94,-.44,.44,'warm')
        # Side walls keep a real passage enclosure, open thresholds at both ends.
        for z in [-6.25,6.1]:self.box('terminal_side',-.6,10.6,0,2.75,z,z+.15,'stone',True)
    def text(self,name,txt,x,y,z,height,maxw,mat='white'):
        font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',50,index=2)
        bbox=font.getbbox(txt);im=Image.new('L',(bbox[2]-bbox[0]+2,bbox[3]-bbox[1]+2));ImageDraw.Draw(im).text((1-bbox[0],1-bbox[1]),txt,font=font,fill=255)
        arr=np.asarray(im)>127;h,w=arr.shape;scale=min(height/h,maxw/w)
        yy=y-h*scale/2;z0=z-w*scale/2
        # upstream-facing, orientation across local z. Use independent shallow glyph geometry.
        for i,row in enumerate(arr):
            q=np.where(np.diff(np.r_[False,row,False]))[0]
            for a,b in zip(q[::2],q[1::2]):self.box(name,x-.004,x,yy+(h-i-1)*scale,yy+(h-i)*scale,z0+a*scale,z0+b*scale,mat)
        self.signs.append({'text':txt,'centerXYZ':[x,y,z],'heightM':h*scale})
    def sign(self,txt,subtitle,x,y,z,w):
        self.box('blue_sign',x,x+.08,y-.25,y+.25,z-w/2,z+w/2,'blue')
        self.box('orange_band',x-.008,x,y-.25,y-.21,z-w/2,z+w/2,'orange')
        self.text('letter',txt,x-.01,y+.07,z,.18,w-.16)
        self.text('letter',subtitle,x-.01,y-.115,z,.105,w-.16)
    def kiosk(self):
        # Viewed exact 26 Oct 2026 government photo: cream recessed facade,
        # dark red rounded perimeter, large portrait screen plus narrower ATM
        # screen/payment terminal, tiny blue scalloped shade. Artwork/logos
        # are omitted; location in this local plan and all sizes are estimates.
        self.box('ticket_service_plinth',1.62,2.22,0,.12,4.3,6.04,'darksteel',True)
        self.box('ticket_service_panel',1.68,2.18,.12,2.30,4.34,6.00,'cream',True)
        for zl,zh in [(4.30,4.39),(5.95,6.04)]:
            self.box('ticket_service_red_border',1.61,1.7,.12,2.3,zl,zh,'maroon',True)
        for ya,yb in [(.12,.22),(2.21,2.30)]:
            self.box('ticket_service_red_border',1.61,1.7,ya,yb,4.30,6.04,'maroon',True)
        self.box('ticket_header',1.60,1.68,1.97,2.16,4.46,5.88,'warm')
        self.text('ticket_machine_letter','TICKETS+',1.595,2.066,5.14,.13,1.35,'darksteel')
        self.box('portrait_service_screen_frame',1.55,1.68,.27,1.78,4.56,5.18,'darksteel',True)
        self.box('portrait_service_screen',1.549,1.555,.72,1.67,4.60,5.14,'screen')
        self.box('receipt_slot',1.545,1.551,.54,.58,4.69,5.03,'steel')
        self.box('atm_payment_frame',1.46,1.68,.75,1.71,5.26,5.63,'darksteel',True)
        self.box('atm_touchscreen',1.455,1.465,1.23,1.56,5.3,5.59,'screen')
        for i in range(3):
            self.box('atm_reader_detail',1.452,1.46,.88+i*.08,.91+i*.08,5.31,5.59,'stainless')
        # Narrow independently authored miniature awning. No brands, QR
        # artwork or practical payment information.
        self.box('little_awning',1.45,1.69,1.83,1.94,4.48,5.80,'blue')
        for z in np.arange(4.48,5.79,.16):
            v=[xyz(1.45,1.83,z),xyz(1.45,1.83,min(z+.16,5.80)),xyz(1.45,1.76,min(z+.08,5.8))]
            self.M.part('awning_scallop','blue',v,[(0,1,2),(2,1,0)])
    def station_queue(self):
        for n,x0,x1,z in [('queue_outer',-.8,6.55,-5.50),('queue_divider1',-.8,4.46,-3.50),('queue_divider2',2.18,6.55,-1.50),('queue_outer',-.8,9.9,.50),('queue_exit_side',6.55,9.9,-1.5)]:
            self.rail(n,xyz(x0,0,z),xyz(x1,0,z))
        self.rail('queue_turn',xyz(6.55,0,-5.5),xyz(6.55,0,-1.5))
        self.rail('queue_turn',xyz(.04,0,-3.5),xyz(.04,0,-1.5))
        # Separate side exit path; the exact current lane count is unknown.
        self.rail('arrival_side_rail',xyz(-1,0,2.0),xyz(11,0,2.0))
        self.rail('arrival_side_rail',xyz(-1,0,4.05),xyz(11,0,4.05))
        # 2022 source has fare-control assemblies and QR/reader stands.
        for z0,z1 in [(-1.5,-1.32),(.32,.5)]:
            self.box('fare_gate_body',8.25,8.95,0,1.02,z0,z1,'stainless',True)
            self.box('fare_gate_top',8.3,8.9,1.02,1.10,z0,z1,'darksteel',True)
            self.box('fare_reader_screen',8.31,8.49,1.101,1.112,z0+.025,z1-.025,'screen')
            self.box('fare_reader_indicator',8.22,8.25,.85,.98,z0+.025,z1-.025,'green')
        self.sign('东金线','DONGJIN FERRY',6.95,2.48,-.5,2.65)
        self.sign('出口','EXIT',.45,2.48,3.02,1.7)
        self.kiosk()
    def bridge(self,center,covered=False):
        a=xyz(12,0,center);b=xyz(self.roller,self.y,center);d=b-a
        # Top surface must interpolate precisely between shore and roller;
        # no tilted beam top displacement or overlapping plateau at the roller.
        vv=[p+[0,h,z] for p in (a,b) for h,z in [(-.16,-BRIDGE_W/2),(0,-BRIDGE_W/2),(0,BRIDGE_W/2),(-.16,BRIDGE_W/2)]]
        self.M.part('rigid_sloping_deck','wood' if self.name=='jinling' else 'deck',vv,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
        if self.name=='jinling':
            for t in np.linspace(.015,.985,max(4,math.ceil(self.L/.14))):
                p=a+d*t
                self.beam('plank_joint',p+[0,.002,-1.12],p+[0,.002,1.12],.007,.004,'darksteel')
        for side in [-1,1]:
            ao=a+[0,0,side*BRIDGE_W/2];bo=b+[0,0,side*BRIDGE_W/2]
            self.rail('gangway_guard',ao,bo,'maroon' if self.name=='jinling' else 'darksteel')
            if self.name=='jinling':
                for t in np.linspace(0,1,math.ceil(self.L/.115)+1):
                    p=ao+d*t
                    self.beam('red_brown_vertical_picket',p+[0,.08,0],p+[0,1.04,0],.036,.036,'maroon')
                self.beam('gray_lower_gangway_side',ao+[0,-.30,0],bo+[0,-.30,0],.055,.56,'gray_panel')
            for h in [-.38,.83]:self.beam('gangway_chord',ao+[0,h,0],bo+[0,h,0],.095,.14,'darksteel')
            # Archival Jinling open plate truss had alternating diagonal members.
            n=max(4,math.ceil(self.L/1.85))
            for i in range(n):
                p=ao+d*i/n;q=ao+d*(i+1)/n
                h0,h1=(-.33,.83) if i%2==0 else (.83,-.33)
                self.beam('gangway_diagonal',p+[0,h0,0],q+[0,h1,0],.075,.11,'steel')
        if self.name=='jinling':
            if center<0:
                self.white_arch(a,b)
            else:
                self.canopy('west_curved_blue_roof_candidate',a,b,1.35,2.45,.39)
        # Anti-slip ribs thin enough to remain below route test height.
        for t in np.linspace(.04,.96,max(4,math.ceil(self.L/.55))):
            p=a+d*t;self.beam('deck_antislip_rib',p+[0,.006,-.95],p+[0,.006,.95],.025,.009,'antislip')
        for q in [a,b]:
            self.beam('transition_threshold',q+[0,.008,-1.10],q+[0,.008,1.10],.5,.016,'stainless')
        if covered:
            self.canopy('bridge_canopy',a,b,1.25,2.35,.62)
    def white_arch(self,a,b):
        # Actual 14 Oct 2026 worksite: white open arch-shaped top truss
        # spanning a neighboring red-railed walk. Exact lane destination
        # and current physical dimensions not established.
        d=b-a;n=max(4,math.ceil(self.L/2.2));w=1.31
        for i in range(n+1):
            p=a+i/n*d
            for side in [-1,1]:
                q=p+[0,0,side*w]
                self.beam('white_arch_side',q+[0,.35,0],q+[0,2.40,0],.086,.086,'white')
                self.obs.append({'name':'white_arch_support','box':(q[0]-.05,q[0]+.05,q[1]+.35,q[1]+2.4,q[2]-.05,q[2]+.05),'phase':'all'})
                if i<n:
                    p2=q+d/n
                    y0,y1=(.45,2.4) if i%2==0 else (2.4,.45)
                    self.beam('white_arch_diagonal',q+[0,y0,0],p2+[0,y1,0],.078,.078,'white')
            for j in range(10):
                z0=-w+2*w*j/10;z1=-w+2*w*(j+1)/10
                self.beam('white_arch_cross',p+[0,2.4+.38*math.sqrt(max(0,1-(z0/w)**2)),z0],p+[0,2.4+.38*math.sqrt(max(0,1-(z1/w)**2)),z1],.083,.083,'white')
        for z in [-w,0,w]:
            yy=2.4 if z else 2.78
            self.beam('white_arch_longitudinal',a+[0,yy,z],b+[0,yy,z],.091,.091,'white')
    def canopy(self,n,a,b,halfwidth,eave,rise):
        # Segment curved steel roof as strip faces; central blue canopy was
        # documented on 2017 Dongchang waiting-area photo, not verified today.
        nsec=18;v=[]
        for p in [a,b]:
            for j in range(nsec+1):
                t=-1+2*j/nsec
                v.append(p+[0,eave+rise*math.sqrt(max(0,1-t*t)),t*halfwidth])
        faces=[(i,i+1,i+1+nsec+1,i+nsec+1) for i in range(nsec)]
        self.M.part(n,'blue_canopy' if self.name=='jinling' else 'roof',v,faces+[f[::-1] for f in faces])
        # Blue curved fascia above clear eave, seen on archival east pontoon.
        for p in (a,b):
            vv=[p+[0,eave,-halfwidth]]+[p+[0,eave+rise*math.sqrt(max(0,1-(-1+2*j/nsec)**2)),(-1+2*j/nsec)*halfwidth] for j in range(1,nsec+1)]
            self.M.part(n+'_fascia','blue',vv,[(0,j,j+1) for j in range(1,len(vv)-1)]+[(j+1,j,0) for j in range(1,len(vv)-1)])
        for u in np.linspace(0,1,max(3,math.ceil(norm(b-a)/2.3))+1):
            p=a+(b-a)*u
            for lr in [-1,1]:
                q=p+[0,0,lr*halfwidth]
                self.beam(n+'_support',q,q+[0,eave,0],.055,.055,'steel')
                self.obs.append({'name':n+'_support','box':(q[0]-.04,q[0]+.04,q[1],q[1]+eave,q[2]-.04,q[2]+.04),'phase':'all'})
            for j in range(nsec):
                t=-1+2*j/nsec;t1=-1+2*(j+1)/nsec
                self.beam(n+'_rib',p+[0,eave+rise*math.sqrt(max(0,1-t*t)),t*halfwidth],p+[0,eave+rise*math.sqrt(max(0,1-t1*t1)),t1*halfwidth],.035,.035,'steel')
    def pontoon(self):
        x0,x1=self.pontoon0,self.pontoon1;y=self.y
        # Oct 14 2026 photographs show a gap between two shore-facing
        # walkways linked at outer end by a dark cross-bridge/pontoon,
        # with red waterline. West uses this topological candidate. East
        # retains older broad-pontoon archetype where no current images exist.
        if self.name=='jinling':
            cross=x1-3.85
            strips=[(-4.1,-.90),(1.4,4.6)]
            def floating_rect(a,b,lo,hi):
                self.box('floating_hull',a,b,y-1.0,y-.14,lo,hi,'gray_panel')
                self.box('red_waterline',a,b,y-1.10,y-.95,lo,hi,'waterline')
                self.box('floating_deck',a,b,y-.14,y,lo,hi,'wood')
            floating_rect(cross,x1,-5.8,5.8)
            for lo,hi in strips:
                floating_rect(self.roller,cross,lo,hi)
                self.box('underside_at_roller_slot',x0,self.roller,y-1.0,y-.14,lo,hi,'gray_panel')
                for c in [-2.5,3]:
                    if lo<c<hi:
                        for q0,q1 in [(lo,c-BRIDGE_W/2),(c+BRIDGE_W/2,hi)]:
                            self.box('slot_margin_deck',x0,self.roller,y-.14,y,q0,q1,'wood')
                for z in [lo,hi]:self.rail('pontoon_rail',xyz(self.roller,y,z),xyz(cross,y,z),'maroon')
            for lo,hi in [(-5.8,-4.1),(-.9,1.4),(4.6,5.8)]:
                self.rail('cross_bridge_water_guard',xyz(cross,y,lo),xyz(cross,y,hi),'darksteel')
                # Open black rectangular truss on bridge side facing water.
                for h in [-.26,.92]:self.beam('cross_truss_chord',xyz(cross,y+h,lo),xyz(cross,y+h,hi),.065,.095,'darksteel')
                m=max(1,math.ceil((hi-lo)/1.25))
                for j in range(m):
                    z0=lo+(hi-lo)*j/m;z1=lo+(hi-lo)*(j+1)/m
                    q0,q1=(-.26,.92) if j%2==0 else (.92,-.26)
                    self.beam('cross_truss_diagonal',xyz(cross,y+q0,z0),xyz(cross,y+q1,z1),.06,.085,'darksteel')
        else:
            self.box('floating_hull',x0,x1,y-1.0,y-.14,-5.8,5.8,'darksteel')
            self.box('floating_deck',self.roller,x1,y-.14,y,-5.8,5.8,'deck')
            for lo,hi in [(-5.8,-2.5-BRIDGE_W/2),(-2.5+BRIDGE_W/2,3-BRIDGE_W/2),(3+BRIDGE_W/2,5.8)]:
                self.box('floating_deck_side_at_roller_slots',x0,self.roller,y-.14,y,lo,hi,'deck')
        # Shared boat-side gate at z=0. Separate departure/arrival streams
        # converge here only under the ferry unloading/boarding interlock.
        for a,b,z in [((x1-3.85 if self.name=='jinling' else x0),x1,-5.8),((x1-3.85 if self.name=='jinling' else x0),x1,5.8)]:
            self.rail('pontoon_longedge',xyz(a,y,z),xyz(b,y,z),'steel')
        for lo,hi in ([] if self.name=='jinling' else [(-5.8,-3.8),(-1.2,1.8),(4.2,5.8)]):
            self.rail('pontoon_shoreedge',xyz(x0,y,lo),xyz(x0,y,hi),'steel')
        for lo,hi in [(-5.8,-1.10),(1.10,5.8)]:
            self.rail('pontoon_boat_side',xyz(x1,y,lo),xyz(x1,y,hi),'steel')
        # Central curved-roof candidate reflects 2017 documented east
        # waiting shelter. Keep supports clear of all generated paths.
        if self.name=='dongchang':
            self.canopy('blue_waiting_shelter',xyz(x0+2.5,y,-.0),xyz(x1-2.5,y,0),4.8,2.45,.82)
        else:
            # Oct photo shows small white-roof booth at outer deck. Its
            # purpose, measured size and exact location are not determined.
            self.box('small_white_shelter_roof',x1-2.8,x1-.3,y+2.22,y+2.30,4.25,5.5,'white')
            for x in [x1-2.7,x1-.4]:
                for z in [4.33,5.42]:
                    self.beam('small_shelter_post',xyz(x,y,z),xyz(x,y+2.25,z),.05,.05,'steel')
                    self.obs.append({'name':'small_shelter_post','box':(x-.03,x+.03,y,y+2.25,z-.03,z+.03),'phase':'all'})
        for z in [-2.0,2.0]:self.box('rubber_fender',x1+.02,x1+.32,y-.8,y+.15,z-.36,z+.36,'rubber')
        self.box('board_gate_threshold',x1-.28,x1,y-.03,y+.015,-1.05,1.05,'stainless')
        # Closed barrier geometry intentionally emitted separately.
    def routes(self):
        x0,x1=self.pontoon0,self.pontoon1;y=self.y;r=self.roller
        dep=[xyz(*q) for q in [(-1.2,0,-4.5),(5.5,0,-4.5),(5.5,0,-2.5),(1.1,0,-2.5),(1.1,0,-.5),(10.85,0,-.5),(11.3,0,-2.5),(12,0,-2.5),(r,y,-2.5),(x0+2.5,y,-2.5),(x1-2.4,y,-2.5),(x1-1.2,y,0),(x1,y,0)]]
        arr=[xyz(*q) for q in [(x1,y,0),(x1-1.5,y,0),(x1-2.7,y,3),(x0+2.5,y,3),(r,y,3),(12,0,3),(11,0,3),(-1.2,0,3)]]
        return dep,arr
    def gate_barriers(self):
        # Render a separate closed-state mesh; open-state paths do not
        # collide with barrier. Both barriers rotate/withdraw in runtime.
        m=self.M;self.M=Mesh()
        self.box('fare_closed_flap',8.58,8.64,.78,1.03,-1.32,.32,'red')
        self.box('boat_closed_gate',self.pontoon1-.07,self.pontoon1-.015,self.y+.65,self.y+1.15,-1.1,1.10,'steel')
        self.M.write(P/f'{self.name}-closed-barriers-{self.tide:+.2f}.obj')
        out=P/f'{self.name}-closed-barriers-{self.tide:+.2f}.obj';out.write_text(out.read_text().replace('mtllib berth.mtl','mtllib passenger-flow.mtl'))
        self.M=m
    def verify(self,path):
        samples=0;min_dist=100.
        for a,b in zip(path,path[1:]):
            for p in [a+(b-a)*t for t in np.linspace(0,1,max(2,math.ceil(norm(b-a)/.06))+1)]:
                samples+=1
                for o in self.obs:
                    if 'box' in o:
                        x0,x1,y0,y1,z0,z1=o['box']
                        if y1<p[1]+.04 or y0>p[1]+HEIGHT:continue
                        d=math.hypot(max(x0-p[0],0,p[0]-x1),max(z0-p[2],0,p[2]-z1))
                    else:
                        a0,b0=o['segment']
                        if max(a0[1],b0[1])+o['height']<p[1]+.04 or min(a0[1],b0[1])>p[1]+HEIGHT:continue
                        d=point_segment_distance(p[[0,2]],a0[[0,2]],b0[[0,2]])-o['radius']
                    min_dist=min(min_dist,d)
                    if d<R:raise AssertionError((self.name,self.tide,o['name'],p.tolist(),d))
        return {'pathSamples':samples,'minimumClearRadiusM':min_dist,'requiredRadiusM':R}
    def surface_y(self,x,z):
        # Exact authored top-surface geometry (ignores <1.6cm anti-slip ribs).
        if -2-1e-8<=x<=12+1e-8 and -6.3<=z<=6.3:return 0.
        if 12-1e-8<=x<=self.roller+1e-8 and min(abs(z+2.5),abs(z-3))<=BRIDGE_W/2+1e-8:
            return self.y*(x-12)/(self.roller-12)
        if self.pontoon0<=x<=self.pontoon1+1e-8 and abs(z)<=5.8:
            if self.name=='jinling' and x<self.pontoon1-3.85-1e-8 and not (-4.1<=z<=-.9 or 1.4<=z<=4.6):return None
            if x>=self.roller-1e-8 or min(abs(z+2.5),abs(z-3))>=BRIDGE_W/2-1e-8:return self.y
        return None
    def verify_support(self,path):
        samples=0;maxerr=0.
        for a,b in zip(path,path[1:]):
            # Center + lateral strip; lateral chosen perpendicular to the
            # path except joins within the bridge, where strip is transverse.
            d=b-a;u=d[[0,2]];side=np.array([-u[1],u[0]])/norm(u)
            for t in np.linspace(0,1,max(2,math.ceil(norm(d)/.09))+1):
                p=a+t*d
                for l in [-R,0,R]:
                    q=p.copy();q[[0,2]]+=l*side
                    # At boat exit threshold, a different carrier provides
                    # forward support. Test only the local interior-side strip.
                    if q[0]>self.pontoon1+1e-8:continue
                    sy=self.surface_y(q[0],q[2]);assert sy is not None,(self.name,self.tide,q.tolist())
                    # Slanted lateral offsets on level slabs and corners must
                    # stay within 2cm of reference path grade.
                    err=abs(sy-q[1]);assert err<.02001,(self.name,self.tide,q.tolist(),sy)
                    maxerr=max(maxerr,err);samples+=1
        return {'supportSamples':samples,'maxProxyGradeMismatchM':maxerr}
    def run(self,write=True):
        self.stone_floor();self.station_queue();self.bridge(-2.5,self.name=='dongchang');self.bridge(3,False);self.pontoon()
        dep,arr=self.routes();a=self.verify(dep)|self.verify_support(dep);b=self.verify(arr)|self.verify_support(arr)
        # Exact connected endpoint geometry/grade in synthetic local space.
        assert self.roller>=self.pontoon0 and self.roller<self.pontoon0+1.5
        assert abs(math.hypot(self.roller-12,self.y)-self.rlen)<1e-9
        assert all(q[1]==self.y for q in dep[-4:]+arr[:4])
        data={'tideM':self.tide,'floatingDeckY':self.y,'rollerX':self.roller,'bridgeHorizontalSpanM':self.roller-12,'bridgePitchDeg':math.degrees(math.atan2(self.y,self.roller-12)),'rigidLengthM':self.rlen,'departure':{'route':np.array(dep).tolist(),**a},'arrival':{'route':np.array(arr).tolist(),**b}}
        if write:
            fn=P/f'{self.name}-{self.tide:+.2f}.obj';self.M.write(fn);fn.write_text(fn.read_text().replace('mtllib berth.mtl','mtllib passenger-flow.mtl').replace('shared X east Y up Z south','local X waterward Y up Z transverse; NOT georegistered'))
            self.gate_barriers();data.update(obj=fn.name,vertices=len(self.M.v),faces=len(self.M.f),signs=self.signs)
        return data

def main():
    write_materials();r={}
    for n,L in [('jinling',19.3),('dongchang',16.7)]:
        r[n]=[Model(n,t,L).run(write=t in [-1.5,0,1.5]) for t in TIMES]
    summary={'geometry':r,'units':'metres; local independent candidate datum','referenceOrigin':'Public terminal lower street threshold unregistered, x=-1.2. Outbound and inbound boat connector x=pontoon1. Actual station-side hinge not claimed.',
    'status':'geometry-only candidate, no true 2026 alignment, not approved for continuous traversal until source-measured lower connector exists',
    'authoredDimensions':{'queueLaneWidthM':2.0,'bridgeWidthM':BRIDGE_W,'bridgePlanLengthsM':[19.3,16.7],'waterY':WATER,'tideValidationM':TIMES,'minimumWalkRadiusM':R,'headHeightM':HEIGHT},
    'references':['sources.json'],'routeStates':['unregisteredStreetThreshold','queue','fareControl','waitingGangway','floatingPontoon','singleBoatConnector','sailing','arrivalsOnly','exitGangway','exitThreshold'],
    'rules':['A route from the actual raised Bund to the candidate public lower threshold is NOT inferred from OSM; opening by Signal Tower is observed but lower street connection is unresolved.','No access from upper waterfront railing directly into the ferry candidate.','Fare validation local simulation only; no real tickets purchased.','Boat gate disconnected during sailing, loading only after unloading.','Transit direction and dual-gangway module are archival-informed hypotheses, not current as-built or actual operator sequencing.','This is not structural or accessibility engineering.']}
    summary['verificationAggregate']={'routeSampleCount':sum(t[a]['pathSamples'] for ts in r.values() for t in ts for a in ['departure','arrival']),'lateralSupportSampleCount':sum(t[a]['supportSamples'] for ts in r.values() for t in ts for a in ['departure','arrival']),'minimumProxyRadiusM':min(t[a]['minimumClearRadiusM'] for ts in r.values() for t in ts for a in ['departure','arrival']),'logicalStateTestCount':None}
    summary['artifactChecksums']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(P.glob('*.obj'))}
    (P/'report.json').write_text(json.dumps(summary,indent=2))
    print({n:{'samples':sum(q['departure']['pathSamples']+q['arrival']['pathSamples'] for q in rr),'minRadius':min(min(q['departure']['minimumClearRadiusM'],q['arrival']['minimumClearRadiusM']) for q in rr),'maxPitch':max(abs(q['bridgePitchDeg']) for q in rr)} for n,rr in r.items()})
if __name__=='__main__':main()
