"""Physical entrance candidates for the Dongjin ferry, based on licensed 2022
reference imagery and mapped route/footprint anchors. No embedded photo textures."""
from pathlib import Path
import json, math, sys, hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent; ROOT=P.parent
sys.path.insert(0,str(ROOT/'ferry-boarding-connection-prototype-1555'))
from build import Mesh, NODE, WAY, O, xyz, unit, norm, inside, signed_area
REFS=json.loads((ROOT/'licensed-reference-1495/references-1495-public.json').read_text())
FLOOR=2.0 # same synthetic water-datum vertical elevation as previous shore hinge
MATS={
 'stone':([.56,.54,.51],.76,.0,0),'stoneLight':([.72,.70,.66],.73,0,0),'grout':([.23,.23,.22],.91,0,0),
 'concrete':([.55,.55,.54],.85,0,0),'grayMetal':([.36,.40,.42],.35,.65,0),'aluminum':([.58,.59,.59],.32,.8,0),
 'darkTrim':([.05,.06,.07],.42,.65,0),'steel':([.55,.57,.58],.24,.82,0),'window':([.18,.29,.35],.16,0,.7),
 'skyGlass':([.22,.39,.53],.1,.12,.65),'blueSign':([.015,.095,.61],.37,.03,0),'orangeBand':([.88,.20,.025],.46,0,0),
 'whiteLetter':([.94,.94,.91],.5,0,0),'black':([.025,.025,.025],.58,.02,0),'red':([.52,.04,.03],.48,0,0),
 'warmLamp':([1,.91,.68],.3,0,0),'screen':([.04,.10,.19],.19,0,0),'door':([.15,.075,.045],.55,0,0),
 'cedar':([.39,.20,.09],.6,0,0),'paving':([.55,.54,.52],.9,0,0)}
def write_mtl():
    with (P/'terminals.mtl').open('w') as f:
        for n,(c,r,m,tr) in MATS.items():
            f.write(f'newmtl {n}\nKd {c[0]} {c[1]} {c[2]}\nKs {m*.5+.1} {m*.5+.1} {m*.5+.1}\nNs {max(2,(1-r)*128):.3f}\nd {1-tr*.7}\n')
            if tr:f.write('Ni 1.45\nillum 4\n')
            if n=='warmLamp':f.write('Ke .9 .7 .4\n')
    (P/'materials.json').write_text(json.dumps({n:{'baseColorLinearCandidate':c,'roughness':r,'metallic':m,'transmission':tr,**({'emissionStrengthCandidate':2.0} if n=='warmLamp' else {})}for n,(c,r,m,tr)in MATS.items()},indent=2))
class Terminal:
    def __init__(self,name,origin,x,z):
        self.name=name;self.o=np.asarray(origin);self.x=np.asarray(x);self.z=np.asarray(z);self.M=Mesh();self.solids=[];self.signs=[]
    def world(self,p):
        s,y,t=p;return xyz(self.o+self.x*s+self.z*t,FLOOR+y)
    def local(self,p):
        d=p-self.o;return np.array([d@self.x,d@self.z])
    def box(self,name,s0,s1,t0,t1,y0,y1,mat,collision=False):
        if s1-s0<1e-7 or t1-t0<1e-7 or y1-y0<1e-7:return
        a=[self.world((s,y,t))for s,y,t in [(s0,y0,t0),(s1,y0,t0),(s1,y1,t0),(s0,y1,t0),(s0,y0,t1),(s1,y0,t1),(s1,y1,t1),(s0,y1,t1)]]
        fs=[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
        if np.linalg.det(np.column_stack([self.x,self.z]))<0:fs=[p[::-1]for p in fs]
        self.M.part(name,mat,a,fs)
        if collision:self.solids.append((name,s0,s1,t0,t1,y0,y1))
    def beam(self,name,a,b,w,h,mat,collision=False):
        self.M.beam(name,self.world(a),self.world(b),w,h,mat)
        if collision:self.solids.append((name,min(a[0],b[0])-w/2,max(a[0],b[0])+w/2,min(a[2],b[2])-w/2,max(a[2],b[2])+w/2,min(a[1],b[1])-h/2,max(a[1],b[1])+h/2))
    def rail(self,name,x,t0,t1):
        for h in [.50,1.04]:self.beam(name,(x,h,t0),(x,h,t1),.038,.038,'steel',True)
        for t in np.linspace(t0,t1,math.ceil((t1-t0)/1.1)+1):self.beam(name,(x,.02,t),(x,1.05,t),.046,.046,'steel',True)
    def portal(self,name,s0,s1,t,lintel=2.65,wallTop=3.4,mat='stone'):
        self.box(name,s0-.17,s0,t-.08,t+.12,0,lintel,mat,True)
        self.box(name,s1,s1+.17,t-.08,t+.12,0,lintel,mat,True)
        self.box(name,s0-.17,s1+.17,t-.08,t+.12,lintel,wallTop,mat,True)
    def tiledwall(self,name,x0,x1,y0,y1,t0,t1,dx=1.1,dy=.48,mat='stone'):
        self.box(name,x0,x1,t0+.018,t1,y0,y1,'grout',True)
        for a in np.arange(x0,x1,dx):
            for b in np.arange(y0,y1,dy):
                self.box(name,a+.006,min(a+dx,x1)-.006,t0,t0+.017,b+.006,min(b+dy,y1)-.006,mat)
    def panegrid(self,name,x0,x1,y0,y1,t,nx,ny,mat='window'):
        for a,b in zip(np.linspace(x0,x1,nx+1)[:-1],np.linspace(x0,x1,nx+1)[1:]):
            for c,d in zip(np.linspace(y0,y1,ny+1)[:-1],np.linspace(y0,y1,ny+1)[1:]):
                self.box(name,a+.018,b-.018,t-.01,t+.02,c+.018,d-.018,mat)
        for x in np.linspace(x0,x1,nx+1):self.box(name,x-.024,x+.024,t-.035,t+.045,y0,y1,'darkTrim')
        for y in np.linspace(y0,y1,ny+1):self.box(name,x0,x1,t-.035,t+.045,y-.024,y+.024,'darkTrim')
        if y0<1.95:self.solids.append((name,x0,x1,t-.03,t+.03,y0,y1))
    def tiles(self,name,s0,s1,t0,t1):
        self.box(name,s0,s1,t0,t1,-.12,-.015,'grout')
        for i,s in enumerate(np.arange(s0,s1,.60)):
            for j,t in enumerate(np.arange(t0,t1,.60)):
                self.box(name,s+.004,min(s+.6,s1)-.004,t+.004,min(t+.6,t1)-.004,-.014,0,'stoneLight' if (i+j*3)%19==0 else 'paving')
    def text(self,text,center,y,height,t,cn=True,maxw=None):
        # Geometry from an openly licensed Noto glyph raster, not rendered
        # image textures. One shallow rectangular solid per horizontal run.
        fp='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
        font=ImageFont.truetype(fp,64,index=2)
        bbox=font.getbbox(text);im=Image.new('L',(bbox[2]-bbox[0]+2,bbox[3]-bbox[1]+2));ImageDraw.Draw(im).text((1-bbox[0],1-bbox[1]),text,font=font,fill=255)
        arr=np.asarray(im)>127;h,w=arr.shape;scale=height/h
        if maxw and w*scale>maxw:scale=maxw/w
        s0=center-w*scale/2; yy=y-h*scale/2
        for i,row in enumerate(arr):
            q=np.where(np.diff(np.r_[False,row,False]))[0]
            for a,b in zip(q[::2],q[1::2]):
                self.box('letter',s0+a*scale,s0+b*scale,t-.004,t,yy+(h-i-1)*scale,yy+(h-i)*scale,'whiteLetter')
        self.signs.append({'text':text,'centerLocal': [center,y,t],'candidateHeightM':h*scale})
    def sign(self,name,s0,s1,t,y0,y1,cn,en):
        self.box(name,s0,s1,t-.08,t+.01,y0,y1,'blueSign')
        self.box(name,s0,s1,t-.085,t-.08,y0,y0+.10,'orangeBand')
        w=s1-s0;c=(s0+s1)/2
        self.text(cn,c,y0+.62*(y1-y0),.43,t-.085,maxw=w-.24)
        self.text(en,c,y0+.27*(y1-y0),.20,t-.085,maxw=w-.24)
    def gatebank(self,center,t,clear=1.75,approachSlope=0.):
        # open central lane; no closed gate geometry across walk candidate.
        for side in [-1,1]:
            s=center+side*(clear/2+.17)
            self.box('fare_reader',s-.17,s+.17,t-.43,t+.43,0,1.04,'steel',True)
            self.box('reader_top',s-.14,s+.14,t-.34,t+.12,1.04,1.12,'black',True)
            self.box('reader_screen',s-.105,s+.105,t-.30,t-.11,1.12,1.132,'screen',True)
        for side in [-1,1]:
            a=max(.15,t-2.1);b=t-.48;xx=center+side*(clear/2+.1)
            for h in [.5,1.04]:self.beam('queue_rail',(xx+approachSlope*(a-t),h,a),(xx+approachSlope*(b-t),h,b),.038,.038,'steel')
            # Rotate rail collision proxy into small segments (rather than its broad AABB).
            n=math.ceil((b-a)/.1)
            for lo,hi in zip(np.linspace(a,b,n+1)[:-1],np.linspace(a,b,n+1)[1:]):
                q,r=xx+approachSlope*(lo-t),xx+approachSlope*(hi-t)
                self.solids.append(('queue_rail',min(q,r)-.024,max(q,r)+.024,lo-.024,hi+.024,.05,1.05))
            for z in np.linspace(a,b,math.ceil((b-a)/1.1)+1):self.beam('queue_rail',(xx+approachSlope*(z-t),.02,z),(xx+approachSlope*(z-t),1.05,z),.046,.046,'steel',True)
    def kiosk(self,s,t):
        # 2026 TICKETS+ functional ATM-like terminal; exact housing not verified.
        self.box('kiosk_base',s-.42,s+.42,t-.31,t+.31,0,.16,'darkTrim',True)
        self.box('kiosk_case',s-.35,s+.35,t-.24,t+.24,.16,1.8,'grayMetal',True)
        self.box('kiosk_screen',s-.26,s+.26,t-.25,t-.24,.97,1.55,'screen',True)
        self.box('kiosk_payment',s-.12,s+.12,t-.26,t-.25,.75,.9,'black',True)
        self.text('TICKETS+',s,1.68,.15,t-.25,maxw=.59)
    def verify(self,path):
        # Fixed-width plan test against authored box/rail colliders in occupied vertical band.
        # Includes endpoints and mapped corner anchors; no collision with prior hinge plane.
        ns=0;closest=1e6
        for a,b in zip(path,path[1:]):
            a=self.local(a);b=self.local(b);d=b-a;side=unit(np.array([-d[1],d[0]]))
            for k in np.linspace(0,1,math.ceil(norm(d)/.10)+1):
                for lateral in [-.675,0.,.675]:
                    p=a+(b-a)*k+side*lateral;ns+=1
                    for name,s0,s1,t0,t1,y0,y1 in self.solids:
                        if y1<.05 or y0>=1.95:continue
                        dist=math.hypot(max(s0-p[0],0,p[0]-s1),max(t0-p[1],0,p[1]-t1))
                        closest=min(closest,dist)
                        assert dist>.025,(self.name,name,p.tolist(),lateral,dist)
        return {'pathSampleCount':ns,'minimumSampleToColliderM':closest,'testedLateralOffsetsM':[-.675,0,.675],'heightBandM':[.05,1.95]}
    def finish(self):
        out=P/(self.name+'.obj');self.M.write(out);out.write_text(out.read_text().replace('mtllib berth.mtl','mtllib terminals.mtl'))
        return {'obj':out.name,'vertices':len(self.M.v),'faces':len(self.M.f),'signs':self.signs,'originXZ':self.o.tolist(),'rightDirectionXZ':self.x.tolist(),'depthDirectionXZ':self.z.tolist()}
def west():
    p=NODE['530696825'];v=unit(NODE['7113796778']-NODE['1720950795']);u=np.array([-v[1],v[0]])
    T=Terminal('jinling-terminal',NODE['10050169347'],-v,u)
    hinge=T.local(NODE['10289543491']);depth=hinge[1]-.55
    # no independent mapped west building shell; this is under-promenade
    # facade reconstruction only, not extrapolated above ground.
    x0,x1=-10.8,10.2;front=.7
    T.tiles('west_stone_floor',x0,x1,front,hinge[1])
    # Low concrete soffit and large jointed stone cladding above entrances.
    T.box('promenade_soffit',x0,x1,front-1.4,depth,3.4,3.68,'concrete')
    T.tiledwall('upper_stone_panels',x0,x1,3.68,5.65,front-1.39,front-.98,1.14,.42)
    # Central ferry portal framed by adjacent shuttered cruise bay and
    # ticket booth windows seen in the 2022 photo.
    T.portal('ferry_opening',-2.7,2.7,front,2.75,3.4)
    T.tiledwall('left_cruise_bay',x0,-2.95,0,2.72,front,front+.25)
    # Rolled shutter slats and neighboring factual sign.
    for y in np.arange(.14,2.55,.13):T.box('closed_cruise_shutter',-9.8,-3.25,front-.03,front+.015,y,y+.08,'darkTrim')
    T.box('cruise_sign',x0,-2.95,front-.05,front+.02,2.78,3.39,'black')
    T.text('黄浦江游览',-6.8,3.16,.27,front-.06,maxw=6.2);T.text('RIVER CRUISE',-6.8,2.93,.15,front-.06,maxw=6.3)
    T.sign('jinling_bilingual',-2.7,2.7,front-.02,2.86,3.37,'金陵东路渡口','JINLING RD. (E) PIER')
    T.tiledwall('booth_lower',2.95,8.8,0,1.02,front,front+.24)
    T.panegrid('booth_glazing',2.95,8.8,1.02,2.73,front,3,2)
    T.box('booth_signband',2.95,8.8,front,front+.12,2.76,3.4,'blueSign')
    T.text('轮渡服务',5.85,3.08,.28,front-.012,maxw=5.4)
    T.tiledwall('east_side_pier',8.8,9.05,0,3.4,front,front+.24)
    # Interior passage and visible ribbed ceiling; exit to independent hinge.
    for lr in [-1,1]:
        x=lr*2.95;T.box('passage_wall',x-.12,x+.12,front+.25,depth,0,3.35,'stone',True)
    for s in np.arange(-2.70,2.75,.24):T.box('ceiling_slat',s,s+.06,front+.2,depth,3.19,3.26,'darkTrim')
    for z in np.arange(front+1.1,depth-1,.97):T.box('recessed_lamp',-.12,.12,z,z+.37,3.16,3.19,'warmLamp')
    center=float(T.local(NODE['10050169347'])[0]);T.gatebank(center,4.2,1.8)
    T.kiosk(3.7,1.6)
    path=[NODE[i]for i in ['8440881680','10050169347','10289543491']]
    test=T.verify(path);return T.finish()|{'test':test,'mappedRouteNodes':['8440881680','10050169347','10289543491'],'buildingFootprint':'unmapped under-promenade facade approximation','candidateExtentM':[x0,x1,front,depth],'hingeLocalXZ':hinge.tolist()}
def east():
    # Exact mapped footprint approximately rectangular (corners differ <4mm).
    # Land-facing frontage at the shore approach: image-right is north.
    x=unit(NODE['93791175']-NODE['93791243']);u=np.array([-x[1],x[0]])
    if np.dot(u,NODE['93791282']-NODE['93791175'])<0:u=-u
    T=Terminal('dongchang-terminal',NODE['8836021737'],x,u)
    poly=np.array([NODE[i]for i in WAY['10639412'][:-1]]);local=np.array([T.local(q)for q in poly]);x0,x1=local[:,0].min(),local[:,0].max();depth=local[:,1].max()
    # Floor slabbing uses exact mapped footprint, not enlarged bounding box.
    T.M.slab('exact_OSM_footprint_floor',poly,FLOOR-.016,.16,'paving')
    # True tiled floor surfaces above the existing slab, clipped to footprint rectangle.
    T.tiles('tiled_interior',x0+.006,x1-.006,0.006,depth-.006)
    # Separate left Dongfu portal, center historic tenant doorway, right Dongjin.
    # Archival tenant identity and pandemic notices intentionally not carried forward.
    T.portal('dongfu_opening',-29.8,-22.5,0,2.75,3.4)
    T.portal('dongjin_opening',-3.1,5.4,0,2.75,3.4)
    for a,b in [(x0,-30.0),(-22.3,-15.5),(-6.7,-3.3),(5.6,x1)]:
        T.tiledwall('stone_divider',a,b,0,3.4,0,.22,1.1,.55)
    T.box('tenant_door_dark',-15.5,-6.7,.025,.08,0,2.7,'black',True)
    for a,b in [(-15.5,-15.24),(-6.96,-6.7)]:T.box('tenant_red_jamb',a,b,-.04,.09,0,2.78,'red',True)
    T.box('tenant_red_lintel',-15.5,-6.7,-.04,.09,2.70,2.92,'red')
    T.box('tenant_wood_canopy',-15.5,-6.7,-.8,.07,3.00,3.34,'cedar')
    T.sign('dongfu_bilingual',-30.0,-22.3,-.02,2.94,3.50,'东昌路渡口 · 复兴东路方向','DONG CHANG ROAD PIER')
    T.sign('dongjin_bilingual',-3.3,5.6,-.02,2.94,3.50,'东昌路渡口 · 金陵东路方向','DONG CHANG ROAD PIER')
    # Photograph's distinctive curtain wall and horizontal aluminum sunscreen.
    T.panegrid('curtainwall',-15.4,x1,3.58,7.15,0,15,4,'skyGlass')
    T.box('louver_back',x0,-14.9,.38,.49,3.53,8.45,'darkTrim')
    for y in np.arange(3.54,8.46,.115):T.box('horizontal_sunshade',x0,-14.9,-.10,.26,y,y+.065,'aluminum')
    # A restrained provisionally sized shaft is visible above the louvers;
    # reference crops off its top. Do not claim actual tower height.
    T.box('shaft_candidate',-25.,-15.9,2.4,6.8,8.43,11.5,'concrete')
    T.box('roof_slab',x0,x1,.05,depth,7.16,7.42,'concrete')
    for s in np.arange(-14.8,x1,1.6):T.beam('parapet_post',(s,7.42,.15),(s,8.48,.15),.047,.047,'steel')
    for y in [7.95,8.45]:T.beam('parapet_rail',(-14.8,y,.15),(x1,y,.15),.042,.042,'steel')
    # Shallow glass canopy over entries with real diagonal metal brackets.
    for a,b in [(x0,-15.6),(-6.7,x1)]:
        T.box('canopy_glass',a,b,-1.18,.02,3.49,3.53,'skyGlass')
        for s in np.arange(a+.45,b-.1,1.45):T.beam('canopy_bracket',(s,3.1,.03),(s,3.49,-1.10),.065,.08,'aluminum')
    # Interior, rear apertures align exactly to separate mapped Dongjin and
    # Dongfu approaches. Internal partition kept clear of the route's bend.
    T.box('side_wall_n',x1-.19,x1,0,depth,0,7.15,'stone',True)
    T.box('side_wall_s',x0,x0+.19,0,depth,0,7.15,'stone',True)
    T.box('inner_partition',-7.1,-6.9,.2,depth-.1,0,3.2,'concrete',True)
    T.portal('rear_dongjin',.2,6.0,depth,2.75,3.4)
    T.portal('rear_dongfu',-29.8,-22.5,depth,2.75,3.4)
    for a,b in [(x0,-30.1),(-22.3,0),(6.2,x1)]:T.box('rear_wall',a,b,depth-.14,depth+.02,0,3.45,'stone',True)
    T.box('inner_ceiling',-6.9,x1,.05,depth,3.23,3.38,'concrete')
    for z in np.arange(1,depth,1.2):
        T.box('hall_light',2.0,2.5,z,z+.3,3.20,3.23,'warmLamp')
    center=T.local(NODE['8496648808'])[0]
    T.gatebank(center,4.69,1.95,center/4.69) # queue follows mapped diagonal route
    T.kiosk(7.4,1.4)
    # Exterior land-side bridge approach to prior fixed hinge. Its actual
    # slab dimensions/height unknown. Walkable strip follows mapped path.
    q0=NODE['8836021740'];q1=NODE['8836021741'];d=unit(q1-q0);w=np.array([-d[1],d[0]])*1.5
    strip=np.array([q0+w,q0-w,q1-w,q1+w]);T.M.slab('approach_to_fixed_hinge',strip,FLOOR,.12,'concrete')
    path=[NODE[i]for i in ['8836021737','8496648808','8836021740','8836021741']]
    test=T.verify(path)
    test['mappedFootprintAreaM2']=abs(signed_area(poly));test['extentRectAreaM2']=(x1-x0)*depth
    return T.finish()|{'test':test,'mappedRouteNodes':['8836021737','8496648808','8836021740','8836021741'],'buildingFootprint':'https://www.openstreetmap.org/way/10639412','footprintXZ':poly.tolist(),'candidateExtentM':[x0,x1,0,depth],'hingeLocalXZ':T.local(q1).tolist()}
def main():
    write_mtl()
    r={q['key']:{k:q[k]for k in ['sourcePage','license','licenseURL','creatorCredit','date','sha256','role']}for q in REFS['sources']if q['key']in ['ferry_west_entry','ferry_east_entry']}
    for k in r:assert hashlib.sha256((ROOT/'licensed-reference-1495'/f'{k}.jpg').read_bytes()).hexdigest()==r[k]['sha256']
    d={'sources':r,'currentSources':['https://wsb.sh.gov.cn/ywdt/gzjx/20261030/4474e7f71aea4539b2ad77d866c7bde8.html','https://xw.shnu.edu.cn/1b/02/c23061a858882/page.htm','https://m.thepaper.cn/newsDetail_forward_33333157'],
      'currentFacts':['TICKETS+ international service terminals implemented at both Dongjin piers October 1, 2026; supports foreign card payments and multilingual interface. Current exact housing and placement not established.','2026 official Huangpu reporting confirms card/code/coin turnstiles. Current precise bank count, width and physical layout unverified.'],
      'originWGS84':O,'syntheticFloorY':FLOOR,'west':west(),'east':east(),
      'limits':['2022 photographs only constrain entrance appearance; all 2026 replacement-pontoon geometry separate. West unmapped under-promenade facade approximation; east exact mapped plan, not surveyed elevation.','No copyrighted logo/textures or photographs embedded. Authored bilingual place/route labels; archived pandemic notices and tenant branding omitted. Glyph geometry uses Noto Sans CJK, SIL Open Font License.','No photorealistic renders, structural/operating certification, modern interior dimensions or verified night gate operation. Clearance checks sample proxy colliders, not physics engine.']}
    (P/'report.json').write_text(json.dumps(d,indent=2))
if __name__=='__main__':main()
