"""Lightweight actual OBJ geometry preview and route diagram. Not photoreal."""
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json
from pathlib import Path
P=Path(__file__).resolve().parent
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font=ImageFont.truetype(FONT,20);small=ImageFont.truetype(FONT,14);title=ImageFont.truetype(FONT,25)
mat=json.load(open(P/'materials.json'))
def mesh(path):
    v=[];f=[];c=[];m='stone'
    for line in path.read_text().splitlines():
        p=line.split()
        if not p:continue
        if p[0]=='v':v.append([float(x) for x in p[1:]])
        elif p[0]=='usemtl':m=p[1]
        elif p[0]=='f':f.append([int(x.split('/')[0])-1 for x in p[1:]]);c.append(m)
    return np.array(v),f,c
def render(name,view,w=1160,h=440):
    v,faces,ms=mesh(P/(name+'-+0.00.obj'))
    forward=np.asarray(view,dtype=float);forward/=np.linalg.norm(forward)
    right=np.cross([0,1,0],forward);right/=np.linalg.norm(right);up=np.cross(forward,right)
    uv=np.column_stack([v@right,v@up]);depth=v@forward
    lo=uv.min(0);hi=uv.max(0);scale=min((w-45)/(hi[0]-lo[0]),(h-60)/(hi[1]-lo[1]));uv=(uv-(hi+lo)/2)*scale+[w*.5,h*.5];uv[:,1]=h-uv[:,1]
    rgbbuf=np.full((h,w,3),[147,163,169],dtype=np.uint8)
    zbuf=np.full((h,w),-1e30,dtype=float)
    light=np.array([-.45,.8,-.35]);light/=np.linalg.norm(light)
    for i,f in enumerate(faces):
        normal=np.cross(v[f[1]]-v[f[0]],v[f[2]]-v[f[0]]);ln=np.linalg.norm(normal)
        if ln<1e-10:continue
        shade=.65+.35*abs(float(normal@light)/ln)
        c=np.clip(np.array(mat[ms[i]]['baseColorCandidate'])*shade,0,1)
        rgb=(np.power(c,1/1.65)*255).astype(np.uint8)
        for j in range(1,len(f)-1):
            q=[f[0],f[j],f[j+1]];pts=uv[q];zz=depth[q]
            xl=max(0,int(np.floor(pts[:,0].min())));xh=min(w-1,int(np.ceil(pts[:,0].max())))
            yl=max(0,int(np.floor(pts[:,1].min())));yh=min(h-1,int(np.ceil(pts[:,1].max())))
            if xl>xh or yl>yh:continue
            a,b=pts[1]-pts[0],pts[2]-pts[0];det=a[0]*b[1]-a[1]*b[0]
            if abs(det)<1e-10:continue
            xx,yy=np.meshgrid(np.arange(xl,xh+1)+.5,np.arange(yl,yh+1)+.5)
            xx-=pts[0,0];yy-=pts[0,1]
            u=(xx*b[1]-yy*b[0])/det;v0=(yy*a[0]-xx*a[1])/det
            d0=zz[0]+u*(zz[1]-zz[0])+v0*(zz[2]-zz[0])
            zs=zbuf[yl:yh+1,xl:xh+1];rs=rgbbuf[yl:yh+1,xl:xh+1]
            m=(u>=-1e-7)&(v0>=-1e-7)&(u+v0<=1+1e-7)&(d0>zs)
            zs[m]=d0[m];rs[m]=rgb
    im=Image.fromarray(rgbbuf)
    return im
def plan(k,w=1160,h=320):
    r=json.load(open(P/'report.json'))['geometry'][k][2];dep=np.array(r['departure']['route']);arr=np.array(r['arrival']['route']);roller=r['rollerX'];x0=12+(19.3 if k=='jinling' else 16.7)-.6;x1=dep[-1,0]
    im=Image.new('RGB',(w,h),(231,238,240));d=ImageDraw.Draw(im);scale=min((w-65)/(x1+3.3),(h-55)/13.2)
    def pt(x,z):return (45+(x+2)*scale,h*.5+z*scale)
    def rect(x0,x1,z0,z1,fill):d.rectangle([pt(x0,z0),pt(x1,z1)],fill=fill,outline=(94,102,107))
    rect(-2,12,-6.3,6.3,(166,171,172));rect(12,roller,-3.65,-1.35,(136,121,103));rect(12,roller,1.85,4.15,(136,121,103))
    if k=='jinling':
        rect(roller,x1-3.85,-4.1,-.9,(154,140,126));rect(roller,x1-3.85,1.4,4.6,(154,140,126));rect(x1-3.85,x1,-5.8,5.8,(154,140,126))
    else:rect(x0,x1,-5.8,5.8,(154,157,155))
    for points,color in [(dep,(0,104,183)),(arr,(190,93,31))]:
        xy=[pt(x,z) for x,y,z in points];d.line(xy,fill=color,width=4)
        for x,y in xy:d.ellipse((x-3,y-3,x+3,y+3),fill=color)
    d.text((10,8),'UNREGISTERED STREET',font=small,fill=(30,30,30));d.text((w-190,8),'BOAT GATE CANDIDATE',font=small,fill=(30,30,30))
    d.text((15,h-20),'Blue: provisional departure flow   Orange: provisional arrival flow   |   local plan, not geographical as-built alignment',font=small,fill=(35,47,49))
    return im
im=Image.new('RGB',(1180,1660),(249,249,248));d=ImageDraw.Draw(im);d.text((14,9),'Dongjin boarding modules • independent authored geometry only',fill=(20,25,30),font=title)
for n,k,offset in [(0,'jinling',48),(1,'dongchang',858)]:
    d.text((15,offset),('Jinling: 14 Oct 2026 site structure reference (lane assignment unverified)' if n==0 else 'Dongchang: 2017/2022 archival archetype; 2026 replacement unverified'),font=font,fill=(20,25,30))
    im.paste(render(k,[.7,.48,1]),(10,offset+28));im.paste(plan(k),(10,offset+466))
im.save(P/'passenger-flow-geometry-preview.jpg',quality=92)
