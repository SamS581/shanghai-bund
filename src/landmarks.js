import * as THREE from 'three';
const cube=new THREE.BoxGeometry(1,1,1);
const mat=(c,r=.7,m=0)=>new THREE.MeshStandardMaterial({color:c,roughness:r,metalness:m});
const trim=mat(0xbeb9ab), recess=mat(0x303a3d,.52,.09), frame=mat(0x555c57,.7,.1), copper=mat(0x436660,.46,.25), roof=mat(0x9a9c93), cream=mat(0xe8e0c6), hand=mat(0x303638), darkStone=mat(0x96978d);
function box(g,x,y,z,w,h,d,m){const o=new THREE.Mesh(cube,m);o.position.set(x,y,z);o.scale.set(w,h,d);g.add(o);return o}
function cylinder(g,x,y,z,r1,r2,h,m,s=16){const o=new THREE.Mesh(new THREE.CylinderGeometry(r1,r2,h,s),m);o.position.set(x,y,z);g.add(o);return o}
function frontEdge(ring){
 let best;
 for(let i=0;i<ring.length;i++){
  let a=ring[i],b=ring[(i+1)%ring.length];if(a[1]>b[1])[a,b]=[b,a];
  const x=(a[0]+b[0])/2,z=(a[1]+b[1])/2,dx=b[0]-a[0],dz=b[1]-a[1],len=Math.hypot(dx,dz);
  if(len<8||dz/len<.8)continue;
  // Strongly prefer the east-facing, longest frontage rather than the rear.
  const score=x+Math.min(30,len)*.25;
  if(!best||score>best.score)best={x,z,len,angle:Math.atan2(dx,dz),score};
 }
 if(best){
  const dx=Math.sin(best.angle),dz=Math.cos(best.angle),projections=[];
  // OSM sometimes splits a single straight street-facing wall into several edges.
  for(const [x,z] of ring){const vx=x-best.x,vz=z-best.z;if(Math.abs(vx*dz-vz*dx)<.85)projections.push(vx*dx+vz*dz)}
  if(projections.length>=2){const lo=Math.min(...projections),hi=Math.max(...projections),mid=(lo+hi)/2;best.x+=mid*dx;best.z+=mid*dz;best.len=hi-lo;}
 }
 return best;
}
function plane(g,width,height,stone){
 const geo=new THREE.PlaneGeometry(width,height);const uv=geo.attributes.uv;
 for(let i=0;i<uv.count;i++)uv.setXY(i,uv.getX(i)*width/3.5,uv.getY(i)*height/3.5);
 const o=new THREE.Mesh(geo,stone);o.rotation.y=Math.PI/2;o.position.set(.12,height/2,0);g.add(o);
}
function window(g,z,y,w,h,arch=false){
 box(g,.19,y,z,.23,h+.36,w+.38,trim);
 box(g,.33,y,z,.10,h,w,recess);
 box(g,.4,y,z,.09,h,.055,frame);
 box(g,.4,y,z,.09,.055,w,frame);
 box(g,.41,y-h/2-.16,z,.48,.22,w+.5,trim);
 if(arch){const o=new THREE.Mesh(new THREE.CircleGeometry(w/2,20,0,Math.PI),recess);o.rotation.y=Math.PI/2;o.position.set(.42,y+h/2,z);g.add(o)}
}
function column(g,z,base,h,r,x=1.3){
 box(g,x,base+.18,z,r*2.6,.36,r*2.6,trim);
 cylinder(g,x,base+h/2,z,r*.82,r,h,trim,20);
 // Ringed capital and plinth catch highlights in oblique views.
 cylinder(g,x,base+.37,z,r*1.17,r*1.17,.26,trim);
 cylinder(g,x,base+h-.2,z,r*1.18,r*.82,.38,trim);
 box(g,x,base+h+.18,z,r*2.35,.36,r*2.35,trim);
}
function cornice(g,y,w,depth=.9){box(g,.2,y,0,depth,.36,w,trim);box(g,.3,y+.33,0,depth+.25,.28,w+.25,trim);}
function pediment(g,x,z,base,w,h){
 const shape=new THREE.Shape();shape.moveTo(-w/2,0);shape.lineTo(w/2,0);shape.lineTo(0,h);shape.closePath();
 const o=new THREE.Mesh(new THREE.ExtrudeGeometry(shape,{depth:.5,bevelEnabled:true,bevelThickness:.12,bevelSize:.12,bevelSegments:1}),trim);o.rotation.y=Math.PI/2;o.position.set(x,base,z);g.add(o);
 box(g,x+.22,base, z,.9,.4,w+.6,trim);
}
function dome(g,x,y,z,r){
 cylinder(g,x,y+2,z,r*.9,r,4,trim,48);
 for(let i=0;i<16;i++){const a=i*Math.PI/8;cylinder(g,x+Math.cos(a)*r*.91,y+2,z+Math.sin(a)*r*.91,.22,.27,3.8,trim,8);}
 const o=new THREE.Mesh(new THREE.SphereGeometry(r,48,24,0,Math.PI*2,0,Math.PI/2),roof);o.scale.y=.78;o.position.set(x,y+4,z);g.add(o);
 cylinder(g,x,y+4+r*.78+1,z,1.1,1.4,2,trim);cylinder(g,x,y+4+r*.78+2.8,z,.07,.08,3.4,hand,8);
}
function clockTower(g,x,y,z){
 box(g,x,y+7,z,12,14,12,darkStone);
 for(let i=0;i<4;i++){const a=i*Math.PI/2,side=new THREE.Group();side.position.set(x+Math.cos(a)*6.05,y,z-Math.sin(a)*6.05);side.rotation.y=a;g.add(side);for(let n=-2;n<=2;n++){box(side,.12,7,n*2.0,.25,11,.32,trim);if(n<2)box(side,.14,7,n*2+1,.15,7.5,1.05,recess);}box(side,.17,1.5,0,.5,.5,12.2,trim);box(side,.17,12.8,0,.5,.6,12.2,trim);}
 corniceTower(g,x,y+14,z,12.8);
 box(g,x,y+19,z,10.4,10,10.4,trim);
 for(let i=0;i<4;i++){
  const angle=i*Math.PI/2,local=new THREE.Group();local.position.set(x+Math.cos(angle)*5.25,y+19.7,z-Math.sin(angle)*5.25);local.rotation.y=angle;g.add(local);
  const dial=new THREE.Mesh(new THREE.CircleGeometry(2.7,64),cream);dial.rotation.y=Math.PI/2;local.add(dial);dial.position.x=.03;
  const ring=new THREE.Mesh(new THREE.TorusGeometry(2.74,.12,8,64),hand);ring.rotation.y=Math.PI/2;ring.position.x=.08;local.add(ring);
  for(let n=0;n<12;n++){let theta=n*Math.PI/6;let tick=box(local,.12,Math.cos(theta)*2.25,Math.sin(theta)*2.25,.15,.28,.08,hand);tick.rotation.x=theta;}
  let a=box(local,.16,.6,-.2,.1,1.6,.11,hand);a.rotation.x=-.32;let b=box(local,.18,.13,.78,.1,.12,1.7,hand);b.rotation.x=-.16;
  box(local,.09,4.0,0,.35,.35,7.6,trim);
 }
 corniceTower(g,x,y+24.5,z,11.2);
 cylinder(g,x,y+27,z,3.3,4.4,5,trim,8);
 cylinder(g,x,y+31.8,z,1.3,3.3,4.6,darkStone,16);
 cylinder(g,x,y+34.4,z,.9,1.3,.7,trim);
 cylinder(g,x,y+36.3,z,.08,.1,3.7,hand,8);
}
function corniceTower(g,x,y,z,w){box(g,x,y,z,w,.7,w,trim);box(g,x,y+.52,z,w-.5,.34,w-.5,darkStone);}
export const landmarkBodyHeights={'178407318':40,'178407325':30,'177998986':48};
export function addLandmark(scene,b,stone,night=false,facadeMaps=null){
 if(night){
  trim.emissive.setHex(0xe2aa69);trim.emissiveIntensity=.2;
  recess.emissive.setHex(0x72512a);recess.emissiveIntensity=.38;
  darkStone.emissive.setHex(0xc18b4c);darkStone.emissiveIntensity=.16;
  cream.emissive.setHex(0xffd69b);cream.emissiveIntensity=1.1;
  copper.emissive.setHex(0x184f43);copper.emissiveIntensity=.45;
 }

 const e=frontEdge(b.ring);if(!e)return;
 const g=new THREE.Group();g.position.set(e.x,0,e.z);g.rotation.y=e.angle;scene.add(g);
 const w=e.len,customs=b.id==='178407318',hsbc=b.id==='178407325';
 const height=landmarkBodyHeights[b.id];
 plane(g,w,height,stone);
 const photo=!night&&(customs?facadeMaps?.customs:hsbc?facadeMaps?.hsbc:facadeMaps?.peace);
 const textureBase=.7;
 if(photo){
  const material=new THREE.MeshStandardMaterial({map:photo,roughness:.88,metalness:0,color:0xffffff});
  const panel=new THREE.Mesh(new THREE.PlaneGeometry(w,height-textureBase),material);panel.rotation.y=Math.PI/2;panel.position.set(.2,(height+textureBase)/2,0);g.add(panel);
 }
 const bays=customs?7:hsbc?17:7,spacing=w/bays;
 const floors=customs?7:hsbc?6:9,base=customs?7:hsbc?5:6;
 for(let i=0;i<bays;i++){const z=-w/2+(i+.5)*spacing;
  for(let f=0;f<floors;f++){
   const y=base+((height-base-4)/floors)*(f+.45);
   if(!photo||y<textureBase-.8)window(g,z,y,spacing*(customs?.47:hsbc?.42:.52),Math.min(3.5,(height-base-4)/floors*.62),f===0&&!hsbc);
  }
  if(!photo&&(!hsbc||i<5||i>11))box(g,.37,(height+base)/2,-w/2+i*spacing,.47,height-base-.6,.42,trim);
 }
 cornice(g,base-1,w);cornice(g,height-2.5,w);cornice(g,height,w);
 box(g,.35,1.1,0,.7,2.2,w,trim);
 if(customs){
   for(let i=0;i<4;i++)column(g,(i-1.5)*3.25,1,8,0.66,1.7);
   box(g,1.1,9.5,0,3.1,.8,13.5,trim);box(g,.39,3.7,0,.11,5,4.3,recess);
   // 79.2 m total architectural height, 5.4 m clock face.
   box(g,-9,35,0,19,10,22,darkStone);
   clockTower(g,-9,40,0);
 }else if(hsbc){
   const centerWidth=w*(photo?.235:.35);
   for(let i=0;i<6;i++)column(g,(i-2.5)*centerWidth/6,photo?8:5,photo?14:16,.75,1.4);
   cornice(g,22,centerWidth+2,2);
   if(!photo)pediment(g,1.1,0,22.4,centerWidth+2,4.0);
   box(g,-11,32,0,23,4,23,darkStone);
   if(photo&&facadeMaps?.hsbcCrown){const panel=new THREE.Mesh(new THREE.PlaneGeometry(w*.17,5.8),new THREE.MeshStandardMaterial({map:facadeMaps.hsbcCrown,roughness:.88}));panel.rotation.y=Math.PI/2;panel.position.set(.65,32.9,0);g.add(panel);}

   dome(g,-11,34,0,10.2);
 }else{
   if(!photo)for(let i=-1;i<=1;i++)window(g,i*5.2,3.3,3.25,4.8,true);
   for(let j=0;j<3;j++)box(g,-8,48+3*j,0,22-4*j,3.4,22-4*j,trim);
   const p=new THREE.Mesh(new THREE.ConeGeometry(10.4,16,4),copper);p.position.set(-8,65,0);p.rotation.y=Math.PI/4;g.add(p);
   box(g,-8,74.5,0,3.6,3,3.6,darkStone);cylinder(g,-8,77.7,0,.06,.06,3.4,hand,8);
 }
  return g;
}
