"""Reversible regional appearance candidate. Smooth sky directional colors
fit from actual source-only sky samples, not a photographic backdrop. Static
river-water optical material uses nonperiodic broad and fine surface noise;
neither wave heights nor illumination are claimed as measured."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(water=True,variant=1):
    assert variant in (1,2,3)
    s=bpy.context.scene
    world=s.world.copy();world.name='2004 original corridor source directional dusk candidate';s.world=world;world.use_nodes=True;nt=world.node_tree;N,L=nt.nodes,nt.links
    O=next(q for q in N if q.type=='OUTPUT_WORLD' and q.is_active_output);prior=O.inputs['Surface'].links[0].from_socket
    def math(op,a,b=None):
        n=N.new('ShaderNodeMath');n.operation=op
        if isinstance(a,(int,float)):n.inputs[0].default_value=a
        else:L.new(a,n.inputs[0])
        if b is not None:
            if isinstance(b,(int,float)):n.inputs[1].default_value=b
            else:L.new(b,n.inputs[1])
        return n.outputs[0]
    T=N.new('ShaderNodeTexCoord');V=N.new('ShaderNodeVectorMath');V.operation='SCALE';V.inputs[3].default_value=-1;L.new(T.outputs['Normal'],V.inputs[0])
    S=N.new('ShaderNodeSeparateXYZ');L.new(V.outputs[0],S.inputs[0]);x,y,z=S.outputs
    u=math('ADD',math('DIVIDE',math('ARCTAN2',y,x),2*np.pi),.5)
    v=math('ADD',math('DIVIDE',math('ARCSINE',math('MAXIMUM',z,0)),np.pi),.5)
    C=N.new('ShaderNodeCombineXYZ');L.new(u,C.inputs[0]);L.new(v,C.inputs[1])
    I=N.new('ShaderNodeTexImage');I.image=bpy.data.images.load(str(R/'original-corridor-dusk-sky-fit-private.png'),check_existing=True);I.image.pack();I.extension='REPEAT';I.interpolation='Linear';L.new(C.outputs[0],I.inputs[0])
    bg=N.new('ShaderNodeBackground');L.new(I.outputs['Color'],bg.inputs[0]);bg.inputs['Strength'].default_value=1.0
    lp=N.new('ShaderNodeLightPath');fac=math('MAXIMUM',lp.outputs['Is Camera Ray'],lp.outputs['Is Glossy Ray']);mix=N.new('ShaderNodeMixShader');L.new(fac,mix.inputs[0]);L.new(prior,mix.inputs[1]);L.new(bg.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],O.inputs['Surface'])
    records=[]
    if water:
        D=json.load(open(R/'original-corridor-water-appearance-fit-private.json'));rgb=np.asarray(D['medianRGB']);linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
        # Source target is image-space, not albedo. Start with a conservative
        # dark gray-blue body tone and allow scene illumination/reflection.
        m=bpy.data.materials.new('2004 original corridor nonperiodic dusk river trial');m.use_nodes=True;nt=m.node_tree;N,L=nt.nodes,nt.links;P=N.get('Principled BSDF');P.inputs['Base Color'].default_value=tuple(np.clip(linear*(.54 if variant==1 else .73),0,1))+ (1.,);P.inputs['Roughness'].default_value=.31 if variant==1 else .17;P.inputs['IOR'].default_value=1.333
        if P.inputs.get('Specular IOR Level'):P.inputs['Specular IOR Level'].default_value=.48 if variant==1 else .60
        if P.inputs.get('Metallic'):P.inputs['Metallic'].default_value=0.
        G=N.new('ShaderNodeNewGeometry')
        def noise(scale,stretch,detail):
            V=N.new('ShaderNodeVectorMath');V.operation='MULTIPLY';V.inputs[1].default_value=stretch;L.new(G.outputs['Position'],V.inputs[0]);Q=N.new('ShaderNodeTexNoise');Q.inputs['Scale'].default_value=scale;Q.inputs['Detail'].default_value=detail;Q.inputs['Roughness'].default_value=.63;Q.inputs['Distortion'].default_value=.35;L.new(V.outputs[0],Q.inputs[0]);return Q.outputs['Fac']
        broad=noise(.9,(1.6,.65,1.),3);fine=noise(5.5,(1.1,2.1,1.),3)
        B=N.new('ShaderNodeBump');B.inputs['Strength'].default_value=.20 if variant==1 else .43;B.inputs['Distance'].default_value=.035;L.new(broad,B.inputs['Height']);F=N.new('ShaderNodeBump');F.inputs['Strength'].default_value=.28 if variant==1 else .41;F.inputs['Distance'].default_value=.012;L.new(B.outputs['Normal'],F.inputs['Normal']);L.new(fine,F.inputs['Height']);L.new(F.outputs['Normal'],P.inputs['Normal'])
        ramp=N.new('ShaderNodeMapRange');ramp.inputs['From Min'].default_value=0;ramp.inputs['From Max'].default_value=1;ramp.inputs['To Min'].default_value=.23 if variant==1 else .10;ramp.inputs['To Max'].default_value=.39 if variant==1 else .25;L.new(fine,ramp.inputs[0]);L.new(ramp.outputs[0],P.inputs['Roughness'])
        if variant==3:
            # Deliberately nonperiodic water texture. The observed dusk water has
            # narrow, mostly transverse dark/light streaks; the source does not
            # establish wave speed, height or a particular current direction.
            # Material coordinates remain in the shared Blender world, so this
            # detail does not slide with the camera.
            streak=noise(1.5,(.23,2.9,1.),3)
            micro=noise(4.2,(.45,2.5,1.),2)
            nr=N.new('ShaderNodeMapRange');nr.inputs['To Min'].default_value=.68;nr.inputs['To Max'].default_value=1.28;L.new(streak,nr.inputs[0])
            base=N.new('ShaderNodeRGB');base.outputs[0].default_value=tuple(np.clip(linear*.73,0,1))+(1.,)
            mixc=N.new('ShaderNodeMixRGB');mixc.blend_type='MULTIPLY';mixc.inputs[0].default_value=1.;L.new(base.outputs[0],mixc.inputs[1]);L.new(nr.outputs[0],mixc.inputs[2]);L.new(mixc.outputs[0],P.inputs['Base Color'])
            rb=N.new('ShaderNodeBump');rb.inputs['Strength'].default_value=.56;rb.inputs['Distance'].default_value=.028;L.new(streak,rb.inputs['Height']);L.new(F.outputs['Normal'],rb.inputs['Normal'])
            rm=N.new('ShaderNodeBump');rm.inputs['Strength'].default_value=.35;rm.inputs['Distance'].default_value=.009;L.new(micro,rm.inputs['Height']);L.new(rb.outputs['Normal'],rm.inputs['Normal']);L.new(rm.outputs['Normal'],P.inputs['Normal'])
            rr=N.new('ShaderNodeMapRange');rr.inputs['To Min'].default_value=.15;rr.inputs['To Max'].default_value=.31;L.new(streak,rr.inputs[0]);L.new(rr.outputs[0],P.inputs['Roughness'])
        for name in ('2004 public-map north scenic water','1691 separate physical trial water datum'):
            q=bpy.data.objects.get(name)
            if q is None or q.type!='MESH':continue
            q.data=q.data.copy();old=[x.name if x else None for x in q.data.materials];q.data.materials.clear();q.data.materials.append(m)
            records.append(dict(name=name,oldMaterials=old,vertexCount=len(q.data.vertices),newMaterial=m.name))
        assert records, 'no verified candidate water surface'
        ripple=bpy.data.objects.get('2004 supported near-river geometric ripple pilot')
        if ripple is not None:
            if variant==1:
                ripple.hide_render=True
                records.append(dict(name=ripple.name,visibleBefore=True,hiddenTrial=True,vertexCount=len(ripple.data.vertices)))
            else:
                # The ripple mesh also covers near-bank water. Preserve its
                # footprint, flatten only its regular height perturbation and
                # use the same material as the continuous river surface.
                ripple.data=ripple.data.copy();verts=ripple.data.vertices;raw=np.empty(len(verts)*3,np.float32);verts.foreach_get('co',raw);raw=raw.reshape(-1,3)
                M=np.asarray(ripple.matrix_world);V=raw@M[:3,:3].T+M[:3,3];z=V[:,2];median=float(np.median(z));rng=float(np.ptp(z))
                assert rng<1.0, 'not a bounded ripple-only horizontal surface'
                V[:,2]=median;raw=(V-M[:3,3])@np.linalg.inv(M[:3,:3]).T;verts.foreach_set('co',raw.astype(np.float32).ravel());ripple.data.update()
                ripple.data.materials.clear();ripple.data.materials.append(m)
                records.append(dict(name=ripple.name,footprintPreserved=True,flattenedHeightRangeM=rng,vertexCount=len(verts)))
    return dict(variant=variant,viewTransform=s.view_settings.view_transform,look=s.view_settings.look,exposure=s.view_settings.exposure,water=records,limits='Source directional sky camera/glossy candidate; old diffuse illumination preserved. Nonperiodic water optical approximation in regional temporary scene only.')
