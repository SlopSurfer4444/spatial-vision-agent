"""Blender Python. Probe evaluated geometry in world units. Changes material in memory only."""
import bpy, csv, math
from mathutils.bvhtree import BVHTree
from mathutils import Vector

def collider(obj):
    dg=bpy.context.evaluated_depsgraph_get()
    ob=obj.evaluated_get(dg)
    me=ob.to_mesh()
    try:
        return BVHTree.FromPolygons([ob.matrix_world@v.co for v in me.vertices],
                                   [tuple(f.vertices) for f in me.polygons])
    finally:
        ob.to_mesh_clear()

def scan(tree, origin, step, ray, count, distance, span=5, jump=4):
    """Signed section curvature in inverse scene units. Blank gaps, rims and jumps."""
    d=Vector(ray).normalized()
    s=Vector(step)
    h=s.length
    if not (h>0 and d.length and abs(s.normalized().dot(d))<1e-5 and span>=1):
        raise ValueError('Require nonzero orthogonal vectors and positive span')
    points=[]
    for i in range(count):
        hit,_,_,t=tree.ray_cast(Vector(origin)+i*s,d,distance)
        points.append(t if hit is not None else None)
    for i,t in enumerate(points):
        angle=curvature=None
        if span<=i<count-span:
            q=points[i-span:i+span+1]
            if None not in q and max(abs(a-b) for a,b in zip(q,q[1:]))<=jump*h:
                # The measured ordinate increases towards the observer.
                a,b=(q[0]-t)/(span*h),(t-q[-1])/(span*h)
                angle=math.degrees(math.atan((a+b)/2))
                curvature=(b-a)/(span*h*(1+((a+b)/2)**2)**1.5)
        yield i, t, angle, curvature

def stripes(obj,direction=(0,.35,1),frequency=20.,phase=0.):
    """World-space reflection stripes. Return phase socket in radians."""
    if obj.type!='MESH': raise ValueError('Select a mesh')
    if obj.data.users>1: obj.data=obj.data.copy()
    m=bpy.data.materials.new('Reflection bands')
    m.use_nodes=True
    nd=m.node_tree.nodes
    nd.clear()
    link=m.node_tree.links.new
    def node(t,op=None):
        n=nd.new('ShaderNode'+t)
        if op:n.operation=op
        return n
    g=node('NewGeometry')
    r=node('VectorMath','REFLECT')
    link(g.outputs['Incoming'],r.inputs[0])
    link(g.outputs['Normal'],r.inputs[1])
    v=node('VectorMath','DOT_PRODUCT')
    link(r.outputs[0],v.inputs[0])
    v.inputs[1].default_value=Vector(direction).normalized()
    last=v.outputs['Value']
    for op,k in [('MULTIPLY',frequency),('ADD',phase),('SINE',0.),('MULTIPLY',3.),('ADD',.5)]:
        n=node('Math',op)
        link(last,n.inputs[0])
        n.inputs[1].default_value=k
        if op=='ADD' and 'socket' not in locals(): socket=n.inputs[1]
        last=n.outputs[0]
    n.use_clamp=True
    em=node('Emission')
    link(last,em.inputs[0])
    link(em.outputs[0],node('OutputMaterial').inputs[0])
    if not obj.material_slots:obj.data.materials.append(m)
    for slot in obj.material_slots:slot.material=m
    return socket
