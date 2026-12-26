// Round the origin outwards. Distances on the positive half-line are
// widened for subtraction, reciprocal and product rounding. The final
// triangle intersection and all optical quantities remain double precision.
struct SlabRay {
    float3 lower,upper,inv;
};
// Pad only a nearly parallel slab further. At t <= 1e30 the maximum
// artificial displacement from clamping the inverse is 1e-7.
D void init_slab(double o,double d,float& lo,float& hi,float& inv){
    float direction=float(d);
    lo=__double2float_rd(o);
    hi=__double2float_ru(o);
    if(fabsf(direction)<1.e-37f){
        direction=copysignf(1.e-37f,direction);
        lo=__fsub_rd(lo,2.e-7f);
        hi=__fadd_ru(hi,2.e-7f);
    }
    inv=__frcp_rn(direction);
}
D float slab(const Node& b,const SlabRay& r,float low,float high) {
    #define SLAB(k,axis) { \
        float a=(b.low[k]-r.upper.axis)*r.inv.axis; \
        float z=(b.high[k]-r.lower.axis)*r.inv.axis; \
        low=fmaxf(low,fminf(a,z)); high=fminf(high,fmaxf(a,z)); \
    }
    SLAB(0,x); SLAB(1,y); SLAB(2,z);
    #undef SLAB
    return high*1.000001f>=low ? low : 1.e32f;
}
// Node layout and leaf order are shared with the CPU builder.
// Keep leaf work outside the inner loop to limit warp divergence.
D int nearest(const Params& p,Vec o,Vec d,double& t,float minimum) {
    if(!p.triangles) return -1;
    const Node* tree=reinterpret_cast<const Node*>(p.gas);
    const u32* order=reinterpret_cast<const u32*>(tree+tree[0].first);
    SlabRay r;
    init_slab(o.x,d.x,r.lower.x,r.upper.x,r.inv.x);
    init_slab(o.y,d.y,r.lower.y,r.upper.y,r.inv.y);
    init_slab(o.z,d.z,r.lower.z,r.upper.z,r.inv.z);
    int found=-1;
    t=1.e30;
    // The builder stops at depth 46. Node zero is the end-of-stack marker.
    u32 pending[48],top=1,index=1;
    pending[0]=0;
    uint2 meta=make_uint2(tree[1].first, tree[1].count);
    while(index){
        while(!meta.y){
            u32 a=meta.x, z=a+1;
            Node left=tree[a],right=tree[z];
            float da=slab(left,r,minimum,float(t));
            float dz=slab(right,r,minimum,float(t));
            if(da<1.e32f || dz<1.e32f){
                if(da<1.e32f && dz<1.e32f) pending[top++]=(da<=dz?z:a);
                meta=da<=dz ? make_uint2(left.first,left.count) : make_uint2(right.first,right.count);
            }else{
                index=pending[--top];
                if(!index) return found;
                meta=make_uint2(tree[index].first, tree[index].count);
            }
        }
        for(u32 k=meta.x;k<meta.x+meta.y;++k){
            u32 id=order[k];
            const float3 *a=p.vertices+3ull*id;
            Vec base=unpack(a[0]), e=unpack(a[1])-base, f=unpack(a[2])-base;
            Vec h=cross3(d,f), delta=o-base;
            double det=dot3(e,h), sign=copysign(1.,det), area=fabs(det);
            // Scale barycentric bounds by |det| to avoid division on misses.
            // Keep the original edge predicate for near-boundary values.
            double u=dot3(delta,h)*sign;
            if(area<1.e-20 || u< -2.e-12*area || u>(1.+2.e-12)*area) continue;
            Vec q=cross3(delta,e);
            double w=dot3(d,q)*sign;
            if(w< -2.e-12*area || u+w>(1.+2.e-12)*area) continue;
            if(u<0. || w<0. || u+w>=area){
                u/=area; w/=area;
                if(u< -1.e-12 || u>1.+1.e-12 || w< -1.e-12 || u+w>1.+1.e-12) continue;
            }
            double dist=dot3(f,q)/det;
            if(dist>=minimum && dist<t){t=dist;found=int(id);}
        }
        index=pending[--top];
        if(index) meta=make_uint2(tree[index].first, tree[index].count);
    }
    return found;
}
