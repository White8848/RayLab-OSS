// Single acceleration structure format on the host and on CUDA devices.
// Node 0 holds the node count, node 1 is the root. Siblings are contiguous.
// Original triangle IDs follow the live nodes, so CAD face bindings stay intact.
struct Node {
    float low[3], high[3];
    u32 first, count;
};
static_assert(sizeof(Node)==32, "BVH layout");

#ifndef RL_QUEUE
D double box_hit(const Node& b, Vec o, Vec inv, double low, double high) {
    #define AXIS(k,field) { \
        double a=(b.low[k]-o.field)*inv.field, z=(b.high[k]-o.field)*inv.field; \
        if(a>z){double q=a;a=z;z=q;} \
        low=a>low?a:low; high=z<high?z:high; \
    }
    AXIS(0,x); AXIS(1,y); AXIS(2,z);
    #undef AXIS
    return high>=low?low:1.e32;
}
D int nearest_binary(const Params& p,Vec o,Vec d,double& t,float minimum) {
    if(!p.triangles) return -1;
    const Node* tree=reinterpret_cast<const Node*>(p.gas);
    const u32* order=reinterpret_cast<const u32*>(tree+tree[0].first);
    Vec inv=v(d.x==0?1.e40:1./d.x,d.y==0?1.e40:1./d.y,d.z==0?1.e40:1./d.z);
    int found=-1;
    t=1.e30;
    u32 pending[48],top=0,index=1;
    for(;;){
        const Node& b=tree[index];
        if(!b.count){
            u32 a=b.first, z=a+1;
            double da=box_hit(tree[a],o,inv,minimum,t);
            double dz=box_hit(tree[z],o,inv,minimum,t);
            if(da<=t || dz<=t){
                if(da<=t && dz<=t) pending[top++]=(da<=dz?z:a);
                index=da<=dz?a:z;
                continue;
            }
        } else {
            for(u32 k=b.first;k<b.first+b.count;++k){
                u32 id=order[k];
                const float3 *a=p.vertices+3ull*id;
                Vec base=unpack(a[0]), e=unpack(a[1])-base, f=unpack(a[2])-base;
                Vec h=cross3(d,f);
                double det=dot3(e,h);
                if(fabs(det)<1.e-20) continue;
                Vec delta=o-base;
                double u=dot3(delta,h)/det;
                if(u< -1.e-12 || u>1.+1.e-12) continue;
                Vec q=cross3(delta,e);
                double w=dot3(d,q)/det;
                if(w< -1.e-12 || u+w>1.+1.e-12) continue;
                double dist=dot3(f,q)/det;
                if(dist>=minimum && dist<t){t=dist;found=int(id);}
            }
        }
        if(!top) return found;
        index=pending[--top];
    }
}
#endif
