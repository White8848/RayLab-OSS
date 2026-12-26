// Multi-part RGB transport. The CPU supplies world-space component meshes and
// an orthonormal source/detector basis. Optical coefficients are per millimetre.
#include <optix.h>
using u32 = unsigned;
using Vec = double3;
struct Material {
    double transparent,rho,specularity,ior,mu_a,mu_s,g,parent,ideal;
};
// A skin never changes which bulk medium is active. The fifth field points
// into a bank of inverse CDFs for axisymmetric reflected intensity profiles.
struct Skin { double coat,rho,specularity,sigma,table; };
struct Params {
    unsigned long long gas;
    const float3* vertices;
    const u32* part_ids;
    const Material* mats;
    double* grid;
    double* totals;
    double* losses;
    float3* paths;
    Vec source, detector, axis, horizontal, vertical;
    double half_x,half_y,twist,width,cone_cos,exponent;
    double reserved[4];  // Keep the CPU and GPU parameter layouts stable.
    u32 pixels,depth,seed,triangles,begin,saved,channel,parts;
    const u32* skin_ids;
    const Skin* skins;
    const double* curves;
    const double* angular;
    const double* rays;
    Vec emit_axis,emit_h,emit_v;
    double distance,aperture,pupil_u,pupil_v,cutoff;
    u32 angle_count,ray_count;
    const u32* tags;
    const u32* contacts;
    Vec aux;
    double aux_width;
    int start_medium;
    u32 contact_count,watch_count,stride,incident_count;
#ifdef USE_OPTIX
    const struct LiveRay* incoming;
    struct LiveRay* outgoing;
    u32* active;
    u32 first,steps;
#endif
};
#ifdef USE_OPTIX
static_assert(sizeof(Params)==560, "OptiX queue ABI");
#else
static_assert(sizeof(Params)==528, "assembly parameter ABI");
#endif
// @trace_helpers

D Vec rotate_about(Vec n,double cosine,double azimuth){
    Vec a=fabs(n.z)<0.96 ? v(0,0,1) : v(0,1,0);
    Vec u=unit(cross3(a,n)), w=cross3(n,u);
    Vec xy=polar(sqrt(fmax(0.,1.-cosine*cosine)),azimuth,0);
    return unit(n*cosine+u*xy.x+w*xy.y);
}
D double hg_cos(double g,double xi){
    if(fabs(g)<1.e-6) return 2.*xi-1.;
    double q=(1.-g*g)/(1.-g+2.*g*xi);
    return fmin(1.,fmax(-1.,(1.+g*g-q*q)/(2.*g)));
}
// The fixed-point Metal tallies take the difference after quantizing endpoints.
#ifndef RL_DELTA
#define RL_DELTA(a,b) ((a)-(b))
#endif
D void deposit_loss(const Params& p,u32 id,u32 idx,double before,double after){
    if(before>after) atomicAdd(p.losses+(idx%128)*p.stride+id,RL_DELTA(before,after));
}
// Surface grids live in triangle space. Each triangle has a contiguous range
// of equal-area cells and a preorder tree of split edges. Barycentric weights
// remain relative to the original vertex slots as each edge endpoint moves.
D u32 surface_pixel(const Params& p,u32 tri,Vec point){
    u32 start=p.tags[p.triangles+tri];
    u32 count=p.tags[2*p.triangles+tri];
    if(count<=1) return start;
    u32 node=p.tags[3*p.triangles+tri];
    const float3* t=p.vertices+3*tri;
    Vec a=unpack(t[0]),ab=unpack(t[1])-a,ac=unpack(t[2])-a;
    Vec r=point-a, normal=cross3(ab,ac);
    double denom=dot3(normal,normal);
    if(!(denom>0.)) return start;
    double b=dot3(cross3(r,ac),normal)/denom;
    double c=dot3(cross3(ab,r),normal)/denom;
    // Clamp only roundoff at the boundary. The split comparison is
    // homogeneous, so a subsequent normalization is unnecessary.
    double bary[3]={1.-b-c,b,c};
    // On MinGW the host reference's fmax can return double even for float
    // arguments. Assign after initialization to keep the shared code portable.
    for(u32 axis=0;axis<3;++axis) bary[axis]=fmax(0.,bary[axis]);
    while(count>1){
        u32 i=p.tags[node],j=i==2 ? 0 : i+1;
        u32 left=count/2,right=count-left;
        double sum=bary[i]+bary[j];
        if(bary[j]*count<sum*left){
            bary[j]=bary[j]*count/left;
            bary[i]=fmax(0.,sum-bary[j]);
            count=left;
            ++node;
        }else{
            bary[i]=bary[i]*count/right;
            bary[j]=fmax(0.,sum-bary[i]);
            start+=left;
            count=right;
            // Skip the parent and the left subtree's left-1 internal nodes.
            node+=left;
        }
    }
    return start;
}
// Confirm shared boundary on the actual footprint, not the bounding box.
D bool covers(const Params& p,const u32* range,Vec point,Vec normal,u32& matched){
    for(u32 j=0;j<range[1];++j){
        const float3* t=p.vertices+3*p.contacts[range[0]+j];
        Vec a=unpack(t[0]), b=unpack(t[1])-a, c=unpack(t[2])-a;
        Vec r=point-a, cross=cross3(b,c);
        double denom=dot3(cross,cross);
        double dp=dot3(cross,normal),h=dot3(r,cross);
        if(denom<1.e-28 || dp*dp<.999999*denom || h*h>4.e-10*denom) continue;
        double x=dot3(cross3(r,c),cross)/denom;
        double y=dot3(cross3(b,r),cross)/denom;
        if(x>=-2.e-6 && y>=-2.e-6 && x+y<=1.000002){
            matched=p.contacts[range[0]+j];
            return true;
        }
    }
    return false;
}
// Multiple coincident plane fragments can share a boundary (embedded chips).
// Narrower patches take priority in the configured list. Tie-breaking in BVH
// traversal does not decide which medium the ray actually enters.
D int crossing(const Params& p,int medium,u32 hit,u32 part,Vec point,Vec normal,bool& gap,
               u32& nearTri,u32& farTri){
    if(medium<0) return -1;
    for(u32 j=0;j<p.contact_count;++j){
        const u32* link=p.contacts+7*j;
        bool first=link[0]==u32(medium);
        if(!first && link[1]!=u32(medium)) continue;
        u32 other=first ? link[1] : link[0];
        u32 left=hit,right=hit;
        if(part!=u32(medium) && !covers(p,link+(first?3:5),point,normal,left)) continue;
        if(part!=other && !covers(p,link+(first?5:3),point,normal,right)) continue;
        nearTri=left;
        farTri=right;
        gap=link[2]!=0;
        return int(other);
    }
    return -1;
}
D double quantile(const double* c,u32 size,double u){
    double x=u*(size-1);
    u32 i=min(size-2,u32(x));
    return c[i]+(c[i+1]-c[i])*(x-i);
}
// Micro-normal offsets: two tangent Gaussian components, radial RMS sigma.
// Reject backfacing normals and rays on the wrong geometric side. A grazing
// configuration with no valid sample after 6 trials uses the smooth normal.
D Vec perturbed(Vec n,double sigma,u32& rng){
    double tilt=sigma*sqrt(-log(sample(rng)));
    double a=sample(rng);
    return tilt>=1.5707963267948966 ? n : rotate_about(n,cos(tilt),a);
}
D void emit_ray(const Params& p,u32 idx,u32& rng,Vec& o,Vec& d){
    rng=(idx^(p.seed*0x9e3779b9u))+p.channel*0x5bd1e995u;
    // Different LED dies have separate footprints and angular samples.
    double sx=(sample(rng)*2.-1.)*p.half_x;
    double sy=(sample(rng)*2.-1.)*p.half_y;
    double sn,cs; sincos(p.twist,&sn,&cs);
    o=p.source+p.emit_h*(cs*sx-sn*sy)+p.emit_v*(sn*sx+cs*sy);
    double u0=sample(rng);
    double cos_emit=p.angle_count>1 ? quantile(p.angular,p.angle_count,u0) : pow(u0,1./(p.exponent+1.));
    d=rotate_about(p.emit_axis,cos_emit,sample(rng));
    if(p.ray_count){
        double u=sample(rng);
        u32 lo=0,hi=p.ray_count-1;
        while(lo<hi){
            u32 mid=lo+((hi-lo)>>1);
            if(p.rays[7ull*mid+6]<u) lo=mid+1; else hi=mid;
        }
        const double* row=p.rays+7ull*lo;
        o=v(row[0],row[1],row[2]); d=unit(v(row[3],row[4],row[5]));
    }
}

#if defined(RL_QUEUE) || defined(USE_OPTIX)
// Keep the random state and the original ray ID through all queue permutations.
// The two path buffers are distinct and each live input produces at most one output.
struct LiveRay {
    Vec o,d;
    double weight;
    u32 idx,rng;
    int medium;
    bool bounced,scattered,wall,fromVolume;
};
static_assert(sizeof(LiveRay)==72,"CUDA queue stride");
#endif
#ifdef RL_QUEUE
extern "C" __global__ void led_queue_v4(const Params* params,u32 count,const LiveRay* in,
                               LiveRay* next,u32* active,u32 first,u32 steps){
    u32 slot=blockIdx.x*blockDim.x+threadIdx.x;
    if(slot>=count) return;
    const Params& p=*params;
    u32 idx=in ? in[slot].idx : p.begin+slot;
#elif defined(RL_CPU)
D void rl_ray(const Params& p,u32 idx){
    u32 first=0,steps=p.depth+1;
#else
extern "C" __global__ void __raygen__led_v4(){
    const Params& p=params;
    u32 slot=optixGetLaunchIndex().x;
    const LiveRay* in=p.incoming;
    LiveRay* next=p.outgoing;
    u32* active=p.active;
    u32 idx=in ? in[slot].idx : p.begin+slot;
    u32 first=p.first,steps=p.steps;
#endif
    u32 rng;
    Vec o,d;
    float3* path=idx<p.saved ? p.paths+idx*(p.depth+2) : nullptr;
    double weight=1;
    int medium=p.start_medium;
    u32 status=3;
    bool bounced=false, scattered=false, wall=false;
    bool fromVolume=false;
#if defined(RL_QUEUE) || defined(USE_OPTIX)
    if(in){
        LiveRay state=in[slot];
        o=state.o; d=state.d; weight=state.weight; rng=state.rng; medium=state.medium;
        bounced=state.bounced; scattered=state.scattered; wall=state.wall; fromVolume=state.fromVolume;
    } else
#endif
    {
        emit_ray(p,idx,rng,o,d);
        if(path) path[0]=pack(o);
    }
    double* stat=p.totals+(idx%4096)*11;
    double* audit=p.losses+(idx%128)*p.stride;
    double* receivers=audit+5*p.parts;
    u32 k=first;
    const u32 end=min(first+steps,p.depth+1);
    for(;k<end;++k){
        double t=0;
        float minimum=fromVolume ? 1.e-7f : (p.contact_count ? 3.e-5f : 1.e-4f);
        int hit=nearest(p,o,d,t,minimum);
        fromVolume=false;
        double dn=dot3(d,p.axis);
        double screen=dn>1.e-14 ? dot3(p.detector-o,p.axis)/dn : -1.;
        bool measure=screen>0 && (hit<0 || screen<t);
        if(measure) t=screen;
        if(hit<0 && !measure){
            if(medium<0) status=1;
            else atomicAdd(stat+9,weight);
            if(path) path[k+1]=pack(o+d*p.width);
            break;
        }
        Vec n=v(0,0,0);
        if(!measure){
            const float3* tri=p.vertices+3*hit;
            Vec b=unpack(tri[0]);
            n=unit(cross3(unpack(tri[1])-b,unpack(tri[2])-b));
            double den=dot3(n,d);
            if(fabs(den)>1.e-12){
                double exact=dot3(n,b-o)/den;
                if(exact>=minimum && fabs(exact-t)<1.e-4*(1.+t)) t=exact;
            }
            if(den>0) n=n*(-1.);
        }
        if(medium>=0){
            Material current=p.mats[medium];
            double walk=current.mu_s>0 ? -log(sample(rng))/current.mu_s : 1.e40;
            double length=fmin(t,walk);
            double after=weight*exp(-current.mu_a*length);
            deposit_loss(p,medium,idx,weight,after);
            weight=after;
            if(walk<t){
                o=o+d*walk;
                if(path) path[k+1]=pack(o);
                if(k==p.depth || weight<p.cutoff) break;
                double ct=hg_cos(current.g,sample(rng));
                d=rotate_about(d,ct,sample(rng));
                scattered=true;
                fromVolume=true;
                continue;
            }
        }
        o=o+d*t;
        if(path) path[k+1]=pack(o);
        if(measure){
            if(medium>=0) {atomicAdd(stat+9,weight);break;}
            if(p.aux_width>0.){
                Vec q=o+d*(dot3(p.aux-o,p.axis)/dn)-p.aux;
                if(fabs(dot3(q,p.horizontal))<.5*p.aux_width && fabs(dot3(q,p.vertical))<.5*p.aux_width)
                    atomicAdd(receivers+2*p.watch_count+p.incident_count,weight);
            }
            double u=dot3(o-p.detector,p.horizontal)/p.width+.5;
            double w=dot3(o-p.detector,p.vertical)/p.width+.5;
            if(u>=0 && u<1 && w>=0 && w<1) {
                u32 pix=(u32(w*p.pixels)*p.pixels+u32(u*p.pixels));
                atomicAdd(p.grid+pix,weight);
                bool accept=dn>=p.cone_cos;
                if(p.distance>0.){
                    // Propagate from the reference plane to a circular entrance
                    // pupil in unobstructed air. Sensor focused on that plane.
                    double a=(u-.5)*p.width+dot3(d,p.horizontal)*p.distance/dn-p.pupil_u;
                    double b=(w-.5)*p.width+dot3(d,p.vertical)*p.distance/dn-p.pupil_v;
                    accept=(a*a+b*b<=p.aperture*p.aperture);
                }
                if(accept){
                    atomicAdd(p.grid+p.pixels*p.pixels+pix,weight);
                    atomicAdd(stat+4,weight);
                }
                if(bounced) atomicAdd(stat+5,weight);
                if(scattered) atomicAdd(stat+6,weight);
                if(wall) atomicAdd(stat+10,weight);
                if(!bounced && !scattered) atomicAdd(stat+7,weight);
                status=0;
            } else status=1;
            break;
        }
        if(k==p.depth || weight<p.cutoff) break;
        u32 part=p.part_ids[hit];
        double ci=fmin(1.,-dot3(n,d));
        // Coincident faces share a crossing. Resolve both IDs before scoring so
        // BVH tie order cannot decide whether the selected detector is hit.
        bool gap=false;
        u32 nearTri=hit,farTri=hit;
        int contact=crossing(p,medium,hit,part,o,n,gap,nearTri,farTri);
        bool gapTIR=gap && p.mats[medium].ior*p.mats[medium].ior*(1.-ci*ci)>1.;
        bool hitOpaque=contact>=0 && !gapTIR && p.mats[contact].transparent<.5;
        if(contact>=0) part=hitOpaque ? u32(contact):u32(medium);
        u32 activeTri=hitOpaque ? farTri:nearTri;
        u32 tag=p.tags?p.tags[nearTri]:0;
        u32 farTag=p.tags && contact>=0 && !gapTIR?p.tags[farTri]:0;
        // Bit 31 selects bidirectional surface sampling. Bits 16..30 are
        // the one-based grid and bits 0..15 the independent flux monitor.
        u32 nearGrid=(tag>>16)&0x7fffu, farGrid=(farTag>>16)&0x7fffu;
        if(nearGrid || farGrid){
            u32 sides=farGrid && farGrid!=nearGrid ? 2u : 1u;
            for(u32 side=0;side<sides;++side){
                u32 grid=side ? farGrid : nearGrid;
                if(!grid || grid>p.incident_count) continue;
                u32 pix;
                if((side ? farTag : tag)&0x80000000u){
                    pix=surface_pixel(p,side ? farTri : nearTri,o);
                }else{
                    if(dn<=0.) continue;
                    double u=dot3(o-p.detector,p.horizontal)/p.width+.5;
                    double w=dot3(o-p.detector,p.vertical)/p.width+.5;
                    if(!(u>=0 && u<1 && w>=0 && w<1)) continue;
                    pix=u32(w*p.pixels)*p.pixels+u32(u*p.pixels);
                }
                atomicAdd(p.grid+(1+grid)*p.pixels*p.pixels+pix,weight);
                atomicAdd(receivers+2*p.watch_count+grid-1,weight);
            }
        }
        u32 watch=tag&0xffffu;
        u32 farWatch=farTag&0xffffu;
        if(watch) atomicAdd(receivers+2*(watch-1),weight);
        if(farWatch && farWatch!=watch) atomicAdd(receivers+2*(farWatch-1),weight);
        if(hitOpaque) watch=farWatch;
        Material m=p.mats[part];
        atomicAdd(audit+p.parts+part,weight);
        if(gapTIR){
            atomicAdd(audit+2*p.parts+part,weight);
            d=unit(d+n*(2.*ci));
            continue;
        }
        Skin skin={0,0,0,0,-1};
        if(p.skins){
            skin=p.skins[p.skin_ids[activeTri]];
            if(skin.coat>0){
                m.transparent=0; m.rho=skin.rho; m.specularity=skin.specularity;
            }
        }
        if(m.transparent<0.5){
            bounced=true;
            if(part==0) wall=true;
            double after=weight*m.rho;
            deposit_loss(p,part,idx,weight,after);
            atomicAdd(audit+4*p.parts+part,RL_DELTA(weight,after));
            if(watch) atomicAdd(receivers+2*(watch-1)+1,RL_DELTA(weight,after));
            if(after>0.) atomicAdd(audit+2*p.parts+part,after);
            weight=after;
            if(weight<=0. || weight<p.cutoff) break;
            if(sample(rng)<m.specularity){
                Vec out=unit(d+n*(2.*ci));
                if(skin.sigma>0){
                    for(int trial=0;trial<6;++trial){
                        Vec q=perturbed(n,skin.sigma,rng);
                        double c=-dot3(q,d);
                        Vec a=unit(d+q*(2.*c));
                        if(c>0 && dot3(n,a)>0){out=a; break;}
                    }
                }
                d=out;
            }else{
                double xi=sample(rng);
                double ct=skin.table>=0 ? quantile(p.curves+u32(skin.table),8193u,xi) : sqrt(xi);
                // Diffuse return across a zero-thickness air gap enters the current medium again.
                if(gap && medium>=0){
                    double eta=1./p.mats[medium].ior;
                    ct=sqrt(fmax(0.,1.-eta*eta*(1.-ct*ct)));
                }
                d=rotate_about(n,ct,sample(rng));
            }
        } else {
            int parent=int(m.parent);
            int to=contact;
            if(contact<0){
                if(medium==int(part)) to=parent;
                else if(medium==parent) to=int(part);
                else {atomicAdd(stat+9,weight);break;}
            }
            double eta=(medium<0?1.:p.mats[medium].ior)/(to<0?1.:p.mats[to].ior);
            for(int trial=0;trial<=6;++trial){
                bool flat=skin.sigma<=0 || trial==6;
                Vec q=flat?n:perturbed(n,skin.sigma,rng);
                double c=flat?ci:fmin(1.,-dot3(q,d));
                if(!flat && c<=0) continue;
                double st2=eta*eta*fmax(0.,1.-c*c);
                double ct=sqrt(fmax(0.,1.-st2));
                bool reflect=st2>=1.;
                if(!reflect && m.ideal<.5){
                    double rs=(eta*c-ct)/(eta*c+ct);
                    double rp=(c-eta*ct)/(c+eta*ct);
                    reflect=sample(rng)<.5*(rs*rs+rp*rp);
                }
                Vec out=reflect?unit(d+q*(2*c)):unit(d*eta+q*(eta*c-ct));
                if(!flat && (reflect ? dot3(n,out)<=0 : dot3(n,out)>=0)) continue;
                d=out;
                atomicAdd(audit+(reflect?2:3)*p.parts+part,weight);
                if(!reflect) medium=to;
                break;
            }
        }
    }
#if defined(RL_QUEUE) || defined(USE_OPTIX)
    if(k==end && k<=p.depth){
        next[atomicAdd(active,1u)]={o,d,weight,idx,rng,medium,bounced,scattered,wall,fromVolume};
        return;
    }
#endif
    if(weight>0) atomicAdd(stat+status,weight);
    if(weight<1) atomicAdd(stat+2,RL_DELTA(1.,weight));
    if(status==0) atomicAdd(stat+8,weight*weight);
}
