// NVIDIA device code. Compiled twice via NVRTC. The two backends share all physics.
#ifdef USE_OPTIX
#include <optix.h>
#endif
using u32 = unsigned;
using Vec = double3;
struct Params {
    unsigned long long gas;
    const float3* vertices;
    double* grid;
    double* totals;
    float3* paths;
    double radius, sin2, height, width, reflectivity, ior, absorption;
    u32 pixels, depth, seed, glass, triangles, begin, count, saved;
};
static_assert(sizeof(Params)==128, "host ABI mismatch");
#define D static __forceinline__ __device__
D Vec v(double x, double y, double z) { return make_double3(x,y,z); }
D Vec unpack(float3 a) { return v(a.x,a.y,a.z); }
D float3 pack(Vec a) { return make_float3(float(a.x),float(a.y),float(a.z)); }
D Vec operator+(Vec a,Vec b){return v(a.x+b.x,a.y+b.y,a.z+b.z);}
D Vec operator-(Vec a,Vec b){return v(a.x-b.x,a.y-b.y,a.z-b.z);}
D Vec operator*(Vec a,double b){return v(a.x*b,a.y*b,a.z*b);}
D double dot3(Vec a,Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
D Vec cross3(Vec a,Vec b){return v(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
D Vec unit(Vec a){return a*(1.0/sqrt(dot3(a,a)));}
D double sample(u32& state){
    state=state*747796405u+2891336453u;
    u32 word=((state>>((state>>28u)+4u))^state)*277803737u;
    return (((word>>22u)^word)+0.5)/4294967296.0;
}
D Vec polar(double radius,double azimuth,double z){
    double s,c;
    sincos(6.2831853071795864769*azimuth, &s, &c);
    return v(radius*c, radius*s, z);
}

#ifdef USE_OPTIX
extern "C" { __constant__ Params params; }
extern "C" __global__ void __miss__empty(){ optixSetPayload_0(0xffffffffu); }
extern "C" __global__ void __closesthit__triangle(){
    optixSetPayload_0(optixGetPrimitiveIndex());
    optixSetPayload_1(__float_as_uint(optixGetRayTmax()));
}
#endif

D int nearest(const Params& p,Vec o,Vec d,double& t,float minimum=1.e-4f) {
    if (!p.triangles) return -1;
#ifdef USE_OPTIX
    u32 idx=0xffffffffu, bits=0;
    optixTrace(p.gas,pack(o),pack(d),minimum,1.e30f,0.f,255,
               OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,idx,bits);
    t=__uint_as_float(bits);
    return int(idx);
#else
    int idx=-1;
    t=1.e30;
    for(u32 j=0; j<p.triangles; ++j) {
        const float3* a=p.vertices+3*j;
        Vec base=unpack(a[0]), e=unpack(a[1])-base, f=unpack(a[2])-base;
        Vec h=cross3(d,f);
        double det=dot3(e,h);
        if(fabs(det)<1.e-14) continue;
        Vec delta=o-base;
        double u=dot3(delta,h)/det;
        if(u<0 || u>1) continue;
        Vec q=cross3(delta,e);
        double w=dot3(d,q)/det;
        if(w<0 || u+w>1) continue;
        double dist=dot3(f,q)/det;
        if(dist>=1.e-4 && dist<t) {t=dist;idx=int(j);}
    }
    return idx;
#endif
}

// Non-sequential forward tracing. One weighted ray per thread, with analog
// Fresnel selection. The per-ray loss budget is retained even at the depth cap.
D void trace(const Params& p,u32 local) {
    u32 i=p.begin+local;
    u32 rng=i^(p.seed*0x9e3779b9u);
    double r=p.radius*sqrt(sample(rng));
    Vec o=polar(r,sample(rng),0);
    double s2=p.sin2*sample(rng);
    Vec d=polar(sqrt(s2),sample(rng),sqrt(1.0-s2));
    float3* path=i<p.saved ? p.paths+i*(p.depth+2) : nullptr;
    if(path) path[0]=pack(o);
    double weight=1;
    bool inside=false;
    u32 status=1; // captured / escaped / absorbed / truncated
    for(u32 k=0; k<=p.depth; ++k) {
        double t=0;
        int id=nearest(p,o,d,t);
        if(id<0) {
            double limit=2*fmax(p.width,p.height);
            double dist=d.z>0 ? (p.height-o.z)/d.z : (d.z<0 ? -o.z/d.z : limit);
            Vec end=o+d*dist;
            if(inside) status=3; // missed a closed boundary, flag unresolved flux
            else if(d.z>0 && fabs(end.x)<=p.width*0.5 && fabs(end.y)<=p.width*0.5) {
                u32 x=min(p.pixels-1,u32((end.x/p.width+0.5)*p.pixels));
                u32 y=min(p.pixels-1,u32((end.y/p.width+0.5)*p.pixels));
                atomicAdd(p.grid+y*p.pixels+x,weight);
                status=0;
            }
            if(path) path[k+1]=pack(status==0 ? end : o+d*fmin(dist,limit));
            break;
        }
        const float3* a=p.vertices+3*id;
        Vec base=unpack(a[0]);
        Vec n=unit(cross3(unpack(a[1])-base,unpack(a[2])-base));
#ifdef USE_OPTIX
        // Re-evaluate the selected triangle's plane in double precision before
        // moving the origin. This avoids drift through consecutive reflections.
        double den=dot3(n,d);
        if(fabs(den)>1.e-12) {
            double refined=dot3(n,base-o)/den;
            if(refined>=1.e-4 && fabs(refined-t)<1.e-4*(1.+t)) t=refined;
        }
#endif
        o=o+d*t;
        if(path) path[k+1]=pack(o);
        if(inside) weight*=exp(-p.absorption*t);
        if(k==p.depth) {status=3;break;}
        if(dot3(n,d)>0) n=n*(-1.0);
        double ci=fmin(1.,-dot3(n,d));
        if(!p.glass) {
            weight*=p.reflectivity;
            if(weight==0) break;
            d=unit(d+n*(2*ci));
        } else {
            double eta=inside ? p.ior : 1./p.ior;
            double st2=eta*eta*fmax(0.,1.-ci*ci);
            double coin=sample(rng), ct=sqrt(fmax(0.,1.-st2));
            bool reflect=st2>=1.;
            if(!reflect) {
                double rs=(eta*ci-ct)/(eta*ci+ct);
                double rp=(ci-eta*ct)/(ci+eta*ct);
                reflect=coin<0.5*(rs*rs+rp*rp);
            }
            if(reflect) d=unit(d+n*(2*ci));
            else {d=unit(d*eta+n*(eta*ci-ct));inside=!inside;}
        }
    }
    double* sums=p.totals+(i%4096)*4;
    if(weight>0) atomicAdd(sums+status,weight);
    if(weight<1) atomicAdd(sums+2,1.0-weight);
}
#ifdef USE_OPTIX
extern "C" __global__ void __raygen__led(){trace(params,optixGetLaunchIndex().x);}
#else
extern "C" __global__ void led(const Params* p){
    u32 j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<p->count) trace(*p,j);
}
#endif
