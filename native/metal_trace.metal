// RayLab assembly transport. Kernel bindings match metal_backend.py. The
// sequential build is only for numerical tests and is never shipped in the app.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
using Vec = float3;
#define BIND(i) [[buffer(i)]]
#define INDEX [[thread_position_in_grid]]
#else
#include <math.h>
#define device
#define thread
#define constant const
#define kernel
#define BIND(i)
#define INDEX
struct Vec { float x,y,z; };
using packed_float3 = Vec;
inline Vec operator+(Vec a, Vec b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline Vec operator-(Vec a, Vec b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline Vec operator*(Vec a, float k){return {a.x*k,a.y*k,a.z*k};}
inline unsigned min(unsigned a,unsigned b){return a<b?a:b;}
using atomic_uint = unsigned;
#endif

using u32 = unsigned;
#define D static inline
#define RL_CPU 1  // use the shared single-path loop, without CUDA/OptiX queues
D Vec v(float x,float y,float z){return {x,y,z};}
D Vec unpack(packed_float3 a){return v(a.x,a.y,a.z);}
D packed_float3 pack(Vec a){return {a.x,a.y,a.z};}
D float dot3(Vec a,Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
D Vec cross3(Vec a,Vec b){return v(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
D Vec unit(Vec a){return a*(1.0f/sqrt(dot3(a,a)));}
D float random_open(thread u32& state){
    state=state*747796405u+2891336453u;
    u32 word=((state>>((state>>28u)+4u))^state)*277803737u;
    return fmin(0.99999994f,(float((word>>22u)^word)+0.5f)/4294967296.0f);
}
D void rl_sincos(float angle,thread float& s,thread float& c){
    s=sin(angle); c=cos(angle);
}
D Vec polar(float r,float a,float z){
    float s,c;
    rl_sincos(6.28318530718f*a,s,c);
    return v(r*c,r*s,z);
}

// A two-word Q24 accumulator avoids float atomic drift in bright pixels. Each
// fetch-add returns the prior low word, so every carry increments high once,
// even for concurrent contributions. No totals are read before GPU completion.
struct Counter { atomic_uint low, high; };
static_assert(sizeof(Counter)==8, "Counter ABI");
D u32 quantize(float weight){return u32(rint(weight*16777216.0f));}
D void atomicAdd(device Counter* dst,u32 value){
#ifdef __METAL_VERSION__
    u32 old=atomic_fetch_add_explicit(&dst->low,value,memory_order_relaxed);
    if(old>0xffffffffu-value)
        atomic_fetch_add_explicit(&dst->high,1u,memory_order_relaxed);
#else
    dst->low+=value;
    if(dst->low<value) ++dst->high;
#endif
}
D void atomicAdd(device Counter* dst,float weight){atomicAdd(dst,quantize(weight));}
#define RL_DELTA(a,b) (quantize(a)-quantize(b))

struct Material {float transparent,rho,specularity,ior,mu_a,mu_s,g,parent,ideal;};
struct Skin {float coat,rho,specularity,sigma,table;};
struct Header {
    packed_float3 source,detector,axis,horizontal,vertical,emit_axis,emit_h,emit_v,aux;
    float half_x,half_y,twist,width,cone_cos,exponent,distance,aperture,pupil_u,pupil_v,cutoff,aux_width;
    u32 pixels,depth,seed,triangles,saved,channel,parts,angle_count,ray_count;
    int start_medium;
    u32 contact_count,watch_count,stride,incident_count,flags;
};
static_assert(sizeof(Header)==216, "Metal header ABI");
struct Params {
    Vec source,detector,axis,horizontal,vertical,emit_axis,emit_h,emit_v,aux;
    float half_x,half_y,twist,width,cone_cos,exponent,distance,aperture,pupil_u,pupil_v,cutoff,aux_width;
    u32 pixels,depth,seed,triangles,saved,channel,parts,angle_count,ray_count;
    int start_medium;
    u32 contact_count,watch_count,stride,incident_count;
    device const u32 *gas;
    device const packed_float3 *vertices;
    device const u32 *part_ids;
    device const Material *mats;
    device const u32 *skin_ids;
    device const Skin *skins;
    device const float *curves,*angular,*rays;
    device const u32 *tags,*contacts;
    device Counter *grid,*totals,*losses;
    device packed_float3 *paths;
};
#include "metal_shared.inc"

kernel void rl_metal_ray_v3(
    constant Header& h BIND(0),
    device const u32 *gas BIND(1),
    device const packed_float3 *vertices BIND(2),
    device const u32 *part_ids BIND(3),
    device const Material *mats BIND(4),
    device const u32 *skin_ids BIND(5),
    device const Skin *skins BIND(6),
    device const float *curves BIND(7),
    device const float *angular BIND(8),
    device const float *rays BIND(9),
    device const u32 *tags BIND(10),
    device const u32 *contacts BIND(11),
    device Counter *grid BIND(12),
    device Counter *totals BIND(13),
    device Counter *losses BIND(14),
    device packed_float3 *paths BIND(15),
    constant u32& start BIND(16),
    constant u32& count BIND(17),
    u32 lane INDEX){
    if(lane>=count) return;
    Params p={
        unpack(h.source),unpack(h.detector),unpack(h.axis),unpack(h.horizontal),unpack(h.vertical),
        unpack(h.emit_axis),unpack(h.emit_h),unpack(h.emit_v),unpack(h.aux),
        h.half_x,h.half_y,h.twist,h.width,h.cone_cos,h.exponent,h.distance,h.aperture,
        h.pupil_u,h.pupil_v,h.cutoff,h.aux_width,h.pixels,h.depth,h.seed,h.triangles,
        h.saved,h.channel,h.parts,h.angle_count,h.ray_count,h.start_medium,h.contact_count,
        h.watch_count,h.stride,h.incident_count,gas,vertices,part_ids,mats,skin_ids,
        (h.flags&1u) ? skins : nullptr,curves,angular,rays,(h.flags&2u) ? tags : nullptr,
        contacts,grid,totals,losses,paths
    };
    rl_ray(p,start+lane);
}

#ifndef __METAL_VERSION__
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
API void rl_reference_v3(void **b,u32 count){
    for(u32 start=0;start<count;){
        u32 n=min(count-start,1u<<20);
        for(u32 i=0;i<((n+127u)/128u)*128u;i++)
            rl_metal_ray_v3(*(Header*)b[0],(u32*)b[1],(Vec*)b[2],(u32*)b[3],
                         (Material*)b[4],(u32*)b[5],(Skin*)b[6],(float*)b[7],
                         (float*)b[8],(float*)b[9],(u32*)b[10],(u32*)b[11],
                         (Counter*)b[12],(Counter*)b[13],(Counter*)b[14],(Vec*)b[15],start,n,i);
        start+=n;
    }
}
#endif
