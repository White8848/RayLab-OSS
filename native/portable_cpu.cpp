// 64-bit C ABI. The Python scheduler gives each worker disjoint tallies.
// ray_shared.inc is generated from assembly.cu and trace.cu at build time.
#if defined(__x86_64__) || defined(_M_X64)
#define RL_X86_PACKETS 1
#include <immintrin.h>
#endif
#include <math.h>
#include <stdlib.h>
#include <string.h>
struct double3 { double x,y,z; };
struct float3 { float x,y,z; };
static inline double3 make_double3(double x,double y,double z){return {x,y,z};}
static inline float3 make_float3(float x,float y,float z){return {x,y,z};}
static inline unsigned min(unsigned a,unsigned b){return a<b?a:b;}
static inline void rl_sincos(double a,double* s,double* c){*s=sin(a); *c=cos(a);}
#define sincos rl_sincos
static inline void atomicAdd(double* address,double value){*address+=value;}
#define D static inline
#include "ray_shared.inc"
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

struct Bounds {
    float lo[3],hi[3];
    void reset(){for(int j=0;j<3;j++){lo[j]=INFINITY;hi[j]=-INFINITY;}}
    void add(const Bounds& t){
        for(int j=0;j<3;j++){
            if(t.lo[j]<lo[j]) lo[j]=t.lo[j];
            if(t.hi[j]>hi[j]) hi[j]=t.hi[j];
        }
    }
    float area()const{
        float x=hi[0]-lo[0],y=hi[1]-lo[1],z=hi[2]-lo[2];
        return x*y+x*z+y*z;
    }
};
struct Primitive {
    Bounds bounds;
    float center[3];
};
struct Bin { Bounds b; u32 size; };
struct Builder {
    Node* nodes;
    Primitive* prims;
    u32* order;
    u32 used;
    static int bucket(float c,float base,float scale){
        int i=int((c-base)*scale);
        return i<0?0:(i>11?11:i);
    }
    void split(u32 node,u32 start,u32 count,u32 depth){
        Bounds full,centroids;
        full.reset();centroids.reset();
        for(u32 i=start;i<start+count;i++){
            Primitive& p=prims[order[i]];
            full.add(p.bounds);
            for(int k=0;k<3;k++){
                if(p.center[k]<centroids.lo[k])centroids.lo[k]=p.center[k];
                if(p.center[k]>centroids.hi[k])centroids.hi[k]=p.center[k];
            }
        }
        Node& out=nodes[node];
        for(int k=0;k<3;k++){
            // Pad slabs so a face exactly on a box boundary remains reachable.
            float eps=2.e-7f*(1+fabsf(full.lo[k])+fabsf(full.hi[k]));
            out.low[k]=full.lo[k]-eps;out.high[k]=full.hi[k]+eps;
        }
        out.first=start;out.count=count;
        if(count<=4 || depth==46)return;
        float best=full.area()*count;
        int axis=-1,sep=0;
        float scale=0;
        for(int k=0;k<3;k++){
            float width=centroids.hi[k]-centroids.lo[k];
            if(!(width>1.e-16f))continue;
            float step=12.f/width;
            Bin bins[12]={};
            for(auto &b:bins)b.b.reset();
            for(u32 i=start;i<start+count;i++){
                Primitive& p=prims[order[i]];
                Bin& b=bins[bucket(p.center[k],centroids.lo[k],step)];
                b.size++;b.b.add(p.bounds);
            }
            float prefix[11];
            Bounds bounds;bounds.reset();
            u32 total=0;
            for(int i=0;i<11;i++){
                total+=bins[i].size;bounds.add(bins[i].b);
                prefix[i]=total?total*bounds.area():0;
            }
            bounds.reset();total=0;
            for(int i=11;i>0;i--){
                total+=bins[i].size;bounds.add(bins[i].b);
                if(!total||total==count)continue;
                float score=prefix[i-1]+total*bounds.area();
                if(score<best){axis=k;sep=i;best=score;scale=step;}
            }
        }
        if(axis<0)return;
        u32 a=start,b=start+count;
        while(a<b){
            if(bucket(prims[order[a]].center[axis],centroids.lo[axis],scale)<sep){a++;continue;}
            --b;u32 temp=order[a];order[a]=order[b];order[b]=temp;
        }
        if(a==start || a==start+count)return;
        out.first=used;out.count=0;used+=2;
        split(out.first,start,a-start,depth+1);
        split(out.first+1,a,start+count-a,depth+1);
    }
};

API unsigned long long rl_bvh(const float* xyz,u32 n,Node* storage){
    if(!n || n>0x3fffffff || !xyz || !storage) return 0;
    Primitive* prims=(Primitive*)malloc(sizeof(Primitive)*n);
    if(!prims)return 0;
    u32* order=reinterpret_cast<u32*>(storage+2ull*n);
    for(u32 i=0;i<n;i++){
        Primitive& p=prims[i]; order[i]=i;
        for(int j=0;j<3;j++){
            const float *v=xyz+9ull*i+j;
            p.bounds.lo[j]=fminf(v[0],fminf(v[3],v[6]));
            p.bounds.hi[j]=fmaxf(v[0],fmaxf(v[3],v[6]));
            p.center[j]=(p.bounds.lo[j]+p.bounds.hi[j])*.5f;
        }
    }
    Builder builder{storage,prims,order,2};
    builder.split(1,0,n,0);
    free(prims);
    storage[0]=Node{};storage[0].first=builder.used;
    memmove(storage+builder.used,order,sizeof(u32)*n);
    return sizeof(Node)*builder.used+sizeof(u32)*n;
}

#ifdef RL_X86_PACKETS
// Merge two binary levels into one four-way node. The source tree and
// original leaf IDs remain intact for CUDA and coincident-distance ties.
static u32 pack_wide(const Node* tree,Wide* dst,u32& used,u32 id,
                const float* xyz,Block* blocks,u32& usedBlocks){
    u32 here=used++,n=0;
    u32 ids[4];
    for(u32 j=tree[id].first;j<tree[id].first+2;++j){
        if(tree[j].count) ids[n++]=j;
        else {ids[n++]=tree[j].first;ids[n++]=tree[j].first+1;}
    }
    for(u32 i=0;i<n;++i){
        const Node& child=tree[ids[i]];
        u32 ref=child.count?usedBlocks:pack_wide(tree,dst,used,ids[i],xyz,blocks,usedBlocks);
        u32 amount=(child.count+3)/4;
        if(child.count && blocks){
            const u32* order=reinterpret_cast<const u32*>(tree+tree[0].first);
            for(u32 k=0;k<amount*4;++k){
                Block& block=blocks[ref+k/4];
                u32 index=k<child.count?order[child.first+k]:0;
                block.ids[k%4]=index;
                for(int a=0;a<3;++a)for(int b=0;b<3;++b)
                    block.v[a][b][k%4]=k<child.count?xyz[9ull*index+3*a+b]:0.f;
            }
        }
        usedBlocks+=amount;
        if(dst){
            Wide& node=dst[here];
            for(int k=0;k<3;k++){
                node.bounds[k][0][i]=child.low[k];
                node.bounds[k][1][i]=child.high[k];
            }
            node.child[i]={ref,amount};
        }
    }
    if(dst){
        for(u32 i=n;i<4;++i){
            dst[here].child[i]={0,0xffffffffu};
            for(int k=0;k<3;++k){
                dst[here].bounds[k][0][i]=dst[here].bounds[k][1][i]=0;
            }
        }
    }
    return here;
}

API unsigned long long rl_pack_cpu(Node* tree,unsigned long long bytes,u32 triangles,const float* xyz){
    if(!tree || !xyz || bytes<64 || !triangles || tree[0].count || tree[0].first<2 ||
       (tree[0].first&1) || tree[0].first*sizeof(Node)+4ull*triangles>bytes || tree[1].count)return 0;
    u32 count=0,numBlocks=0;
    pack_wide(tree,nullptr,count,1,xyz,nullptr,numBlocks);
    auto size=wide_offset(tree,triangles)+count*sizeof(Wide)+numBlocks*sizeof(Block);
    if(bytes>=size){
        auto wide=reinterpret_cast<Wide*>((char*)tree+wide_offset(tree,triangles));
        Block* blocks=reinterpret_cast<Block*>(wide+count);
        count=0;numBlocks=0;
        pack_wide(tree,wide,count,1,xyz,blocks,numBlocks);
        memcpy(tree[0].low,&count,sizeof(count));
        tree[0].count=WIDE_TAG;
    }
    return size;
}
#else
// Keep the same exported interface on Apple Silicon. A zero size requests
// the existing binary hierarchy, with no temporary packet allocation.
API unsigned long long rl_pack_cpu(Node*,unsigned long long,u32,const float*){return 0;}
#endif

API int rl_trace_wide_v4(const Params* params,u32 count) {
    if(!params || (params->triangles && !params->gas))return -1;
    for(u32 k=0;k<count;k++)rl_ray(*params,params->begin+k);
    return 0;
}
API u32 rl_param_size(){return sizeof(Params);}
