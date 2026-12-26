#ifdef RL_X86_PACKETS
// AVX2 is confined to this routine. The caller supplies a tagged wide
// buffer only when the OS reports AVX2 support. All distances,
// triangle tests and optical arithmetic retain double precision.
struct Link { u32 first,count; };
struct Wide { float bounds[3][2][4]; Link child[4]; };
struct Block { float v[3][3][4]; u32 ids[4]; };
struct Pending { Link child; double entry; };
static_assert(sizeof(Block)==160,"triangle packet layout");
static_assert(sizeof(Wide)==128,"wide node layout");
static const u32 WIDE_TAG=0x524c5731;
D unsigned long long wide_offset(const Node* tree,u32 triangles){
    return (tree[0].first*sizeof(Node)+4ull*triangles+63)&~63ull;
}

__attribute__((target("avx2"))) static int nearest4(const Params& p,Vec o,Vec d,double& t,float minimum){
    const Node* tree=reinterpret_cast<const Node*>(p.gas);

    const Wide* nodes=reinterpret_cast<const Wide*>((const char*)tree+wide_offset(tree,p.triangles));
    // Node zero is the header. Its unused bound bytes store the packet offset.
    u32 nodeCount;
    memcpy(&nodeCount,tree[0].low,sizeof(nodeCount));
    const Block* blocks=reinterpret_cast<const Block*>(nodes+nodeCount);
    const int sx=d.x<0,sy=d.y<0,sz=d.z<0;
    Vec inv=v(d.x==0?1.e40:1./d.x,d.y==0?1.e40:1./d.y,d.z==0?1.e40:1./d.z);
    int found=-1;
    t=1.e30;
    bool tie=false;
    // At most three deferred nodes at each pair of levels (depth <=46).
    Pending pending[72];
    u32 top=0;
    Link b{0,0};
    for(;;){
        if(!b.count){
            const Wide& w=nodes[b.first];
            __m256d lo=_mm256_set1_pd(minimum),hi=_mm256_set1_pd(t);
            #define AXIS(k,field,sign) { \
                const __m256d origin=_mm256_set1_pd(o.field),scale=_mm256_set1_pd(inv.field); \
                __m256d a=_mm256_cvtps_pd(_mm_loadu_ps(w.bounds[k][sign])); \
                __m256d z=_mm256_cvtps_pd(_mm_loadu_ps(w.bounds[k][1-sign])); \
                lo=_mm256_max_pd(lo,_mm256_mul_pd(_mm256_sub_pd(a,origin),scale)); \
                hi=_mm256_min_pd(hi,_mm256_mul_pd(_mm256_sub_pd(z,origin),scale)); \
            }
            AXIS(0,x,sx); AXIS(1,y,sy); AXIS(2,z,sz);
            #undef AXIS
            u32 mask=_mm256_movemask_pd(_mm256_cmp_pd(lo,hi,_CMP_LE_OQ));
            if(mask){
                u32 i=__builtin_ctz(mask);
                mask&=mask-1;
                if(mask){
                    double entry[4];
                    _mm256_storeu_pd(entry,lo);
                    do{
                        u32 j=__builtin_ctz(mask);
                        mask&=mask-1;
                        if(entry[j]<entry[i]){u32 tmp=i;i=j;j=tmp;}
                        pending[top++]={w.child[j],entry[j]};
                    }while(mask);
                }
                b=w.child[i];
                if(b.count!=0xffffffffu)continue;
            }
        }else{
            // Padded lanes are degenerate triangles. Never divide by an
            // invalid determinant. Evaluation order matches scalar Moller-Trumbore.
            for(u32 k=b.first;k<b.first+b.count;++k){
                const Block& q=blocks[k];
                #define READ(i,j) _mm256_cvtps_pd(_mm_loadu_ps(q.v[i][j]))
                __m256d ax=READ(0,0),ay=READ(0,1),az=READ(0,2);
                __m256d ex=READ(1,0)-ax, ey=READ(1,1)-ay, ez=READ(1,2)-az;
                __m256d fx=READ(2,0)-ax, fy=READ(2,1)-ay, fz=READ(2,2)-az;
                #undef READ
                __m256d dx=_mm256_set1_pd(d.x),dy=_mm256_set1_pd(d.y),dz=_mm256_set1_pd(d.z);
                __m256d hx=dy*fz-dz*fy,hy=dz*fx-dx*fz,hz=dx*fy-dy*fx;
                __m256d det=ex*hx+ey*hy+ez*hz;
                __m256d valid=_mm256_cmp_pd(_mm256_andnot_pd(_mm256_set1_pd(-0.),det),
                                           _mm256_set1_pd(1.e-20),_CMP_GE_OQ);
                det=_mm256_blendv_pd(_mm256_set1_pd(1.),det,valid);
                __m256d tx=_mm256_set1_pd(o.x)-ax,ty=_mm256_set1_pd(o.y)-ay,tz=_mm256_set1_pd(o.z)-az;
                __m256d u=(tx*hx+ty*hy+tz*hz)/det;
                __m256d qx=ty*ez-tz*ey,qy=tz*ex-tx*ez,qz=tx*ey-ty*ex;
                __m256d w=(dx*qx+dy*qy+dz*qz)/det;
                __m256d dist=(fx*qx+fy*qy+fz*qz)/det;
                __m256d lo=_mm256_set1_pd(-1.e-12),hi=_mm256_set1_pd(1.+1.e-12);
                valid=_mm256_and_pd(valid,_mm256_cmp_pd(_mm256_min_pd(u,w),lo,_CMP_GE_OQ));
                valid=_mm256_and_pd(valid,_mm256_cmp_pd(_mm256_max_pd(u,u+w),hi,_CMP_LE_OQ));
                valid=_mm256_and_pd(valid,_mm256_cmp_pd(dist,_mm256_set1_pd(minimum),_CMP_GE_OQ));
                valid=_mm256_and_pd(valid,_mm256_cmp_pd(dist,_mm256_set1_pd(t),_CMP_LE_OQ));
                u32 hit=_mm256_movemask_pd(valid);
                if(hit){
                    double distances[4];
                    _mm256_storeu_pd(distances,dist);
                    do{
                        u32 i=__builtin_ctz(hit);
                        hit&=hit-1;
                        if(distances[i]<=t){
                            tie=(distances[i]==t);
                            if(!tie){t=distances[i];found=int(q.ids[i]);}
                        }
                    }while(hit);
                }
            }
        }
        while(top && (pending[top-1].entry>t || pending[top-1].child.count==0xffffffffu)) --top;
        if(!top)break;
        b=pending[--top].child;
    }
    // Restore binary traversal order on shared faces and coincident geometry.
    return tie ? nearest_binary(p,o,d,t,minimum) : found;
}
#endif

D int nearest(const Params& p,Vec o,Vec d,double& t,float minimum) {
#ifdef RL_X86_PACKETS
    if(p.triangles && reinterpret_cast<const Node*>(p.gas)->count==WIDE_TAG)
        return nearest4(p,o,d,t,minimum);
#endif
    return nearest_binary(p,o,d,t,minimum);
}
