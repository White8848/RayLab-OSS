// C ABI for a single triangle GAS and a non-recursive OptiX 9 pipeline.
// The caller owns the current CUDA context, all device memory and synchronization.
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define API extern "C" __declspec(dllexport)
struct State {
    OptixDeviceContext context;
    OptixModule module;
    OptixProgramGroup groups[3];
    OptixPipeline pipeline;
};
static bool ready = false;  // process-wide table, serialized by the Python wrapper
static constexpr unsigned stride = OPTIX_SBT_RECORD_HEADER_SIZE;
static_assert(stride == 32, "check SBT allocation in gpu_backend.py");

API void rl_close(State* s) {
    if (!s) return;
    if (s->pipeline) optixPipelineDestroy(s->pipeline);
    for (auto g : s->groups) if (g) optixProgramGroupDestroy(g);
    if (s->module) optixModuleDestroy(s->module);
    if (s->context) optixDeviceContextDestroy(s->context);
    free(s);
}

API int rl_create(CUcontext cu, const char* ptx, State** out, unsigned char* records, char* err) {
    char log[4096]={};
    size_t n = sizeof(log);
    State* s = (State*)calloc(1, sizeof(State));
    if (!s) return -1;
    #define CHECK(call) do { n=sizeof(log); log[0]=0; OptixResult r=(call); if (r!=OPTIX_SUCCESS) { \
        snprintf(err,8192,"%s: %d %s %.4000s",#call,(int)r,ready?optixGetErrorName(r):"OptiX initialization failed",log); \
        rl_close(s); return (int)r; } } while(0)
    if (!ready) {
        CHECK(optixInit());
        ready=true;
    }
    OptixDeviceContextOptions options={};
    CHECK(optixDeviceContextCreate(cu, &options, &s->context));
    OptixPipelineCompileOptions pc={};
    pc.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pc.numPayloadValues=2;
    pc.numAttributeValues=2;
    pc.pipelineLaunchParamsVariableName="params";
    pc.usesPrimitiveTypeFlags=OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    OptixModuleCompileOptions mc={};
    mc.debugLevel=OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    CHECK(optixModuleCreate(s->context, &mc, &pc, ptx, strlen(ptx), log, &n, &s->module));
    OptixProgramGroupDesc d[3]={};
    d[0].kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    d[0].raygen.module=s->module;
    // The legacy axisymmetric tracer and the assembly tracer share this bridge.
    d[0].raygen.entryFunctionName=strstr(ptx,"__raygen__led_v4") ? "__raygen__led_v4" : "__raygen__led";
    d[1].kind=OPTIX_PROGRAM_GROUP_KIND_MISS;
    d[1].miss.module=s->module;
    d[1].miss.entryFunctionName="__miss__empty";
    d[2].kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    d[2].hitgroup.moduleCH=s->module;
    d[2].hitgroup.entryFunctionNameCH="__closesthit__triangle";
    OptixProgramGroupOptions go={};
    CHECK(optixProgramGroupCreate(s->context,d,3,&go,log,&n,s->groups));
    OptixPipelineLinkOptions link={};
    link.maxTraceDepth=1; // bounces run in a loop in raygen
    CHECK(optixPipelineCreate(s->context,&pc,&link,s->groups,3,log,&n,&s->pipeline));
    OptixStackSizes sizes[3]={};
    for (int i=0;i<3;i++) {
        CHECK(optixProgramGroupGetStackSize(s->groups[i],&sizes[i],s->pipeline));
        CHECK(optixSbtRecordPackHeader(s->groups[i],records+stride*i));
    }
    unsigned trace = sizes[1].cssMS > sizes[2].cssCH ? sizes[1].cssMS : sizes[2].cssCH;
    CHECK(optixPipelineSetStackSize(s->pipeline,0,0,sizes[0].cssRG+trace,1));
    *out=s;
    return 0;
    #undef CHECK
}

// Query scratch/output sizes with temp=0. On the second call build into those buffers.
API int rl_gas(State* s, CUdeviceptr vertices, unsigned count, CUdeviceptr temp,
               CUdeviceptr buffer, size_t* sizes, OptixTraversableHandle* handle) {
    unsigned flags=OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    OptixBuildInput input={};
    input.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    auto& mesh=input.triangleArray;
    mesh.vertexBuffers=&vertices;
    mesh.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;
    mesh.vertexStrideInBytes=12;
    mesh.numVertices=3*count;
    mesh.numSbtRecords=1;
    mesh.flags=&flags;
    OptixAccelBuildOptions opts={};
    opts.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    opts.operation=OPTIX_BUILD_OPERATION_BUILD;
    if (!temp) {
        OptixAccelBufferSizes b={};
        auto r=optixAccelComputeMemoryUsage(s->context,&opts,&input,1,&b);
        sizes[0]=b.tempSizeInBytes;
        sizes[1]=b.outputSizeInBytes;
        return (int)r;
    }
    return (int)optixAccelBuild(s->context,nullptr,&opts,&input,1,temp,sizes[0],buffer,sizes[1],handle,nullptr,0);
}

API int rl_launch(State* s, CUdeviceptr records, CUdeviceptr args, size_t bytes, unsigned count) {
    OptixShaderBindingTable sbt={};
    sbt.raygenRecord=records;
    sbt.missRecordBase=records+stride;
    sbt.missRecordStrideInBytes=stride;
    sbt.missRecordCount=1;
    sbt.hitgroupRecordBase=records+2*stride;
    sbt.hitgroupRecordStrideInBytes=stride;
    sbt.hitgroupRecordCount=1;
    return (int)optixLaunch(s->pipeline,nullptr,args,bytes,&sbt,count,1,1);
}
