/* Metal runtime for qwasar.
 *
 * Objective-C is confined to this file.  The kernel sources are embedded in the
 * binary as one string (see tools/bin2c.c and the generated
 * qwasar_metal_src.inc) and compiled at startup with newLibraryWithSource:.
 *
 * That choice is deliberate: compiling a .metallib at build time would require
 * the Metal toolchain, which is a separate multi-gigabyte Xcode component that
 * is not installed on a stock macOS box.  The in-framework compiler that
 * newLibraryWithSource: uses is always present.  We pay for it once per source
 * change by caching the resulting pipeline binaries in an MTLBinaryArchive
 * under ~/.cache/qwasar, keyed by a hash of the source. */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <CommonCrypto/CommonDigest.h>

#include "qwasar_gpu.h"

#include "qwasar_metal_src.inc"   /* static const char qwasar_metal_source[] */
#include "qwasar_metal4_src.inc"  /* static const char qwasar_metal4_source[] */

static id<MTLDevice>       g_device;
static id<MTLCommandQueue> g_queue;
static id<MTLLibrary>      g_library;
static id<MTLLibrary>      g_tmm_library;   /* metal4/, built on first use */
static int                 g_tmm_state;     /* 0 untried, 1 built, -1 unavailable */
static id<MTLBinaryArchive> g_archive;
static NSURL              *g_archive_url;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *g_pipelines;
static char                g_device_name[128];
static bool                g_archive_dirty;

/* ---- init ----------------------------------------------------------------- */

static NSString *qw_source_hash(void) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(qwasar_metal_source, (CC_LONG)(sizeof qwasar_metal_source - 1), digest);
    char hex[2 * CC_SHA256_DIGEST_LENGTH + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) snprintf(hex + 2 * i, 3, "%02x", digest[i]);
    return [NSString stringWithUTF8String:hex];
}

/* ~/.cache/qwasar/<source-hash>.bin, created on demand.  Returns nil if the
 * cache directory cannot be made -- caching is an optimisation, never a
 * requirement. */
static NSURL *qw_archive_url(NSString *hash) {
    NSString *home = NSHomeDirectory();
    if (!home) return nil;
    NSString *dir = [home stringByAppendingPathComponent:@".cache/qwasar"];
    NSError *err = nil;
    if (![[NSFileManager defaultManager] createDirectoryAtPath:dir
                                  withIntermediateDirectories:YES
                                                   attributes:nil
                                                        error:&err]) return nil;
    return [NSURL fileURLWithPath:
        [dir stringByAppendingPathComponent:[hash stringByAppendingString:@".bin"]]];
}

bool qw_gpu_init(char *err, size_t errcap) {
    if (g_device) return true;

    @autoreleasepool {
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) {
            snprintf(err, errcap, "no Metal device available");
            return false;
        }
        snprintf(g_device_name, sizeof g_device_name, "%s", [[g_device name] UTF8String]);

        g_queue = [g_device newCommandQueue];
        if (!g_queue) {
            snprintf(err, errcap, "cannot create Metal command queue");
            g_device = nil;
            return false;
        }

        NSError *nserr = nil;
        NSString *source = [NSString stringWithUTF8String:qwasar_metal_source];
        MTLCompileOptions *opts = [MTLCompileOptions new];
        /* Tiling constants come from qwasar_gpu.h so the kernel and the host's
         * dispatch geometry are derived from the same numbers. */
        opts.preprocessorMacros = @{
            @"QW_QMM_BM" : @(QW_QMM_BM),
            @"QW_QMM_BN" : @(QW_QMM_BN),
            @"QW_QMM_BK" : @(QW_QMM_BK),
            @"QW_QMM_SG_M" : @(QW_QMM_SG_M),
            @"QW_QMM_SG_N" : @(QW_QMM_SG_N),
            @"QW_QMVB_B" : @(QW_QMVB_B),
            @"QW_QMVB_ROWS" : @(QW_QMVB_ROWS),
            @"QW_GMM_BM" : @(QW_GMM_BM),
            @"QW_GMM_BN" : @(QW_GMM_BN),
            @"QW_GMM_BK" : @(QW_GMM_BK),
            @"QW_GMM_SG_M" : @(QW_GMM_SG_M),
            @"QW_GMM_SG_N" : @(QW_GMM_SG_N),
            @"QW_ATTN_GQA" : @(QW_ATTN_GQA),
            @"QW_ATTN_GS" : @(QW_ATTN_GS),
        };
        g_library = [g_device newLibraryWithSource:source options:opts error:&nserr];
        if (!g_library) {
            snprintf(err, errcap, "Metal shader compilation failed: %s",
                     [[nserr localizedDescription] UTF8String]);
            g_queue = nil;
            g_device = nil;
            return false;
        }

        g_pipelines = [NSMutableDictionary new];

        /* Pipeline binary cache.  A miss is not an error: we build the archive
         * as pipelines are created and serialise it at shutdown. */
        NSString *hash = qw_source_hash();
        g_archive_url = qw_archive_url(hash);
        MTLBinaryArchiveDescriptor *desc = [MTLBinaryArchiveDescriptor new];
        if (g_archive_url && [[NSFileManager defaultManager]
                                 fileExistsAtPath:[g_archive_url path]])
            desc.url = g_archive_url;
        nserr = nil;
        g_archive = [g_device newBinaryArchiveWithDescriptor:desc error:&nserr];
        if (!g_archive && desc.url) {
            /* Stale or corrupt cache -- start a fresh one. */
            desc.url = nil;
            nserr = nil;
            g_archive = [g_device newBinaryArchiveWithDescriptor:desc error:&nserr];
        }
        g_archive_dirty = false;
    }
    return true;
}

void qw_gpu_shutdown(void) {
    @autoreleasepool {
        if (g_archive && g_archive_url && g_archive_dirty) {
            NSError *err = nil;
            [g_archive serializeToURL:g_archive_url error:&err];
        }
        g_pipelines   = nil;
        g_archive     = nil;
        g_archive_url = nil;
        g_library     = nil;
        g_tmm_library = nil;
        g_tmm_state   = 0;
        g_queue       = nil;
        g_device      = nil;
    }
}

const char *qw_gpu_name(void) { return g_device_name; }

uint64_t qw_gpu_working_set_limit(void) {
    return g_device ? (uint64_t)[g_device recommendedMaxWorkingSetSize] : 0;
}

uint64_t qw_gpu_max_buffer_length(void) {
    return g_device ? (uint64_t)[g_device maxBufferLength] : 0;
}

/* ---- buffers --------------------------------------------------------------
 *
 * qw_buf is an id<MTLBuffer> retained in a CFBridging box.  ARC is on for this
 * file, so handing an object pointer across the C boundary means transferring
 * a +1 retain and releasing it in qw_buf_free. */

qw_buf qw_buf_wrap(void *ptr, size_t len) {
    if (!g_device || !ptr || !len) return NULL;
    /* No copy: `ptr` is an mmap of a safetensors shard, which stays mapped for
     * the engine's lifetime.  Metal requires page alignment here, which mmap
     * guarantees. */
    id<MTLBuffer> b = [g_device newBufferWithBytesNoCopy:ptr
                                                  length:len
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
    return (qw_buf)CFBridgingRetain(b);
}

qw_buf qw_buf_alloc(size_t len) {
    if (!g_device || !len) return NULL;
    id<MTLBuffer> b = [g_device newBufferWithLength:len
                                            options:MTLResourceStorageModeShared];
    return (qw_buf)CFBridgingRetain(b);
}

void qw_buf_free(qw_buf b) {
    if (b) CFBridgingRelease((CFTypeRef)b);
}

void *qw_buf_contents(qw_buf b) {
    if (!b) return NULL;
    return [(__bridge id<MTLBuffer>)b contents];
}

size_t qw_buf_length(qw_buf b) {
    if (!b) return 0;
    return (size_t)[(__bridge id<MTLBuffer>)b length];
}

/* ---- pipelines ------------------------------------------------------------ */

static id<MTLComputePipelineState> qw_pipeline(NSString *name) {
    id<MTLComputePipelineState> ps = g_pipelines[name];
    if (ps) return ps;

    id<MTLFunction> fn = [g_library newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "qwasar: Metal function %s not found\n", [name UTF8String]);
        return nil;
    }

    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    /* Offering the archive lets Metal reuse a cached binary instead of
     * recompiling; on a miss it just builds normally and we add it below. */
    if (g_archive) desc.binaryArchives = @[ g_archive ];

    NSError *err = nil;
    ps = [g_device newComputePipelineStateWithDescriptor:desc
                                                 options:MTLPipelineOptionNone
                                              reflection:nil
                                                   error:&err];
    if (!ps) {
        fprintf(stderr, "qwasar: pipeline %s failed: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
        return nil;
    }
    if (g_archive) {
        NSError *aerr = nil;
        if ([g_archive addComputePipelineFunctionsWithDescriptor:desc error:&aerr])
            g_archive_dirty = true;
    }
    g_pipelines[name] = ps;
    return ps;
}

/* ---- command buffers ------------------------------------------------------
 *
 * One qw_cmd wraps a command buffer and the single compute encoder that every
 * op appends to.  Keeping one encoder for a whole forward pass avoids
 * per-kernel encoder setup and lets Metal overlap dispatches that do not
 * conflict. */

#define QW_CMD_FLUSHED 64

struct qw_cmd_s {
    void *cb;   /* id<MTLCommandBuffer>, +1 retained */
    void *enc;  /* id<MTLComputeCommandEncoder>, +1 retained */
    void *flushed[QW_CMD_FLUSHED];   /* committed by qw_cmd_flush, +1 retained */
    int   n_flushed;
    int   parallel;   /* qw_cmd_parallel depth: >0, a concurrent encoder */
    void *scratch;    /* id<MTLBuffer>, +1 retained: split-K partial sums */
    size_t scratch_len;
    char  err[256];
};

/* Encoders are serial: each dispatch sees everything before it.  Inside
 * qw_cmd_parallel the command switches to a concurrent encoder, whose
 * dispatches Metal may overlap, and back to a serial one after.  Concurrent
 * encoders throughout, with a barrier after every dependent dispatch,
 * measured 4% slower on a Flash-Next token than serial ones. */
static id<MTLComputeCommandEncoder> qw_new_encoder(id<MTLCommandBuffer> cb, bool concurrent) {
    return concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                      : [cb computeCommandEncoder];
}

static void qw_cmd_end_encoding(qw_cmd c);

/* QWASAR_NO_PARALLEL=1: regions stay serial -- the same results, for telling
 * a race from anything else. */
static int g_no_parallel = -1;

void qw_cmd_parallel(qw_cmd c, bool on) {
    if (g_no_parallel < 0) {
        const char *v = getenv("QWASAR_NO_PARALLEL");
        g_no_parallel = v && *v && strcmp(v, "0");
    }
    if (!c || !c->enc || g_no_parallel) return;
    if (on ? c->parallel++ > 0 : (c->parallel == 0 || --c->parallel > 0)) return;
    qw_cmd_end_encoding(c);
    @autoreleasepool {
        c->enc = (void *)CFBridgingRetain(qw_new_encoder((__bridge id<MTLCommandBuffer>)c->cb, on));
    }
}

qw_cmd qw_cmd_begin(void) {
    if (!g_queue) return NULL;
    qw_cmd c = calloc(1, sizeof *c);
    if (!c) return NULL;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = qw_new_encoder(cb, false);
        c->cb  = (void *)CFBridgingRetain(cb);
        c->enc = (void *)CFBridgingRetain(enc);
    }
    return c;
}

static void qw_cmd_end_encoding(qw_cmd c) {
    if (!c->enc) return;
    [(__bridge id<MTLComputeCommandEncoder>)c->enc endEncoding];
    CFBridgingRelease((CFTypeRef)c->enc);
    c->enc = NULL;
}

void qw_cmd_commit(qw_cmd c) {
    if (!c || !c->cb) return;
    qw_cmd_end_encoding(c);
    [(__bridge id<MTLCommandBuffer>)c->cb commit];
}

void qw_cmd_flush(qw_cmd c) {
    if (!c || !c->cb || c->n_flushed == QW_CMD_FLUSHED) return;
    qw_cmd_end_encoding(c);
    @autoreleasepool {
        [(__bridge id<MTLCommandBuffer>)c->cb commit];
        c->flushed[c->n_flushed++] = c->cb;
        id<MTLCommandBuffer> nb = [g_queue commandBuffer];
        c->cb  = (void *)CFBridgingRetain(nb);
        c->enc = (void *)CFBridgingRetain(qw_new_encoder(nb, c->parallel > 0));
    }
}

static void qw_cmd_release_flushed(qw_cmd c) {
    for (int i = 0; i < c->n_flushed; i++) CFBridgingRelease((CFTypeRef)c->flushed[i]);
    c->n_flushed = 0;
}

void qw_cmd_wait(qw_cmd c) {
    if (!c || !c->cb) return;
    qw_cmd_end_encoding(c);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)c->cb;
        [cb commit];
        [cb waitUntilCompleted];
        /* One queue runs its buffers in order, so these are done; the first
         * error is the one worth reporting. */
        for (int i = 0; i < c->n_flushed && !c->err[0]; i++) {
            id<MTLCommandBuffer> fb = (__bridge id<MTLCommandBuffer>)c->flushed[i];
            [fb waitUntilCompleted];
            if ([fb error])
                snprintf(c->err, sizeof c->err, "%s",
                         [[[fb error] localizedDescription] UTF8String]);
        }
        if ([cb error] && !c->err[0])
            snprintf(c->err, sizeof c->err, "%s",
                     [[[cb error] localizedDescription] UTF8String]);
    }
    qw_cmd_release_flushed(c);
}

void qw_cmd_sync(qw_cmd c) {
    if (!c || !c->cb) return;
    qw_cmd_end_encoding(c);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)c->cb;
        [cb commit];
        [cb waitUntilCompleted];
        for (int i = 0; i < c->n_flushed && !c->err[0]; i++) {
            id<MTLCommandBuffer> fb = (__bridge id<MTLCommandBuffer>)c->flushed[i];
            [fb waitUntilCompleted];
            if ([fb error])
                snprintf(c->err, sizeof c->err, "%s",
                         [[[fb error] localizedDescription] UTF8String]);
        }
        if ([cb error] && !c->err[0])
            snprintf(c->err, sizeof c->err, "%s",
                     [[[cb error] localizedDescription] UTF8String]);
        qw_cmd_release_flushed(c);
        CFBridgingRelease((CFTypeRef)c->cb);
        id<MTLCommandBuffer> nb = [g_queue commandBuffer];
        c->cb  = (void *)CFBridgingRetain(nb);
        c->enc = (void *)CFBridgingRetain(qw_new_encoder(nb, c->parallel > 0));
    }
}

/* ---- residency -------------------------------------------------------------
 *
 * The weights are kept resident for as long as a model is loaded.  Between
 * command buffers a Metal buffer is ordinary memory to the VM, and weights
 * copied out for alignment are anonymous memory: an idle server, or the gaps
 * profiling leaves, and the system compresses and swaps them -- measured, with
 * a third of memory free -- so the next token reads its weights back from
 * disk.  A residency set attached to the queue holds them in place.  The load
 * checked beforehand that they fit (qw_memory_check). */
qw_residency qw_residency_new(qw_buf *bufs, int32_t n) {
    if (!g_device || !g_queue || n <= 0) return NULL;
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
            d.label = @"qwasar weights";
            d.initialCapacity = (NSUInteger)n;
            NSError *err = nil;
            id<MTLResidencySet> set = [g_device newResidencySetWithDescriptor:d error:&err];
            if (!set) return NULL;
            for (int32_t i = 0; i < n; i++)
                if (bufs[i]) [set addAllocation:(__bridge id<MTLBuffer>)bufs[i]];
            [set commit];
            [set requestResidency];
            [g_queue addResidencySet:set];
            return (qw_residency)CFBridgingRetain(set);
        }
    }
    return NULL;
}

void qw_residency_free(qw_residency r) {
    if (!r) return;
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> set = (id<MTLResidencySet>)CFBridgingRelease(r);
        if (g_queue) [g_queue removeResidencySet:set];
        [set endResidency];
    }
}

/* ---- profiling -------------------------------------------------------------
 *
 * QWASAR_PROFILE=1: every qw_cmd_mark() ends the command buffer so far,
 * submits it, waits, and charges its GPU time (GPUEndTime - GPUStartTime) to
 * the mark's label, then carries on in a fresh buffer inside the same qw_cmd.
 * The waits cost wall time, not GPU time, so the table measures the kernels.
 * Off -- one getenv, then a flag test per mark -- it changes nothing. */
#define QW_PROF_MAX 64
static struct { const char *label; double seconds; long calls; } g_prof[QW_PROF_MAX];
static int g_prof_n;
static int g_prof_on = -1;

bool qw_prof_enabled(void) {
    if (g_prof_on < 0) {
        const char *v = getenv("QWASAR_PROFILE");
        g_prof_on = v && *v && strcmp(v, "0");
    }
    return g_prof_on == 1;
}

void qw_cmd_mark(qw_cmd c, const char *label) {
    if (!c || !c->cb || !qw_prof_enabled()) return;
    double gpu = 0.0;
    qw_cmd_end_encoding(c);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)c->cb;
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb error] && !c->err[0])
            snprintf(c->err, sizeof c->err, "%s", [[[cb error] localizedDescription] UTF8String]);
        gpu = [cb GPUEndTime] - [cb GPUStartTime];
        CFBridgingRelease((CFTypeRef)c->cb);
        id<MTLCommandBuffer> nb = [g_queue commandBuffer];
        c->cb  = (void *)CFBridgingRetain(nb);
        c->enc = (void *)CFBridgingRetain(qw_new_encoder(nb, c->parallel > 0));
    }
    int i = 0;
    while (i < g_prof_n && strcmp(g_prof[i].label, label)) i++;
    if (i == g_prof_n) {
        if (g_prof_n == QW_PROF_MAX) return;
        g_prof[g_prof_n++].label = label;
    }
    g_prof[i].seconds += gpu;
    g_prof[i].calls++;
}

void qw_prof_report(FILE *out, long tokens) {
    if (!g_prof_n) return;
    double total = 0.0;
    for (int i = 0; i < g_prof_n; i++) total += g_prof[i].seconds;
    fprintf(out, "GPU time by section%s:\n", tokens > 0 ? ", per decoded token" : "");
    for (int i = 0; i < g_prof_n; i++)
        fprintf(out, "  %-22s %8.3f ms  %5.1f%%  (%ld marks)\n", g_prof[i].label,
                1e3 * g_prof[i].seconds / (tokens > 0 ? (double)tokens : 1.0),
                100.0 * g_prof[i].seconds / (total > 0 ? total : 1.0), g_prof[i].calls);
    fprintf(out, "  %-22s %8.3f ms\n", "total",
            1e3 * total / (tokens > 0 ? (double)tokens : 1.0));
}

/* Entries are reused by label order, so their sums go too -- a decode table
 * once carried the prefill's time in it. */
void qw_prof_reset(void) { memset(g_prof, 0, sizeof g_prof); g_prof_n = 0; }

const char *qw_cmd_error(qw_cmd c) {
    return (c && c->err[0]) ? c->err : NULL;
}

void qw_cmd_free(qw_cmd c) {
    if (!c) return;
    if (c->scratch) CFBridgingRelease((CFTypeRef)c->scratch);
    qw_cmd_end_encoding(c);
    /* Flushed and never waited for: let them finish before their buffers go. */
    for (int i = 0; i < c->n_flushed; i++)
        [(__bridge id<MTLCommandBuffer>)c->flushed[i] waitUntilCompleted];
    qw_cmd_release_flushed(c);
    if (c->cb) CFBridgingRelease((CFTypeRef)c->cb);
    free(c);
}

/* A quantised kernel specialised for its group: the function constant
 * qw_qgroup_fc, one pipeline per (kernel, group).  Metal will not build a
 * pipeline from a function that reads a function constant without one, even
 * an optional constant, so 64 is specialised too. */
static id<MTLComputePipelineState> qw_pipeline_q(NSString *name, int32_t group) {
    if (group == 0) group = 64;
    NSString *key = [NSString stringWithFormat:@"%@/g%d", name, group];
    id<MTLComputePipelineState> ps = g_pipelines[key];
    if (ps) return ps;

    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    uint32_t g = (uint32_t)group;
    [cv setConstantValue:&g type:MTLDataTypeUInt atIndex:0];
    NSError *err = nil;
    id<MTLFunction> fn = [g_library newFunctionWithName:name constantValues:cv error:&err];
    if (!fn) {
        fprintf(stderr, "qwasar: Metal function %s (group %d): %s\n", [name UTF8String], group,
                [[err localizedDescription] UTF8String]);
        return nil;
    }
    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    if (g_archive) desc.binaryArchives = @[ g_archive ];
    ps = [g_device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone
                                              reflection:nil error:&err];
    if (!ps) {
        fprintf(stderr, "qwasar: pipeline %s (group %d) failed: %s\n", [name UTF8String], group,
                [[err localizedDescription] UTF8String]);
        return nil;
    }
    if (g_archive && [g_archive addComputePipelineFunctionsWithDescriptor:desc error:nil])
        g_archive_dirty = true;
    g_pipelines[key] = ps;
    return ps;
}

/* ---- ops ------------------------------------------------------------------ */

static void qw_set(id<MTLComputeCommandEncoder> enc, qw_ref r, NSUInteger idx) {
    [enc setBuffer:(__bridge id<MTLBuffer>)r.buf offset:r.off atIndex:idx];
}

typedef struct { uint32_t k, n, rows; } qw_matmul_args;

/* One token's matvec splits K when there are few outputs to spread over the
 * GPU and a long enough input to split: measured at Flash-Next's shapes,
 * 320 x 10240 goes 36 -> 10 us, and 2560 x 640 goes 5 -> 9 us the wrong way. */
#define QW_SPLITK_MAX_N 4096
#define QW_SPLITK_MIN_K 2048

#define QW_MULTI_MAX 4
typedef struct { uint32_t k, count, wide, n[QW_MULTI_MAX], end[QW_MULTI_MAX]; } qw_multi_args;

bool qw_op_qmv_q4_multi(qw_cmd c, qw_ref x, int32_t k, int32_t group,
                        int32_t count, const qw_qmv_part *parts) {
    if (count < 1 || count > QW_MULTI_MAX || k < QW_SPLITK_MIN_K) return false;
    if (!c || !c->enc) return true;
    id<MTLComputePipelineState> ps = qw_pipeline_q(@"qw_qmv_q4_multi_splitk", group);
    if (!ps) return true;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_multi_args args = { (uint32_t)k, (uint32_t)count, 0, { 0 }, { 0 } };
    uint32_t blocks = 0;
    qw_set(enc, x, 0);
    for (int32_t i = 0; i < count; i++) {
        /* Past QW_SPLITK_MAX_N rows, whole rows per simdgroup (8 per group). */
        const bool wide = parts[i].n > QW_SPLITK_MAX_N;
        if (wide) args.wide |= 1u << i;
        blocks += ((uint32_t)parts[i].n + (wide ? 31 : 3)) / (wide ? 32 : 4);
        args.n[i] = (uint32_t)parts[i].n;
        args.end[i] = blocks;
        qw_set(enc, parts[i].w, 2 + 4 * i); qw_set(enc, parts[i].scales, 3 + 4 * i);
        qw_set(enc, parts[i].biases, 4 + 4 * i); qw_set(enc, parts[i].y, 5 + 4 * i);
    }
    /* Unused slots still need a binding; the first part's never gets read. */
    for (int32_t i = count; i < QW_MULTI_MAX; i++) {
        qw_set(enc, parts[0].w, 2 + 4 * i); qw_set(enc, parts[0].scales, 3 + 4 * i);
        qw_set(enc, parts[0].biases, 4 + 4 * i); qw_set(enc, parts[0].y, 5 + 4 * i);
    }
    [enc setBytes:&args length:sizeof args atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * 8, 1, 1)];
    return true;
}

void qw_op_qmv_q4(qw_cmd c, qw_ref y, qw_ref x,
                  qw_ref w, qw_ref scales, qw_ref biases,
                  int32_t k, int32_t n, int32_t rows, int32_t group) {
    if (!c || !c->enc) return;
    /* One token against few outputs: split the input across a threadgroup's
     * simdgroups (metal/qmv.metal, QW_SK_ROWS rows per threadgroup) -- the
     * row-parallel kernel below leaves most of the GPU idle there. */
    if (rows == 1 && n <= QW_SPLITK_MAX_N && k >= QW_SPLITK_MIN_K) {
        id<MTLComputePipelineState> ps = qw_pipeline_q(@"qw_qmv_q4_splitk", group);
        if (!ps) return;
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
        [enc setComputePipelineState:ps];
        qw_set(enc, w, 0); qw_set(enc, scales, 1); qw_set(enc, biases, 2);
        qw_set(enc, x, 3); qw_set(enc, y, 4);
        qw_matmul_args args = { (uint32_t)k, (uint32_t)n, 1 };
        [enc setBytes:&args length:sizeof args atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 3) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32 * 8, 1, 1)];
        return;
    }
    id<MTLComputePipelineState> ps = qw_pipeline_q(@"qw_qmv_q4_g64", group);
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, w, 0);
    qw_set(enc, scales, 1);
    qw_set(enc, biases, 2);
    qw_set(enc, x, 3);
    qw_set(enc, y, 4);
    qw_matmul_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)rows };
    [enc setBytes:&args length:sizeof args atIndex:5];

    /* One simdgroup per QW_QMV_ROWS output rows; 8 simdgroups per threadgroup
     * is the usual sweet spot for a memory-bound kernel on Apple GPUs. */
    const NSUInteger kQmvRows = 4, nsg = 8;
    NSUInteger per_tg = nsg * kQmvRows;
    MTLSize grid = MTLSizeMake(((NSUInteger)n + per_tg - 1) / per_tg, (NSUInteger)rows, 1);
    MTLSize tg   = MTLSizeMake(32 * nsg, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

/* ---- tensor-op matmuls ----------------------------------------------------
 *
 * metal4/ is a library of its own: it needs the Metal 4 language and the
 * MetalPerformancePrimitives headers, and a failure to build it -- an older
 * macOS, a device without tensor ops -- must cost those kernels and nothing
 * else.  So it is compiled on first use rather than at init, and kept out of
 * the binary archive, whose key is the main library's source. */

static id<MTLLibrary> qw_tmm_library(void) {
    if (g_tmm_state) return g_tmm_state > 0 ? g_tmm_library : nil;
    g_tmm_state = -1;
    if (!g_device) return nil;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion4_0;
            opts.preprocessorMacros = @{
                @"QW_TMM_BM" : @(QW_TMM_BM),
                @"QW_TMM_BN" : @(QW_TMM_BN),
                @"QW_TMM_BK" : @(QW_TMM_BK),
                @"QW_TMM_SG" : @(QW_TMM_SG),
                @"QW_TMP_BM" : @(QW_TMP_BM),
                @"QW_TMP_BN" : @(QW_TMP_BN),
                @"QW_TMP_BK" : @(QW_TMP_BK),
                @"QW_TMP_SG" : @(QW_TMP_SG),
                @"QW_TGM_BM" : @(QW_TGM_BM),
                @"QW_TGM_BN" : @(QW_TGM_BN),
                @"QW_TGM_BK" : @(QW_TGM_BK),
                @"QW_TGM_SG" : @(QW_TGM_SG),
                @"QW_AM_BQ" : @(QW_AM_BQ),
                @"QW_AM_BK" : @(QW_AM_BK),
                @"QW_AM_SG" : @(QW_AM_SG),
                @"QW_DS_BK" : @(QW_DS_BK),
                @"QW_DS_SG" : @(QW_DS_SG),
                @"QW_FA_BQ" : @(QW_FA_BQ),
                @"QW_FA_BK" : @(QW_FA_BK),
                @"QW_FA_SG" : @(QW_FA_SG),
                @"QW_FAH_BQ" : @(QW_FAH_BQ),
            };
            NSError *err = nil;
            g_tmm_library = [g_device newLibraryWithSource:[NSString stringWithUTF8String:qwasar_metal4_source]
                                                   options:opts error:&err];
            if (!g_tmm_library) {
                fprintf(stderr, "qwasar: tensor-op kernels unavailable: %s\n",
                        [[err localizedDescription] UTF8String]);
                return nil;
            }
            g_tmm_state = 1;
        }
    }
    return g_tmm_library;
}

static id<MTLComputePipelineState> qw_tmm_pipeline(NSString *name);

bool qw_tmm_available(void) { return qw_tmm_library() != nil; }

bool qw_op_tmm_raw(qw_cmd c, const char *name, const qw_ref *bufs, int nbufs,
                   const void *args, size_t argn, uint32_t gx, uint32_t gy, uint32_t threads) {
    if (!c || !c->enc) return false;
    id<MTLComputePipelineState> ps = qw_tmm_pipeline([NSString stringWithUTF8String:name]);
    if (!ps) return false;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    for (int i = 0; i < nbufs; i++) qw_set(enc, bufs[i], (NSUInteger)i);
    [enc setBytes:args length:argn atIndex:(NSUInteger)nbufs];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    return true;
}

/* An M5 or later: Apple10 is the first family whose GPU cores carry matrix
 * units, and where kernels built around them win.  On an M5 Max it reports
 * Apple10; an M4 stops at Apple9. */
bool qw_gpu_has_matrix_units(void) {
    return g_device && [g_device supportsFamily:MTLGPUFamilyApple10];
}

static id<MTLComputePipelineState> qw_tmm_pipeline(NSString *name) {
    NSString *key = [@"tmm/" stringByAppendingString:name];
    id<MTLComputePipelineState> ps = g_pipelines[key];
    if (ps) return ps;
    id<MTLLibrary> lib = qw_tmm_library();
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    NSError *err = nil;
    ps = [g_device newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) {
        fprintf(stderr, "qwasar: pipeline %s failed: %s\n", [name UTF8String],
                [[err localizedDescription] UTF8String]);
        return nil;
    }
    g_pipelines[key] = ps;
    return ps;
}

bool qw_op_tmm_q4(qw_cmd c, qw_tmm_kind kind, qw_ref y, qw_ref x,
                  qw_ref w, qw_ref scales, qw_ref biases,
                  int32_t k, int32_t n, int32_t rows, int32_t group) {
    if (!c || !c->enc || rows <= 0 || n <= 0) return false;
    if (group == 0) group = 64;
    if (kind != QW_TMM_DEQUANT && kind != QW_TMM_INT4 && kind != QW_TMM_PIPE) return false;
    const bool pipe = kind == QW_TMM_PIPE;
    const NSUInteger bm = pipe ? QW_TMP_BM : QW_TMM_BM, bn = pipe ? QW_TMP_BN : QW_TMM_BN;
    if ((group != 32 && group != 64) || k % (pipe ? QW_TMP_BK : QW_TMM_BK) != 0) return false;
    NSString *name = [NSString stringWithFormat:@"qw_tmm_q4_%s_g%d",
                      kind == QW_TMM_INT4 ? "int4" : pipe ? "pipe" : "dequant", group];
    id<MTLComputePipelineState> ps = qw_tmm_pipeline(name);
    if (!ps) return false;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, w, 0);
    qw_set(enc, scales, 1);
    qw_set(enc, biases, 2);
    qw_set(enc, x, 3);
    qw_set(enc, y, 4);
    qw_matmul_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)rows };
    [enc setBytes:&args length:sizeof args atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + bn - 1) / bn, ((NSUInteger)rows + bm - 1) / bm, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * (pipe ? QW_TMP_SG : QW_TMM_SG), 1, 1)];
    return true;
}

bool qw_op_tmm_q4_xh(qw_cmd c, qw_ref y, qw_ref xh, qw_ref w, qw_ref scales, qw_ref biases,
                     int32_t k, int32_t n, int32_t rows, int32_t group) {
    if (!c || !c->enc || rows <= 0 || n <= 0) return false;
    if (group == 0) group = 64;
    if ((group != 32 && group != 64) || k % QW_TMP_BK != 0) return false;
    id<MTLComputePipelineState> ps = qw_tmm_pipeline([NSString stringWithFormat:@"qw_tmm_q4_pipeh_g%d", group]);
    if (!ps) return false;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, w, 0);
    qw_set(enc, scales, 1);
    qw_set(enc, biases, 2);
    qw_set(enc, xh, 3);
    qw_set(enc, y, 4);
    qw_matmul_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)rows };
    [enc setBytes:&args length:sizeof args atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + QW_TMP_BN - 1) / QW_TMP_BN,
                                          ((NSUInteger)rows + QW_TMP_BM - 1) / QW_TMP_BM, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * QW_TMP_SG, 1, 1)];
    return true;
}

bool qw_op_f32_to_f16(qw_cmd c, qw_ref dst, qw_ref src, size_t n) {
    if (!c || !c->enc || n % 4) return false;
    id<MTLComputePipelineState> ps = qw_tmm_pipeline(@"qw_f32_to_f16");
    if (!ps) return false;
    const uint32_t n4 = (uint32_t)(n / 4);
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, src, 0);
    qw_set(enc, dst, 1);
    [enc setBytes:&n4 length:sizeof n4 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

/* Which kernel qw_op_qmm_q4 runs.  A tensor-op form is the default: on an M4
 * the dequant form measured 2.9-3.0 TFLOP/s on the 27B's MLP shapes against
 * qmm's 1.7-2.0, and took a 2,069-token prefill from 34-38 to 41-50 tok/s
 * with the same greedy output.  On an M5 (Apple10) pipe takes over: 35-40
 * TFLOP/s against dequant's 13-14 and qmm's 10-11 on the M5 Max.  Shapes too
 * narrow to fill the GPU still take qmm's split-K, which the tensor-op kernels
 * do not have, and qmm remains wherever tensor ops are unavailable.
 *
 * QWASAR_TMM overrides: "qmm" for the simdgroup kernel throughout, "dequant",
 * "pipe" or "int4" to force a tensor-op form on every shape, split-K ones
 * included. */
typedef struct { qw_tmm_kind kind; bool forced; } qw_tmm_choice;

static qw_tmm_choice qw_tmm_choose(void) {
    static int state = -1;   /* kind | forced << 4 */
    if (state < 0) {
        const char *v = getenv("QWASAR_TMM");
        if (!v || !*v)                 state = qw_gpu_has_matrix_units() ? QW_TMM_PIPE : QW_TMM_DEQUANT;
        else if (!strcmp(v, "dequant")) state = QW_TMM_DEQUANT | 1 << 4;
        else if (!strcmp(v, "pipe"))    state = QW_TMM_PIPE | 1 << 4;
        else if (!strcmp(v, "int4"))    state = QW_TMM_INT4 | 1 << 4;
        else                            state = 0;   /* "qmm", or anything unrecognised */
    }
    qw_tmm_choice ch = { (qw_tmm_kind)(state & 0xF), (state >> 4) != 0 };
    return ch;
}

bool qw_tmm_pipe_default(void) {
    return qw_tmm_choose().kind == QW_TMM_PIPE && qw_tmm_available();
}

/* The command's scratch for partial results, at least `need` bytes; nil if it
 * cannot be had.  Shared by every split op: a serial encoder orders each
 * split's reduce before the next split writes. */
static id<MTLBuffer> qw_cmd_scratch(qw_cmd c, size_t need) {
    if (c->scratch_len < need) {
        /* Anything already encoded holds its own reference to the old one. */
        if (c->scratch) CFBridgingRelease((CFTypeRef)c->scratch);
        id<MTLBuffer> b = [g_device newBufferWithLength:need options:MTLResourceStorageModePrivate];
        if (!b) { c->scratch = NULL; c->scratch_len = 0; return nil; }
        c->scratch = (void *)CFBridgingRetain(b);
        c->scratch_len = need;
    }
    return (__bridge id<MTLBuffer>)c->scratch;
}

/* Too few output tiles to fill the GPU: split K across threadgroups, each
 * slice's partial product into the command's scratch, then one pass to sum
 * them (metal/qmm.metal).  Below QW_QMM_SPLIT_BELOW tiles, enough slices to
 * make QW_QMM_SPLIT_TILES threadgroups, none shorter than QW_QMM_SPLIT_MIN_K.  Returns false, encoding
 * nothing, where the plain tiles should run. */
#define QW_QMM_SPLIT_BELOW 128
#define QW_QMM_SPLIT_TILES 1024
#define QW_QMM_SPLIT_MIN_K 512

static bool qw_qmm_q4_splitk(qw_cmd c, qw_ref y, qw_ref x, qw_ref w, qw_ref scales, qw_ref biases,
                             int32_t k, int32_t n, int32_t rows, int32_t group, NSUInteger tiles) {
    if (tiles >= QW_QMM_SPLIT_BELOW) return false;
    NSUInteger splits = (QW_QMM_SPLIT_TILES + tiles - 1) / tiles;
    if (splits > (NSUInteger)k / QW_QMM_SPLIT_MIN_K) splits = (NSUInteger)k / QW_QMM_SPLIT_MIN_K;
    if (splits < 2) return false;
    /* Slices whole K steps and whole quantisation groups. */
    const NSUInteger step = QW_QMM_BK > group ? QW_QMM_BK : (NSUInteger)group;
    const uint32_t kslice = (uint32_t)((((NSUInteger)k + splits - 1) / splits + step - 1) / step * step);
    splits = ((NSUInteger)k + kslice - 1) / kslice;

    id<MTLBuffer> part = qw_cmd_scratch(c, (size_t)splits * rows * n * sizeof(float));
    if (!part) return false;

    id<MTLComputePipelineState> ps = qw_pipeline_q(@"qw_qmm_q4_splitk", group);
    id<MTLComputePipelineState> rs = qw_pipeline(@"qw_qmm_reduce");
    if (!ps || !rs) return false;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, w, 0); qw_set(enc, scales, 1); qw_set(enc, biases, 2); qw_set(enc, x, 3);
    [enc setBuffer:part offset:0 atIndex:4];
    qw_matmul_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)rows };
    [enc setBytes:&args length:sizeof args atIndex:5];
    [enc setBytes:&kslice length:sizeof kslice atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + QW_QMM_BN - 1) / QW_QMM_BN,
                                          ((NSUInteger)rows + QW_QMM_BM - 1) / QW_QMM_BM, splits)
        threadsPerThreadgroup:MTLSizeMake(QW_QMM_THREADS, 1, 1)];
    /* In a parallel region the sum has to wait for the slices all the same. */
    if (c->parallel > 0) [enc memoryBarrierWithResources:&part count:1];
    [enc setComputePipelineState:rs];
    [enc setBuffer:part offset:0 atIndex:0];
    qw_set(enc, y, 1);
    const uint32_t ra[2] = { (uint32_t)((size_t)rows * n), (uint32_t)splits };
    [enc setBytes:ra length:sizeof ra atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)rows * n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

static void qw_qmm_q4(qw_cmd c, qw_ref y, qw_ref x, qw_ref xh,
                      qw_ref w, qw_ref scales, qw_ref biases,
                      int32_t k, int32_t n, int32_t rows, int32_t group);

void qw_op_qmm_q4(qw_cmd c, qw_ref y, qw_ref x,
                  qw_ref w, qw_ref scales, qw_ref biases,
                  int32_t k, int32_t n, int32_t rows, int32_t group) {
    qw_qmm_q4(c, y, x, qw_ref_at(NULL, 0), w, scales, biases, k, n, rows, group);
}

/* pipe over xh where pipe is what runs, x everywhere else. */
static bool qw_tmm_q4_x(qw_cmd c, qw_tmm_kind kind, qw_ref y, qw_ref x, qw_ref xh,
                        qw_ref w, qw_ref scales, qw_ref biases,
                        int32_t k, int32_t n, int32_t rows, int32_t group) {
    if (kind == QW_TMM_PIPE && xh.buf
        && qw_op_tmm_q4_xh(c, y, xh, w, scales, biases, k, n, rows, group)) return true;
    return qw_op_tmm_q4(c, kind, y, x, w, scales, biases, k, n, rows, group);
}

static void qw_qmm_q4(qw_cmd c, qw_ref y, qw_ref x, qw_ref xh,
                      qw_ref w, qw_ref scales, qw_ref biases,
                      int32_t k, int32_t n, int32_t rows, int32_t group) {
    if (!c || !c->enc) return;
    /* The tile walks K in steps of 32 with no remainder handling; every
     * projection in this model has k divisible by 64, so refuse loudly rather
     * than compute a truncated dot product. */
    if (k % QW_QMM_BK != 0) {
        fprintf(stderr, "qwasar: qmm needs k divisible by %d, got %d\n", QW_QMM_BK, k);
        return;
    }
    const qw_tmm_choice tmm = qw_tmm_choose();
    if (tmm.forced && qw_tmm_q4_x(c, tmm.kind, y, x, xh, w, scales, biases, k, n, rows, group)) return;
    /* pipe outruns qmm's split-K on narrow shapes too, once it has a few
     * tiles to spread: on the M5 Max Flash-Next's mixer down-projection
     * (n 320, 1024 rows, 48 tiles) 0.49 -> 0.24 ms, its delta gates (n 64,
     * 16 tiles) 0.24 -> 0.20; the 27B's gates at 256 rows (4 tiles) stay
     * faster split, 0.21 against 0.27. */
    if (tmm.kind == QW_TMM_PIPE
        && ((NSUInteger)n + QW_TMP_BN - 1) / QW_TMP_BN * (((NSUInteger)rows + QW_TMP_BM - 1) / QW_TMP_BM) >= 16
        && qw_tmm_q4_x(c, tmm.kind, y, x, xh, w, scales, biases, k, n, rows, group)) return;
    const NSUInteger tiles_n = ((NSUInteger)n + QW_QMM_BN - 1) / QW_QMM_BN;
    const NSUInteger tiles_m = ((NSUInteger)rows + QW_QMM_BM - 1) / QW_QMM_BM;
    if (qw_qmm_q4_splitk(c, y, x, w, scales, biases, k, n, rows, group, tiles_n * tiles_m)) return;
    if (tmm.kind && qw_tmm_q4_x(c, tmm.kind, y, x, xh, w, scales, biases, k, n, rows, group)) return;
    id<MTLComputePipelineState> ps = qw_pipeline_q(@"qw_qmm_q4_g64", group);
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, w, 0);
    qw_set(enc, scales, 1);
    qw_set(enc, biases, 2);
    qw_set(enc, x, 3);
    qw_set(enc, y, 4);
    qw_matmul_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)rows };
    [enc setBytes:&args length:sizeof args atIndex:5];

    MTLSize grid = MTLSizeMake(((NSUInteger)n + QW_QMM_BN - 1) / QW_QMM_BN,
                               ((NSUInteger)rows + QW_QMM_BM - 1) / QW_QMM_BM, 1);
    [enc dispatchThreadgroups:grid
        threadsPerThreadgroup:MTLSizeMake(QW_QMM_THREADS, 1, 1)];
}

/* Blocks of QW_QMVB_B tokens, each block one pass over the weights.  The
 * remainder is a short block rather than a separate path: the kernel predicates
 * its dead token lanes off, and the arithmetic that wastes is arithmetic this
 * kernel has to spare. */
void qw_op_qmvb_q4(qw_cmd c, qw_ref y, qw_ref x,
                   qw_ref w, qw_ref scales, qw_ref biases,
                   int32_t k, int32_t n, int32_t rows, int32_t group) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline_q(@"qw_qmvb_q4_g64", group);
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, w, 0);
    qw_set(enc, scales, 1);
    qw_set(enc, biases, 2);

    const NSUInteger nsg = 8;
    NSUInteger per_tg = nsg * QW_QMVB_ROWS;
    MTLSize grid = MTLSizeMake(((NSUInteger)n + per_tg - 1) / per_tg, 1, 1);
    MTLSize tg   = MTLSizeMake(32 * nsg, 1, 1);

    for (int32_t base = 0; base < rows; base += QW_QMVB_B) {
        int32_t block = rows - base;
        if (block > QW_QMVB_B) block = QW_QMVB_B;
        qw_set(enc, qw_ref_offset(x, (size_t)base * k * sizeof(float)), 3);
        qw_set(enc, qw_ref_offset(y, (size_t)base * n * sizeof(float)), 4);
        qw_matmul_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)block };
        [enc setBytes:&args length:sizeof args atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
}

/* Dense bf16, blocked exactly like qw_op_qmvb_q4.  Only the MTP head uses it. */
typedef struct { uint32_t k, n, rows; } qw_dmv_small_args;

void qw_op_dmat_bf16(qw_cmd c, qw_ref y, qw_ref x, qw_ref w,
                     int32_t k, int32_t n, int32_t rows) {
    if (!c || !c->enc) return;
    /* Few outputs and a long input: a threadgroup per (row, output) instead
     * of per block of output rows (metal/dense.metal). */
    if (n <= 16 && k >= 1024) {
        id<MTLComputePipelineState> ps = qw_pipeline(@"qw_dmv_small_bf16");
        if (!ps) return;
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
        [enc setComputePipelineState:ps];
        qw_set(enc, w, 0); qw_set(enc, x, 1); qw_set(enc, y, 2);
        qw_dmv_small_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)rows };
        [enc setBytes:&args length:sizeof args atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows * (NSUInteger)n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_dmvb_bf16");
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, w, 0);

    const NSUInteger nsg = 8;
    NSUInteger per_tg = nsg * QW_QMVB_ROWS;
    MTLSize grid = MTLSizeMake(((NSUInteger)n + per_tg - 1) / per_tg, 1, 1);
    MTLSize tg   = MTLSizeMake(32 * nsg, 1, 1);

    for (int32_t base = 0; base < rows; base += QW_QMVB_B) {
        int32_t block = rows - base;
        if (block > QW_QMVB_B) block = QW_QMVB_B;
        qw_set(enc, qw_ref_offset(x, (size_t)base * k * sizeof(float)), 1);
        qw_set(enc, qw_ref_offset(y, (size_t)base * n * sizeof(float)), 2);
        qw_matmul_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)block };
        [enc setBytes:&args length:sizeof args atIndex:3];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
}

/* Blocks of QW_QMVB_B tokens below the matmul's crossover, tiles above it.
 * The vision tower is the only caller and is always above it in practice, but
 * a one-patch image should still work. */
void qw_op_dmm_bf16(qw_cmd c, qw_ref y, qw_ref x, qw_ref w,
                    int32_t k, int32_t n, int32_t rows) {
    if (!c || !c->enc) return;
    if (rows < QW_QMM_MIN_ROWS || k % QW_QMM_BK != 0) {
        qw_op_dmat_bf16(c, y, x, w, k, n, rows);
        return;
    }
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_dmm_bf16");
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, w, 0);
    qw_set(enc, x, 1);
    qw_set(enc, y, 2);
    qw_matmul_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)rows };
    [enc setBytes:&args length:sizeof args atIndex:3];
    MTLSize grid = MTLSizeMake(((NSUInteger)n + QW_QMM_BN - 1) / QW_QMM_BN,
                               ((NSUInteger)rows + QW_QMM_BM - 1) / QW_QMM_BM, 1);
    [enc dispatchThreadgroups:grid
        threadsPerThreadgroup:MTLSizeMake(QW_QMM_THREADS, 1, 1)];
}

void qw_op_qmat_q4(qw_cmd c, qw_ref y, qw_ref x,
                   qw_ref w, qw_ref scales, qw_ref biases,
                   int32_t k, int32_t n, int32_t rows, int32_t group) {
    qw_op_qmat_q4_xh(c, y, x, qw_ref_at(NULL, 0), w, scales, biases, k, n, rows, group);
}

void qw_op_qmat_q4_xh(qw_cmd c, qw_ref y, qw_ref x, qw_ref xh,
                      qw_ref w, qw_ref scales, qw_ref biases,
                      int32_t k, int32_t n, int32_t rows, int32_t group) {
    if (rows >= QW_QMM_MIN_ROWS && k % 32 == 0)
        qw_qmm_q4(c, y, x, xh, w, scales, biases, k, n, rows, group);
    else if (rows > 1)
        qw_op_qmvb_q4(c, y, x, w, scales, biases, k, n, rows, group);
    else
        qw_op_qmv_q4(c, y, x, w, scales, biases, k, n, rows, group);
}

typedef struct { uint32_t dim, rows; float eps, out_scale; uint32_t has_weight, half_out; } qw_norm_args;

/* One threadgroup per row.  Width is capped at the row length rounded up to a
 * simd, so the dim-128 gated-delta norms do not launch 256 idle threads. */
static MTLSize qw_norm_threads(int32_t dim) {
    NSUInteger t = ((NSUInteger)dim + 31) / 32 * 32;
    if (t > 256) t = 256;
    if (t < 32)  t = 32;
    return MTLSizeMake(t, 1, 1);
}

void qw_op_rms_norm(qw_cmd c, qw_ref y, qw_ref x, qw_ref weight,
                    int32_t dim, int32_t rows, float eps, float out_scale) {
    qw_op_rms_norm_h(c, y, qw_ref_at(NULL, 0), x, weight, dim, rows, eps, out_scale);
}

void qw_op_rms_norm_h(qw_cmd c, qw_ref y, qw_ref yh, qw_ref x, qw_ref weight,
                      int32_t dim, int32_t rows, float eps, float out_scale) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_rms_norm");
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, x, 0);
    /* An absent weight still needs a bound buffer; the kernel guards on the
     * has_weight flag rather than on the pointer.  So does an absent yh. */
    qw_set(enc, weight.buf ? weight : x, 1);
    qw_set(enc, y, 2);
    qw_norm_args args = { (uint32_t)dim, (uint32_t)rows, eps, out_scale,
                          weight.buf ? 1u : 0u, yh.buf ? 1u : 0u };
    [enc setBytes:&args length:sizeof args atIndex:3];
    qw_set(enc, yh.buf ? yh : y, 4);
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
        threadsPerThreadgroup:qw_norm_threads(dim)];
}

void qw_op_rms_norm_concat(qw_cmd c, qw_ref y, qw_ref e, qw_ref we,
                           qw_ref h, qw_ref wh, int32_t dim, int32_t rows,
                           float eps) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_rms_norm_concat");
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, e, 0);
    qw_set(enc, we, 1);
    qw_set(enc, h, 2);
    qw_set(enc, wh, 3);
    qw_set(enc, y, 4);
    qw_norm_args args = { (uint32_t)dim, (uint32_t)rows, eps, 1.0f, 1u, 0u };
    [enc setBytes:&args length:sizeof args atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
        threadsPerThreadgroup:qw_norm_threads(dim)];
}

void qw_op_layer_norm(qw_cmd c, qw_ref y, qw_ref x, qw_ref weight, qw_ref bias,
                      int32_t dim, int32_t rows, float eps) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_layer_norm");
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, x, 0);
    qw_set(enc, weight, 1);
    qw_set(enc, bias, 2);
    qw_set(enc, y, 3);
    qw_norm_args args = { (uint32_t)dim, (uint32_t)rows, eps, 1.0f, 1u, 0u };
    [enc setBytes:&args length:sizeof args atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
        threadsPerThreadgroup:qw_norm_threads(dim)];
}

void qw_op_gelu_tanh(qw_cmd c, qw_ref y, int32_t n) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_gelu_tanh");
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, y, 0);
    uint32_t nn = (uint32_t)n;
    [enc setBytes:&nn length:sizeof nn atIndex:1];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void qw_op_add_bias(qw_cmd c, qw_ref y, qw_ref bias, int32_t dim, int32_t rows) {
    if (!c || !c->enc || !bias.buf) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_add_bias");
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, y, 0);
    qw_set(enc, bias, 1);
    uint32_t args[2] = { (uint32_t)dim, (uint32_t)rows };
    [enc setBytes:args length:sizeof args atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)dim, (NSUInteger)rows, 1)
   threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
}

void qw_op_rope_2d(qw_cmd c, qw_ref x, qw_ref angles,
                   int32_t tokens, int32_t heads, int32_t dim, int32_t stride) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_rope_2d");
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, x, 0);
    qw_set(enc, angles, 1);
    uint32_t args[4] = { (uint32_t)tokens, (uint32_t)heads, (uint32_t)dim,
                         (uint32_t)stride };
    [enc setBytes:args length:sizeof args atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)(dim / 2), (NSUInteger)heads,
                                     (NSUInteger)tokens)
   threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void qw_op_vision_attn(qw_cmd c, qw_ref out, qw_ref qkv, int32_t tokens,
                       int32_t heads, int32_t dim, int32_t segment, float scale) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_vision_attn");
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, qkv, 0);
    qw_set(enc, out, 1);
    uint32_t args[4] = { (uint32_t)tokens, (uint32_t)heads, (uint32_t)dim,
                         (uint32_t)segment };
    [enc setBytes:args length:sizeof args atIndex:2];
    [enc setBytes:&scale length:sizeof scale atIndex:3];
    /* One threadgroup per (query, head); the head dim is small, so a single
     * simdgroup covers it and the reduction stays inside one shuffle. */
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tokens, (NSUInteger)heads, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void qw_op_rms_norm_gated(qw_cmd c, qw_ref y, qw_ref x, qw_ref weight, qw_ref gate,
                          int32_t dim, int32_t rows, float eps, float out_scale) {
    qw_op_rms_norm_gated_h(c, y, qw_ref_at(NULL, 0), x, weight, gate, dim, rows, eps, out_scale);
}

void qw_op_rms_norm_gated_h(qw_cmd c, qw_ref y, qw_ref yh, qw_ref x, qw_ref weight, qw_ref gate,
                            int32_t dim, int32_t rows, float eps, float out_scale) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_rms_norm_gated");
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, x, 0);
    qw_set(enc, weight.buf ? weight : x, 1);
    qw_set(enc, gate, 2);
    qw_set(enc, y, 3);
    qw_norm_args args = { (uint32_t)dim, (uint32_t)rows, eps, out_scale,
                          weight.buf ? 1u : 0u, yh.buf ? 1u : 0u };
    [enc setBytes:&args length:sizeof args atIndex:4];
    qw_set(enc, yh.buf ? yh : y, 5);
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
        threadsPerThreadgroup:qw_norm_threads(dim)];
}

typedef struct { uint32_t n, half_out; } qw_binary_args;

typedef struct { uint32_t channels, rows, n_snap, snap_stride; } qw_conv_args;

void qw_op_conv1d_causal_silu(qw_cmd c, qw_ref y, qw_ref x, qw_ref state,
                              qw_ref weight, int32_t channels, int32_t rows,
                              int32_t ksize, qw_ref snap, int32_t n_snap,
                              int32_t snap_stride) {
    if (!c || !c->enc) return;
    /* The kernel unrolls a fixed 4-tap window (metal/conv1d.metal); refuse
     * rather than silently convolving the wrong support. */
    if (ksize != 4) {
        fprintf(stderr, "qwasar: conv kernel size %d unsupported (expected 4)\n", ksize);
        return;
    }
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_conv1d_causal_silu");
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, x, 0);
    qw_set(enc, state, 1);
    qw_set(enc, weight, 2);
    qw_set(enc, y, 3);
    qw_conv_args args = { (uint32_t)channels, (uint32_t)rows,
                          (uint32_t)n_snap, (uint32_t)snap_stride };
    [enc setBytes:&args length:sizeof args atIndex:4];
    /* Metal wants every argument bound whether or not the kernel reads it; the
     * count is what decides, so an unused snapshot aliases the state. */
    qw_set(enc, n_snap > 0 ? snap : state, 5);
    [enc dispatchThreads:MTLSizeMake((NSUInteger)channels, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t rows, hv; } qw_gdn_gate_args;

void qw_op_gdn_gates(qw_cmd c, qw_ref g, qw_ref beta, qw_ref a, qw_ref b,
                     qw_ref A_log, qw_ref dt_bias, int32_t n_v_heads, int32_t rows) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_gdn_gates");
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, a, 0);
    qw_set(enc, b, 1);
    qw_set(enc, A_log, 2);
    qw_set(enc, dt_bias, 3);
    qw_set(enc, g, 4);
    qw_set(enc, beta, 5);
    qw_gdn_gate_args args = { (uint32_t)rows, (uint32_t)n_v_heads };
    [enc setBytes:&args length:sizeof args atIndex:6];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)(rows * n_v_heads), 1, 1)
   threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

typedef struct { uint32_t rows, hk, hv, gqa, n_snap, snap_stride, prep; float l2eps, q_scale, k_scale; } qw_gdn_args;

static void qw_gated_delta_encode(qw_cmd c, qw_ref y, qw_ref q, qw_ref k, qw_ref v,
                                  qw_ref g, qw_ref beta, qw_ref state,
                                  int32_t hk, int32_t hv, int32_t dk, int32_t dv, int32_t rows,
                                  qw_ref snap, int32_t n_snap, int32_t snap_stride,
                                  const qw_gdn_prep *prep) {
    if (!c || !c->enc) return;
    /* The per-lane state array is sized at compile time; see the comment at the
     * top of metal/gated_delta.metal. */
    if (dk != 128 || dv != 128) {
        fprintf(stderr, "qwasar: gated-delta head dims %dx%d unsupported "
                        "(kernel is built for 128x128)\n", dk, dv);
        return;
    }
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_gated_delta");
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, q, 0);
    qw_set(enc, k, 1);
    qw_set(enc, v, 2);
    qw_set(enc, g, 3);
    qw_set(enc, beta, 4);
    qw_set(enc, state, 5);
    qw_set(enc, y, 6);
    qw_gdn_args args = { (uint32_t)rows, (uint32_t)hk, (uint32_t)hv,
                         (uint32_t)(hv / hk), (uint32_t)n_snap,
                         (uint32_t)snap_stride, prep ? 1u : 0u,
                         prep ? prep->l2eps : 0.0f, prep ? prep->q_scale : 0.0f,
                         prep ? prep->k_scale : 0.0f };
    [enc setBytes:&args length:sizeof args atIndex:7];
    qw_set(enc, n_snap > 0 ? snap : state, 8);
    /* Unused without prep, but every declared buffer needs a binding. */
    qw_set(enc, prep ? prep->a : state, 9);
    qw_set(enc, prep ? prep->b : state, 10);
    qw_set(enc, prep ? prep->A_log : state, 11);
    qw_set(enc, prep ? prep->dt_bias : state, 12);

    /* One simdgroup per (head, value row): x spans the key dim, y the value
     * rows, z the heads.  A (32,4,1) threadgroup keeps each simdgroup's 32
     * lanes contiguous in x, which is what makes simd_sum reduce over the key
     * dimension. */
    [enc dispatchThreads:MTLSizeMake(32, (NSUInteger)dv, (NSUInteger)hv)
   threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

void qw_op_gated_delta(qw_cmd c, qw_ref y, qw_ref q, qw_ref k, qw_ref v,
                       qw_ref g, qw_ref beta, qw_ref state,
                       int32_t hk, int32_t hv, int32_t dk, int32_t dv, int32_t rows,
                       qw_ref snap, int32_t n_snap, int32_t snap_stride) {
    qw_gated_delta_encode(c, y, q, k, v, g, beta, state, hk, hv, dk, dv, rows,
                          snap, n_snap, snap_stride, NULL);
}

void qw_op_gated_delta_prep(qw_cmd c, qw_ref y, qw_ref q, qw_ref k, qw_ref v,
                            const qw_gdn_prep *prep, qw_ref state,
                            int32_t hk, int32_t hv, int32_t dk, int32_t dv, int32_t rows,
                            qw_ref snap, int32_t n_snap, int32_t snap_stride) {
    qw_gated_delta_encode(c, y, q, k, v, state, state, state, hk, hv, dk, dv, rows,
                          snap, n_snap, snap_stride, prep);
}

typedef struct { uint32_t hidden, n_tokens; } qw_embed_args;

void qw_op_embed_q4(qw_cmd c, qw_ref y, qw_ref tokens,
                    qw_ref w, qw_ref scales, qw_ref biases,
                    int32_t hidden, int32_t n_tokens, int32_t group) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline_q(@"qw_embed_q4", group);
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, w, 0);
    qw_set(enc, scales, 1);
    qw_set(enc, biases, 2);
    qw_set(enc, tokens, 3);
    qw_set(enc, y, 4);
    qw_embed_args args = { (uint32_t)hidden, (uint32_t)n_tokens };
    [enc setBytes:&args length:sizeof args atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

typedef struct { uint32_t rows, heads, head_dim, rotary_dim; float mscale; } qw_rope_args;

void qw_op_rope_partial(qw_cmd c, qw_ref x, qw_ref pos, qw_ref axis, qw_ref inv_freq,
                        int32_t rows, int32_t heads, int32_t head_dim, int32_t rotary_dim,
                        float mscale) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_rope_partial");
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, x, 0);
    qw_set(enc, pos, 1);
    qw_set(enc, axis, 2);
    qw_set(enc, inv_freq, 3);
    qw_rope_args args = { (uint32_t)rows, (uint32_t)heads,
                          (uint32_t)head_dim, (uint32_t)rotary_dim, mscale };
    [enc setBytes:&args length:sizeof args atIndex:4];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)(rotary_dim / 2),
                                     (NSUInteger)(rows * heads), 1)
   threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

void qw_op_add_inplace(qw_cmd c, qw_ref y, qw_ref x, int32_t n) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_add_inplace");
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, y, 0);
    qw_set(enc, x, 1);
    qw_binary_args args = { (uint32_t)n, 0u };
    [enc setBytes:&args length:sizeof args atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void qw_op_mul_sigmoid(qw_cmd c, qw_ref y, qw_ref gate, int32_t n) {
    qw_op_mul_sigmoid_h(c, y, qw_ref_at(NULL, 0), gate, n);
}

void qw_op_mul_sigmoid_h(qw_cmd c, qw_ref y, qw_ref yh, qw_ref gate, int32_t n) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_mul_sigmoid");
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, y, 0);
    qw_set(enc, gate, 1);
    qw_binary_args args = { (uint32_t)n, yh.buf ? 1u : 0u };
    [enc setBytes:&args length:sizeof args atIndex:2];
    qw_set(enc, yh.buf ? yh : y, 3);
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t rows, src_stride, offset, len; } qw_slice_args;

void qw_op_slice_rows(qw_cmd c, qw_ref dst, qw_ref src,
                      int32_t rows, int32_t src_stride, int32_t offset, int32_t len) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_slice_rows");
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, src, 0);
    qw_set(enc, dst, 1);
    qw_slice_args args = { (uint32_t)rows, (uint32_t)src_stride,
                           (uint32_t)offset, (uint32_t)len };
    [enc setBytes:&args length:sizeof args atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)len, (NSUInteger)rows, 1)
   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t rows, heads, dim; } qw_split_args;

void qw_op_split_heads2(qw_cmd c, qw_ref a, qw_ref b, qw_ref src,
                        int32_t rows, int32_t heads, int32_t dim) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_split_heads2");
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, src, 0);
    qw_set(enc, a, 1);
    qw_set(enc, b, 2);
    qw_split_args args = { (uint32_t)rows, (uint32_t)heads, (uint32_t)dim };
    [enc setBytes:&args length:sizeof args atIndex:3];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)dim, (NSUInteger)(rows * heads), 1)
   threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
}

typedef struct { uint32_t rows, kv_heads, head_dim, max_ctx, base_pos; } qw_kv_args;

void qw_op_kv_write(qw_cmd c, qw_ref kcache, qw_ref vcache, qw_ref k, qw_ref v,
                    int32_t rows, int32_t kv_heads, int32_t head_dim,
                    int32_t max_ctx, int32_t base_pos) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_kv_write");
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, k, 0);
    qw_set(enc, v, 1);
    qw_set(enc, kcache, 2);
    qw_set(enc, vcache, 3);
    qw_kv_args args = { (uint32_t)rows, (uint32_t)kv_heads, (uint32_t)head_dim,
                        (uint32_t)max_ctx, (uint32_t)base_pos };
    [enc setBytes:&args length:sizeof args atIndex:4];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)head_dim,
                                     (NSUInteger)(rows * kv_heads), 1)
   threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
}

typedef struct {
    uint32_t rows, q_heads, kv_heads, gqa, max_ctx, base_pos;
    float    scale;
} qw_attn_args;

void qw_op_attn_decode(qw_cmd c, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache,
                       int32_t rows, int32_t q_heads, int32_t kv_heads,
                       int32_t head_dim, int32_t max_ctx, int32_t base_pos,
                       float scale) {
    if (!c || !c->enc) return;
    /* The per-lane query and accumulator arrays are sized at compile time; see
     * the header comment in metal/attn.metal. */
    if (head_dim != 256) {
        fprintf(stderr, "qwasar: attention head_dim %d unsupported "
                        "(kernel is built for 256)\n", head_dim);
        return;
    }
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_attn_decode");
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, q, 0);
    qw_set(enc, kcache, 1);
    qw_set(enc, vcache, 2);
    qw_set(enc, out, 3);
    qw_attn_args args = { (uint32_t)rows, (uint32_t)q_heads, (uint32_t)kv_heads,
                          (uint32_t)(q_heads / kv_heads), (uint32_t)max_ctx,
                          (uint32_t)base_pos, scale };
    [enc setBytes:&args length:sizeof args atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows * q_heads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * 32, 1, 1)];
}

bool qw_op_attn_prefill_as(qw_cmd c, bool half_form, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache,
                           int32_t rows, int32_t q_heads, int32_t kv_heads,
                           int32_t head_dim, int32_t max_ctx, int32_t base_pos, float scale) {
    if (!c || !c->enc || rows <= 0 || head_dim != 256 || kv_heads <= 0 || q_heads % kv_heads) return false;
    const NSUInteger bq = half_form ? QW_FAH_BQ : QW_FA_BQ;
    id<MTLComputePipelineState> ps = qw_tmm_pipeline(half_form ? @"qw_attn_prefill_tensor_half"
                                                               : @"qw_attn_prefill_tensor");
    if (!ps) return false;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, q, 0);
    qw_set(enc, kcache, 1);
    qw_set(enc, vcache, 2);
    qw_set(enc, out, 3);
    qw_attn_args args = { (uint32_t)rows, (uint32_t)q_heads, (uint32_t)kv_heads,
                          (uint32_t)(q_heads / kv_heads), (uint32_t)max_ctx,
                          (uint32_t)base_pos, scale };
    [enc setBytes:&args length:sizeof args atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)rows + bq - 1) / bq, (NSUInteger)q_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * QW_FA_SG, 1, 1)];
    return true;
}

/* The half form on an M5 (metal4/attn_tensor.metal says why), the float one
 * elsewhere; QWASAR_FA=float or half overrides. */
bool qw_op_attn_prefill(qw_cmd c, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache,
                        int32_t rows, int32_t q_heads, int32_t kv_heads,
                        int32_t head_dim, int32_t max_ctx, int32_t base_pos,
                        float scale) {
    static int half_form = -1;
    if (half_form < 0) {
        const char *v = getenv("QWASAR_FA");
        half_form = v && !strcmp(v, "float") ? 0 : v && !strcmp(v, "half") ? 1 : qw_gpu_has_matrix_units();
    }
    return qw_op_attn_prefill_as(c, half_form != 0, out, q, kcache, vcache, rows, q_heads, kv_heads,
                                 head_dim, max_ctx, base_pos, scale);
}

typedef struct {
    uint32_t rows, q_heads, kv_heads, max_ctx, base_pos, splits, per_split;
    float    scale;
} qw_attn_split_args;

bool qw_op_attn_decode_split(qw_cmd c, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache,
                             int32_t rows, int32_t q_heads, int32_t kv_heads,
                             int32_t head_dim, int32_t max_ctx, int32_t base_pos, float scale) {
    if (!c || !c->enc || rows <= 0 || head_dim != 256 || kv_heads <= 0
        || q_heads != kv_heads * QW_ATTN_GQA) return false;
    /* Slices of at least 256 keys, and no more than 32 of them: at 64K that
     * is 128 threadgroups of 2048 keys. */
    const uint32_t n_keys = (uint32_t)(base_pos + rows);
    uint32_t per = (n_keys + 31) / 32;
    if (per < 256) per = 256;
    const uint32_t splits = (n_keys + per - 1) / per;
    const uint32_t parts = splits * QW_ATTN_GS;
    const size_t n_part = (size_t)rows * q_heads * parts;
    id<MTLBuffer> scratch = qw_cmd_scratch(c, n_part * (head_dim + 2) * sizeof(float));
    if (!scratch) return false;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_attn_decode_gqa");
    id<MTLComputePipelineState> ms = qw_pipeline(@"qw_attn_merge");
    if (!ps || !ms) return false;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    const NSUInteger stat_off = n_part * (NSUInteger)head_dim * sizeof(float);
    [enc setComputePipelineState:ps];
    qw_set(enc, q, 0);
    qw_set(enc, kcache, 1);
    qw_set(enc, vcache, 2);
    [enc setBuffer:scratch offset:0 atIndex:3];
    [enc setBuffer:scratch offset:stat_off atIndex:4];
    qw_attn_split_args args = { (uint32_t)rows, (uint32_t)q_heads, (uint32_t)kv_heads,
                                (uint32_t)max_ctx, (uint32_t)base_pos, splits, per, scale };
    [enc setBytes:&args length:sizeof args atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(splits, (NSUInteger)(rows * kv_heads), 1)
        threadsPerThreadgroup:MTLSizeMake(32 * QW_ATTN_GS, 1, 1)];
    if (c->parallel > 0) [enc memoryBarrierWithResources:&scratch count:1];
    [enc setComputePipelineState:ms];
    [enc setBuffer:scratch offset:0 atIndex:0];
    [enc setBuffer:scratch offset:stat_off atIndex:1];
    qw_set(enc, out, 2);
    [enc setBytes:&parts length:sizeof parts atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows * q_heads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)head_dim, 1, 1)];
    return true;
}

bool qw_op_attn_decode_tensor(qw_cmd c, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache,
                              int32_t rows, int32_t q_heads, int32_t kv_heads,
                              int32_t head_dim, int32_t max_ctx, int32_t base_pos, float scale) {
    if (!c || !c->enc || rows <= 0 || head_dim != 256 || kv_heads <= 0 || q_heads % kv_heads
        || q_heads / kv_heads > QW_AM_BQ) return false;
    /* About QW_DS_TGS threadgroups in all, slices of whole steps and at least
     * 256 keys.  128 to 512 threadgroups measured the same on the M5 Max. */
    const uint32_t n_keys = (uint32_t)(base_pos + rows);
    const uint32_t groups = (uint32_t)(rows * kv_heads);
    uint32_t splits = (QW_DS_TGS + groups - 1) / groups;
    uint32_t per = (n_keys + splits - 1) / splits;
    if (per < 256) per = 256;
    per = (per + QW_DS_BK - 1) / QW_DS_BK * QW_DS_BK;
    splits = (n_keys + per - 1) / per;
    const size_t n_part = (size_t)rows * q_heads * splits;
    id<MTLBuffer> scratch = qw_cmd_scratch(c, n_part * (head_dim + 2) * sizeof(float));
    if (!scratch) return false;
    id<MTLComputePipelineState> ps = qw_tmm_pipeline(@"qw_attn_split_tensor");
    id<MTLComputePipelineState> ms = qw_pipeline(@"qw_attn_merge");
    if (!ps || !ms) return false;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    const NSUInteger stat_off = n_part * (NSUInteger)head_dim * sizeof(float);
    [enc setComputePipelineState:ps];
    qw_set(enc, q, 0); qw_set(enc, kcache, 1); qw_set(enc, vcache, 2);
    [enc setBuffer:scratch offset:0 atIndex:3];
    [enc setBuffer:scratch offset:stat_off atIndex:4];
    struct { uint32_t rows, q_heads, kv_heads, gqa, max_ctx, base_pos, splits, per_split; float scale; } args = {
        (uint32_t)rows, (uint32_t)q_heads, (uint32_t)kv_heads, (uint32_t)(q_heads / kv_heads),
        (uint32_t)max_ctx, (uint32_t)base_pos, splits, per, scale };
    [enc setBytes:&args length:sizeof args atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(splits, groups, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * QW_DS_SG, 1, 1)];
    if (c->parallel > 0) [enc memoryBarrierWithResources:&scratch count:1];
    [enc setComputePipelineState:ms];
    [enc setBuffer:scratch offset:0 atIndex:0];
    [enc setBuffer:scratch offset:stat_off atIndex:1];
    qw_set(enc, out, 2);
    [enc setBytes:&splits length:sizeof splits atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows * q_heads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)head_dim, 1, 1)];
    return true;
}

void qw_op_attn(qw_cmd c, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache,
                int32_t rows, int32_t q_heads, int32_t kv_heads,
                int32_t head_dim, int32_t max_ctx, int32_t base_pos, float scale) {
    static int tiled = -1;
    if (tiled < 0) {
        const char *v = getenv("QWASAR_ATTN");
        tiled = !(v && !strcmp(v, "decode"));
    }
    if (tiled && rows >= QW_FA_MIN_ROWS
        && qw_op_attn_prefill(c, out, q, kcache, vcache, rows, q_heads, kv_heads,
                              head_dim, max_ctx, base_pos, scale)) return;
    /* On an M5 the tensor-op split kernel replaces the simdgroup one, which
     * lost to the per-query kernel there at every depth up to 256K. */
    static int matrix = -1;
    if (matrix < 0) matrix = qw_gpu_has_matrix_units();
    if (tiled && matrix && rows < QW_FA_MIN_ROWS && base_pos + rows >= QW_ATTN_TENSOR_MIN_KEYS
        && qw_op_attn_decode_tensor(c, out, q, kcache, vcache, rows, q_heads, kv_heads,
                                    head_dim, max_ctx, base_pos, scale)) return;
    if (tiled && !matrix && rows < QW_FA_MIN_ROWS && base_pos + rows >= QW_ATTN_SPLIT_MIN_KEYS
        && qw_op_attn_decode_split(c, out, q, kcache, vcache, rows, q_heads, kv_heads,
                                   head_dim, max_ctx, base_pos, scale)) return;
    qw_op_attn_decode(c, out, q, kcache, vcache, rows, q_heads, kv_heads,
                      head_dim, max_ctx, base_pos, scale);
}

void qw_op_swiglu(qw_cmd c, qw_ref y, qw_ref gate, qw_ref up, int32_t n) {
    qw_op_swiglu_h(c, y, qw_ref_at(NULL, 0), gate, up, n);
}

void qw_op_swiglu_h(qw_cmd c, qw_ref y, qw_ref yh, qw_ref gate, qw_ref up, int32_t n) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline(@"qw_swiglu");
    if (!ps) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, gate, 0);
    qw_set(enc, up, 1);
    qw_set(enc, y, 2);
    qw_binary_args args = { (uint32_t)n, yh.buf ? 1u : 0u };
    [enc setBytes:&args length:sizeof args atIndex:3];
    qw_set(enc, yh.buf ? yh : y, 4);
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

typedef struct { uint32_t n, rows, tiles, write_token, prefix, tail_base; } qw_sel_args;

void qw_op_argmax_top2(qw_cmd c, qw_ref out, qw_ref scratch, qw_ref logits,
                       int32_t n, int32_t rows, qw_ref token_out,
                       int32_t prefix, int32_t tail_base) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> p1 = qw_pipeline(@"qw_argmax_top2_partial");
    id<MTLComputePipelineState> p2 = qw_pipeline(@"qw_argmax_top2_final");
    if (!p1 || !p2) return;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    qw_sel_args args = { (uint32_t)n, (uint32_t)rows, (uint32_t)QW_SEL_TILES,
                         token_out.buf ? 1u : 0u,
                         (uint32_t)prefix, (uint32_t)tail_base };

    [enc setComputePipelineState:p1];
    qw_set(enc, logits, 0);
    qw_set(enc, scratch, 1);
    [enc setBytes:&args length:sizeof args atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows * QW_SEL_TILES, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    /* Same encoder, so the partial writes are visible to the fold: Metal
     * orders dispatches within one compute encoder. */
    [enc setComputePipelineState:p2];
    qw_set(enc, scratch, 0);
    qw_set(enc, out, 1);
    /* An absent destination still needs a bound buffer; the kernel guards on
     * the flag rather than the pointer, as the norm kernels do. */
    qw_set(enc, token_out.buf ? token_out : out, 3);
    [enc setBytes:&args length:sizeof args atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

/* ---- Flash-Next (qwen4_exp) -- metal/sparse.metal --------------------------- */

typedef struct { uint32_t rows, H, S; } qw_hc_args;
typedef struct { uint32_t dim, groups, rows; float eps; } qw_gnorm_args;
typedef struct { uint32_t n; float scale; } qw_scale_args;
typedef struct { uint32_t rows, E, K, norm; } qw_route_args;
typedef struct { uint32_t k, n, pairs, K, x_by_pair; } qw_bank_args;
typedef struct { uint32_t pairs, I; } qw_swiglu_split_args;
typedef struct { uint32_t rows, K, H; } qw_combine_args;
typedef struct { uint32_t rows, dim; } qw_rowscale_args;
typedef struct { uint32_t rows, nq, d, ratio, base_pos, rotary_dim, max_blocks; float eps; } qw_qsa_score_args;
typedef struct { uint32_t rows, ratio, base_pos, block_topk, max_ctx, max_blocks, list_cap; } qw_qsa_select_args;
typedef struct { uint32_t channels, rows; } qw_dconv_args;

/* The elementwise kernels share one launch shape. */
static void qw_dispatch_threads(id<MTLComputeCommandEncoder> enc, NSUInteger n) {
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

#define QW_BEGIN(name) \
    if (!c || !c->enc) return; \
    id<MTLComputePipelineState> ps = qw_pipeline(@name); \
    if (!ps) return; \
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc; \
    [enc setComputePipelineState:ps];

void qw_op_repeat_cols(qw_cmd c, qw_ref h4, qw_ref x, int32_t rows, int32_t H, int32_t S) {
    QW_BEGIN("qw_repeat_cols")
    qw_set(enc, x, 0); qw_set(enc, h4, 1);
    qw_hc_args args = { (uint32_t)rows, (uint32_t)H, (uint32_t)S };
    [enc setBytes:&args length:sizeof args atIndex:2];
    qw_dispatch_threads(enc, (NSUInteger)rows * H * S);
}

void qw_op_rms_norm_grouped(qw_cmd c, qw_ref y, qw_ref x, qw_ref weight,
                            int32_t dim, int32_t groups, int32_t rows, float eps) {
    QW_BEGIN("qw_rms_norm_grouped")
    qw_set(enc, x, 0); qw_set(enc, weight, 1); qw_set(enc, y, 2);
    qw_gnorm_args args = { (uint32_t)dim, (uint32_t)groups, (uint32_t)rows, eps };
    [enc setBytes:&args length:sizeof args atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows * groups, 1, 1)
        threadsPerThreadgroup:qw_norm_threads(dim)];
}

void qw_op_silu_scale(qw_cmd c, qw_ref y, int32_t n, float scale) {
    QW_BEGIN("qw_silu_scale")
    qw_set(enc, y, 0);
    qw_scale_args args = { (uint32_t)n, scale };
    [enc setBytes:&args length:sizeof args atIndex:1];
    qw_dispatch_threads(enc, (NSUInteger)n);
}

void qw_op_hc_mix(qw_cmd c, qw_ref x, qw_ref n, qw_ref m, int32_t rows, int32_t H, int32_t S) {
    QW_BEGIN("qw_hc_mix")
    qw_set(enc, n, 0); qw_set(enc, m, 1); qw_set(enc, x, 2);
    qw_hc_args args = { (uint32_t)rows, (uint32_t)H, (uint32_t)S };
    [enc setBytes:&args length:sizeof args atIndex:3];
    qw_dispatch_threads(enc, (NSUInteger)rows * H);
}

void qw_op_hc_inject(qw_cmd c, qw_ref h4, qw_ref out, qw_ref inj, int32_t rows, int32_t H, int32_t S) {
    QW_BEGIN("qw_hc_inject")
    qw_set(enc, h4, 0); qw_set(enc, out, 1); qw_set(enc, inj, 2);
    qw_hc_args args = { (uint32_t)rows, (uint32_t)H, (uint32_t)S };
    [enc setBytes:&args length:sizeof args atIndex:3];
    qw_dispatch_threads(enc, (NSUInteger)rows * H * S);
}

void qw_op_moe_route(qw_cmd c, qw_ref idx, qw_ref w, qw_ref logits,
                     int32_t rows, int32_t E, int32_t K, bool norm) {
    if (K > 32 || E > 1024) {
        fprintf(stderr, "qwasar: moe top-%d of %d unsupported (max top-32 of 1024)\n", K, E);
        return;
    }
    QW_BEGIN("qw_moe_route")
    qw_set(enc, logits, 0); qw_set(enc, idx, 1); qw_set(enc, w, 2);
    qw_route_args args = { (uint32_t)rows, (uint32_t)E, (uint32_t)K, norm ? 1u : 0u };
    [enc setBytes:&args length:sizeof args atIndex:3];
    /* One threadgroup of 256 per token (metal/sparse.metal: QW_ROUTE_*). */
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void qw_op_qmv_q4_bank(qw_cmd c, qw_ref y, qw_ref x, qw_ref idx,
                       qw_ref w, qw_ref scales, qw_ref biases,
                       int32_t k, int32_t n, int32_t pairs, int32_t K, bool x_by_pair,
                       int32_t group) {
    if (!c || !c->enc) return;
    /* A long input splits across the threadgroup, as for one token's dense
     * matvec (qw_op_qmv_q4). */
    const bool split = k >= QW_SPLITK_MIN_K;
    id<MTLComputePipelineState> ps = qw_pipeline_q(split ? @"qw_qmv_q4_bank_splitk"
                                                         : @"qw_qmv_q4_bank", group);
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, w, 0); qw_set(enc, scales, 1); qw_set(enc, biases, 2);
    qw_set(enc, x, 3); qw_set(enc, idx, 4); qw_set(enc, y, 5);
    qw_bank_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)pairs, (uint32_t)K, x_by_pair ? 1u : 0u };
    [enc setBytes:&args length:sizeof args atIndex:6];
    if (split) {
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 3) / 4, (NSUInteger)pairs, 1)
            threadsPerThreadgroup:MTLSizeMake(32 * 8, 1, 1)];
        return;
    }
    const NSUInteger kRows = 4, nsg = 8, per_tg = nsg * kRows;
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + per_tg - 1) / per_tg, (NSUInteger)pairs, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * nsg, 1, 1)];
}

bool qw_op_qmv_q4_bank2(qw_cmd c, qw_ref y, qw_ref x, qw_ref idx,
                        qw_ref w, qw_ref scales, qw_ref biases,
                        qw_ref w2, qw_ref scales2, qw_ref biases2,
                        int32_t k, int32_t n, int32_t pairs, int32_t K, int32_t group) {
    if (k < QW_SPLITK_MIN_K) return false;
    if (!c || !c->enc) return true;
    id<MTLComputePipelineState> ps = qw_pipeline_q(@"qw_qmv_q4_bank2_splitk", group);
    if (!ps) return true;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, w, 0); qw_set(enc, scales, 1); qw_set(enc, biases, 2);
    qw_set(enc, x, 3); qw_set(enc, idx, 4); qw_set(enc, y, 5);
    qw_set(enc, w2, 7); qw_set(enc, scales2, 8); qw_set(enc, biases2, 9);
    qw_bank_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)pairs, (uint32_t)K, 0u };
    [enc setBytes:&args length:sizeof args atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 3) / 4, (NSUInteger)pairs, 2)
        threadsPerThreadgroup:MTLSizeMake(32 * 8, 1, 1)];
    return true;
}

typedef struct { uint32_t k, n, stride, bank; } qw_swiglu_mv_args;

void qw_op_qmv_q4_swiglu(qw_cmd c, qw_ref y, qw_ref gate, qw_ref up, int32_t stride, qw_ref idx,
                         qw_ref w, qw_ref scales, qw_ref biases,
                         int32_t k, int32_t n, int32_t rows, int32_t group) {
    if (!c || !c->enc) return;
    id<MTLComputePipelineState> ps = qw_pipeline_q(@"qw_qmv_q4_swiglu", group);
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    const bool bank = idx.buf != NULL;
    qw_set(enc, w, 0); qw_set(enc, scales, 1); qw_set(enc, biases, 2);
    qw_set(enc, gate, 3); qw_set(enc, bank ? idx : gate, 4); qw_set(enc, y, 5); qw_set(enc, up, 7);
    qw_swiglu_mv_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)stride, bank ? 1u : 0u };
    [enc setBytes:&args length:sizeof args atIndex:6];
    const NSUInteger kRows = 4, nsg = 8, per_tg = nsg * kRows;
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + per_tg - 1) / per_tg, (NSUInteger)rows, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * nsg, 1, 1)];
}

typedef struct { uint32_t pairs, E, BM, max_tiles; } qw_group_args;
typedef struct { uint32_t k, n, K, x_by_pair; } qw_gmm_args;

/* Which grouped matmul prefill's experts take: the tensor-op one
 * (metal4/qmm_tensor.metal, qw_tmm_q4_gather) on an M5, the simdgroup one
 * (metal/sparse.metal) elsewhere or with QWASAR_GMM=simd.  The grouping and
 * the matmul must cut tiles alike, so both ask here for the tile's rows. */
static bool qw_gmm_tensor(void) {
    static int state = -1;
    if (state < 0) {
        const char *v = getenv("QWASAR_GMM");
        if (v && !strcmp(v, "simd"))       state = 0;
        else if (v && !strcmp(v, "tensor")) state = qw_tmm_available();
        else state = qw_gpu_has_matrix_units() && qw_tmm_available();
    }
    return state > 0;
}

static int32_t qw_gmm_rows(void) { return qw_gmm_tensor() ? QW_TGM_BM : QW_GMM_BM; }

/* The bound for the smaller tile, which the buffers are sized by. */
int32_t qw_moe_max_tiles(int32_t pairs, int32_t E) {
    const int32_t bm = QW_GMM_BM < QW_TGM_BM ? QW_GMM_BM : QW_TGM_BM;
    return (pairs < E ? pairs : E) + (pairs + bm - 1) / bm;
}

static int32_t qw_moe_tiles_for(int32_t pairs, int32_t E, int32_t bm) {
    return (pairs < E ? pairs : E) + (pairs + bm - 1) / bm;
}

void qw_op_moe_group(qw_cmd c, qw_ref perm, qw_ref tiles, qw_ref cursor, qw_ref idx,
                     int32_t pairs, int32_t E) {
    QW_BEGIN("qw_moe_group")
    qw_set(enc, idx, 0); qw_set(enc, perm, 1); qw_set(enc, tiles, 2); qw_set(enc, cursor, 3);
    const int32_t bm = qw_gmm_rows();
    qw_group_args args = { (uint32_t)pairs, (uint32_t)E, (uint32_t)bm,
                           (uint32_t)qw_moe_tiles_for(pairs, E, bm) };
    [enc setBytes:&args length:sizeof args atIndex:4];
    /* One threadgroup of QW_GROUP_THREADS (metal/sparse.metal). */
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}

void qw_op_qmm_q4_gather(qw_cmd c, qw_ref y, qw_ref x, qw_ref perm, qw_ref tiles,
                         qw_ref w, qw_ref scales, qw_ref biases,
                         int32_t k, int32_t n, int32_t pairs, int32_t E, int32_t K,
                         bool x_by_pair, int32_t group) {
    if (!c || !c->enc) return;
    if (qw_gmm_tensor()) {
        /* Its grouping was cut to QW_TGM_BM, so there is no falling back to
         * the simdgroup kernel here: a refusal is loud. */
        if (group == 0) group = 64;
        id<MTLComputePipelineState> ps = (group == 32 || group == 64) && k % QW_TGM_BK == 0
            ? qw_tmm_pipeline([NSString stringWithFormat:@"qw_tmm_q4_gather_g%d", group]) : nil;
        if (!ps) {
            fprintf(stderr, "qwasar: tensor grouped qmm declined k=%d group=%d\n", k, group);
            return;
        }
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
        [enc setComputePipelineState:ps];
        qw_set(enc, w, 0); qw_set(enc, scales, 1); qw_set(enc, biases, 2);
        qw_set(enc, x, 3); qw_set(enc, y, 4);
        qw_gmm_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)K, x_by_pair ? 1u : 0u };
        [enc setBytes:&args length:sizeof args atIndex:5];
        qw_set(enc, perm, 6); qw_set(enc, tiles, 7);
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + QW_TGM_BN - 1) / QW_TGM_BN,
                                              (NSUInteger)qw_moe_tiles_for(pairs, E, QW_TGM_BM), 1)
            threadsPerThreadgroup:MTLSizeMake(32 * QW_TGM_SG, 1, 1)];
        return;
    }
    if (k % QW_GMM_BK != 0) {
        fprintf(stderr, "qwasar: grouped qmm needs k divisible by %d, got %d\n", QW_GMM_BK, k);
        return;
    }
    id<MTLComputePipelineState> ps = qw_pipeline_q(@"qw_qmm_q4_gather", group);
    if (!ps) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, w, 0); qw_set(enc, scales, 1); qw_set(enc, biases, 2);
    qw_set(enc, x, 3); qw_set(enc, y, 4);
    qw_gmm_args args = { (uint32_t)k, (uint32_t)n, (uint32_t)K, x_by_pair ? 1u : 0u };
    [enc setBytes:&args length:sizeof args atIndex:5];
    qw_set(enc, perm, 6); qw_set(enc, tiles, 7);
    /* The tile count is the GPU's; launch the bound, and tiles past the
     * count return at once. */
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + QW_GMM_BN - 1) / QW_GMM_BN,
                                          (NSUInteger)qw_moe_tiles_for(pairs, E, QW_GMM_BM), 1)
        threadsPerThreadgroup:MTLSizeMake(QW_GMM_THREADS, 1, 1)];
}

void qw_op_swiglu_split(qw_cmd c, qw_ref act, qw_ref gu, int32_t pairs, int32_t I) {
    QW_BEGIN("qw_swiglu_split")
    qw_set(enc, gu, 0); qw_set(enc, act, 1);
    qw_swiglu_split_args args = { (uint32_t)pairs, (uint32_t)I };
    [enc setBytes:&args length:sizeof args atIndex:2];
    qw_dispatch_threads(enc, (NSUInteger)pairs * I);
}

void qw_op_moe_combine(qw_cmd c, qw_ref out, qw_ref y, qw_ref w, int32_t rows, int32_t K, int32_t H) {
    QW_BEGIN("qw_moe_combine")
    qw_set(enc, y, 0); qw_set(enc, w, 1); qw_set(enc, out, 2);
    qw_combine_args args = { (uint32_t)rows, (uint32_t)K, (uint32_t)H };
    [enc setBytes:&args length:sizeof args atIndex:3];
    qw_dispatch_threads(enc, (NSUInteger)rows * H);
}

typedef struct { uint32_t rows, H, S; float eps; } qw_hc_inorm_args;
typedef struct { uint32_t k, H, S; float scale; } qw_hc_mixup_args;

void qw_op_hc_inject_norm(qw_cmd c, qw_ref h4, qw_ref out, qw_ref inj, qw_ref w, qw_ref n4,
                          int32_t rows, int32_t H, int32_t S, float eps) {
    QW_BEGIN("qw_hc_inject_norm")
    qw_set(enc, h4, 0); qw_set(enc, out, 1); qw_set(enc, inj, 2); qw_set(enc, w, 3); qw_set(enc, n4, 4);
    qw_hc_inorm_args args = { (uint32_t)rows, (uint32_t)H, (uint32_t)S, eps };
    [enc setBytes:&args length:sizeof args atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows * S, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}

bool qw_op_hc_mix_up(qw_cmd c, qw_ref x, qw_ref d, qw_ref n4, qw_ref w, qw_ref scales, qw_ref biases,
                     int32_t k, int32_t H, int32_t S, int32_t rows, float scale, int32_t group) {
    if (S > 4 || k % 8) return false;
    if (!c || !c->enc) return true;
    id<MTLComputePipelineState> ps = qw_pipeline_q(@"qw_hc_mix_up", group);
    if (!ps) return true;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, w, 0); qw_set(enc, scales, 1); qw_set(enc, biases, 2);
    qw_set(enc, d, 3); qw_set(enc, n4, 4); qw_set(enc, x, 5);
    qw_hc_mixup_args args = { (uint32_t)k, (uint32_t)H, (uint32_t)S, scale };
    [enc setBytes:&args length:sizeof args atIndex:6];
    const NSUInteger nsg = 8;
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)H + nsg - 1) / nsg, (NSUInteger)rows, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * nsg, 1, 1)];
    return true;
}

void qw_op_moe_combine_shared(qw_cmd c, qw_ref out, qw_ref y, qw_ref w, qw_ref sh, qw_ref g,
                              int32_t rows, int32_t K, int32_t H) {
    QW_BEGIN("qw_moe_combine_shared")
    qw_set(enc, y, 0); qw_set(enc, w, 1); qw_set(enc, out, 2); qw_set(enc, sh, 4); qw_set(enc, g, 5);
    qw_combine_args args = { (uint32_t)rows, (uint32_t)K, (uint32_t)H };
    [enc setBytes:&args length:sizeof args atIndex:3];
    qw_dispatch_threads(enc, (NSUInteger)rows * H);
}

void qw_op_scale_rows_sigmoid(qw_cmd c, qw_ref y, qw_ref g, int32_t rows, int32_t dim) {
    QW_BEGIN("qw_scale_rows_sigmoid")
    qw_set(enc, y, 0); qw_set(enc, g, 1);
    qw_rowscale_args args = { (uint32_t)rows, (uint32_t)dim };
    [enc setBytes:&args length:sizeof args atIndex:2];
    qw_dispatch_threads(enc, (NSUInteger)rows * dim);
}

void qw_op_rms_norm_gated_sigmoid(qw_cmd c, qw_ref y, qw_ref x, qw_ref weight, qw_ref gate,
                                  int32_t dim, int32_t rows, float eps, float out_scale) {
    qw_op_rms_norm_gated_sigmoid_h(c, y, qw_ref_at(NULL, 0), x, weight, gate, dim, rows, eps, out_scale);
}

void qw_op_rms_norm_gated_sigmoid_h(qw_cmd c, qw_ref y, qw_ref yh, qw_ref x, qw_ref weight, qw_ref gate,
                                    int32_t dim, int32_t rows, float eps, float out_scale) {
    QW_BEGIN("qw_rms_norm_gated_sigmoid")
    qw_set(enc, x, 0); qw_set(enc, weight.buf ? weight : x, 1); qw_set(enc, gate, 2); qw_set(enc, y, 3);
    qw_norm_args args = { (uint32_t)dim, (uint32_t)rows, eps, out_scale, weight.buf ? 1u : 0u,
                          yh.buf ? 1u : 0u };
    [enc setBytes:&args length:sizeof args atIndex:4];
    qw_set(enc, yh.buf ? yh : y, 5);
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1) threadsPerThreadgroup:qw_norm_threads(dim)];
}

void qw_op_qsa_scores(qw_cmd c, qw_ref scores, qw_ref qn, qw_ref ikeys, qw_ref k_norm,
                      qw_ref inv_freq, int32_t rows, int32_t nq, int32_t d, int32_t ratio,
                      int32_t base_pos, int32_t rotary_dim, int32_t max_blocks, float eps) {
    /* Lane strips of 32 put a rotary pair (j, j+32) in one lane; see the
     * kernel.  The real model is 64/128, and so is the toy. */
    if (rotary_dim != 64 || d % 32 != 0 || d > 256) {
        fprintf(stderr, "qwasar: QSA indexer shape (rotary %d, head %d) unsupported\n", rotary_dim, d);
        return;
    }
    QW_BEGIN("qw_qsa_scores")
    qw_set(enc, qn, 0); qw_set(enc, ikeys, 1); qw_set(enc, k_norm, 2); qw_set(enc, inv_freq, 3); qw_set(enc, scores, 4);
    qw_qsa_score_args args = { (uint32_t)rows, (uint32_t)nq, (uint32_t)d, (uint32_t)ratio,
                               (uint32_t)base_pos, (uint32_t)rotary_dim, (uint32_t)max_blocks, eps };
    [enc setBytes:&args length:sizeof args atIndex:5];
    const NSUInteger nsg = 8;
    const NSUInteger blocks = (NSUInteger)((base_pos + rows) / ratio);
    if (blocks == 0) return;
    [enc dispatchThreadgroups:MTLSizeMake((blocks + nsg - 1) / nsg, (NSUInteger)rows, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * nsg, 1, 1)];
}

typedef struct { uint32_t d, ratio, b0, n; float eps; } qw_qsa_pool_args;

void qw_op_qsa_pool(qw_cmd c, qw_ref pool, qw_ref ikeys, qw_ref k_norm, qw_ref inv_freq,
                    int32_t d, int32_t ratio, int32_t b0, int32_t b1, int32_t rotary_dim, float eps) {
    if (b1 <= b0) return;
    if (rotary_dim != 64 || d % 32 != 0 || d > 256) {
        fprintf(stderr, "qwasar: QSA indexer shape (rotary %d, head %d) unsupported\n", rotary_dim, d);
        return;
    }
    QW_BEGIN("qw_qsa_pool")
    qw_set(enc, ikeys, 0); qw_set(enc, k_norm, 1); qw_set(enc, inv_freq, 2); qw_set(enc, pool, 3);
    qw_qsa_pool_args args = { (uint32_t)d, (uint32_t)ratio, (uint32_t)b0, (uint32_t)(b1 - b0), eps };
    [enc setBytes:&args length:sizeof args atIndex:4];
    const NSUInteger nsg = 8, n = (NSUInteger)(b1 - b0);
    [enc dispatchThreadgroups:MTLSizeMake((n + nsg - 1) / nsg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * nsg, 1, 1)];
}

void qw_op_qsa_scores_pooled(qw_cmd c, qw_ref scores, qw_ref qn, qw_ref pool, int32_t rows,
                             int32_t nq, int32_t d, int32_t ratio, int32_t base_pos, int32_t max_blocks) {
    QW_BEGIN("qw_qsa_scores_pooled")
    qw_set(enc, qn, 0); qw_set(enc, pool, 1); qw_set(enc, scores, 4);
    qw_qsa_score_args args = { (uint32_t)rows, (uint32_t)nq, (uint32_t)d, (uint32_t)ratio,
                               (uint32_t)base_pos, 64u, (uint32_t)max_blocks, 0.0f };
    [enc setBytes:&args length:sizeof args atIndex:5];
    const NSUInteger nsg = 8;
    const NSUInteger blocks = (NSUInteger)((base_pos + rows) / ratio);
    if (blocks == 0) return;
    [enc dispatchThreadgroups:MTLSizeMake((blocks + nsg - 1) / nsg, (NSUInteger)rows, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * nsg, 1, 1)];
}

void qw_op_qsa_select(qw_cmd c, qw_ref mask, qw_ref list, qw_ref scores, int32_t rows, int32_t ratio,
                      int32_t base_pos, int32_t block_topk, int32_t max_ctx, int32_t max_blocks) {
    QW_BEGIN("qw_qsa_select")
    qw_set(enc, scores, 0); qw_set(enc, mask, 1); qw_set(enc, list, 3);
    qw_qsa_select_args args = { (uint32_t)rows, (uint32_t)ratio, (uint32_t)base_pos,
                                (uint32_t)block_topk, (uint32_t)max_ctx, (uint32_t)max_blocks,
                                (uint32_t)qw_qsa_list_cap(block_topk, ratio) };
    [enc setBytes:&args length:sizeof args atIndex:2];
    /* One threadgroup of QW_SEL_THREADS (metal/sparse.metal) per query. */
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}

static bool qw_attn_masked_split(qw_cmd c, qw_ref out, qw_ref gate, qw_ref q, qw_ref kcache, qw_ref vcache,
                                 qw_ref list, int32_t rows, int32_t q_heads, int32_t kv_heads,
                                 int32_t max_ctx, float scale, int32_t block_topk, int32_t ratio);

/* Prefill's sparse attention on tensor ops (metal4/attn_tensor.metal): a
 * threadgroup per (row, kv head) reads each selected key and value once for
 * all the query heads that share it.  On an M5, for steps of QW_AM_MIN_ROWS
 * rows or more -- a token's step is only kv_heads threadgroups -- unless
 * QWASAR_ATTN_MASKED=simd.  Returns false, encoding nothing, otherwise.
 * `step_rows` is the step's whole row count, which picks the kernel: the two
 * round differently, and a step dispatched in parts (the host cache mode)
 * must give what it gives whole. */
static bool qw_attn_masked_tensor(qw_cmd c, qw_ref out, qw_ref gate, qw_ref q, qw_ref kcache, qw_ref vcache,
                                  qw_ref list, int32_t rows, int32_t step_rows, int32_t q_heads, int32_t kv_heads,
                                  int32_t max_ctx, int32_t base_pos, float scale,
                                  int32_t block_topk, int32_t ratio) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("QWASAR_ATTN_MASKED");
        on = v && !strcmp(v, "simd") ? 0 : v && !strcmp(v, "tensor") ? 1 : qw_gpu_has_matrix_units();
    }
    if (!on || kv_heads <= 0 || q_heads % kv_heads || q_heads / kv_heads > QW_AM_BQ) return false;
    if (step_rows < QW_AM_MIN_ROWS)
        return qw_attn_masked_split(c, out, gate, q, kcache, vcache, list, rows, q_heads, kv_heads,
                                    max_ctx, scale, block_topk, ratio);
    id<MTLComputePipelineState> ps = qw_tmm_pipeline(@"qw_attn_masked_tensor");
    if (!ps) return false;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    [enc setComputePipelineState:ps];
    qw_set(enc, q, 0); qw_set(enc, kcache, 1); qw_set(enc, vcache, 2); qw_set(enc, out, 3); qw_set(enc, list, 4);
    struct { uint32_t rows, q_heads, kv_heads, gqa, max_ctx, base_pos; float scale; uint32_t list_cap; } args = {
        (uint32_t)rows, (uint32_t)q_heads, (uint32_t)kv_heads, (uint32_t)(q_heads / kv_heads),
        (uint32_t)max_ctx, (uint32_t)base_pos, scale, (uint32_t)qw_qsa_list_cap(block_topk, ratio) };
    [enc setBytes:&args length:sizeof args atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, (NSUInteger)kv_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * QW_AM_SG, 1, 1)];
    if (gate.buf) qw_op_mul_sigmoid(c, out, gate, rows * q_heads * 256);
    return true;
}

/* Decode's sparse attention on tensor ops: qw_attn_masked_split_tensor over
 * slices of the selection list, merged by qw_attn_merge.  The count is on the
 * GPU, so the list's capacity is what is sliced; slices past the count drop
 * out of the merge. */
static bool qw_attn_masked_split(qw_cmd c, qw_ref out, qw_ref gate, qw_ref q, qw_ref kcache, qw_ref vcache,
                                 qw_ref list, int32_t rows, int32_t q_heads, int32_t kv_heads,
                                 int32_t max_ctx, float scale, int32_t block_topk, int32_t ratio) {
    const uint32_t cap = (uint32_t)qw_qsa_list_cap(block_topk, ratio);
    const uint32_t per = (QW_AMS_PER + QW_AM_BK - 1) / QW_AM_BK * QW_AM_BK;
    const uint32_t splits = (cap + per - 1) / per;
    const size_t n_part = (size_t)rows * q_heads * splits;
    id<MTLBuffer> scratch = qw_cmd_scratch(c, n_part * ((NSUInteger)256 + 2) * sizeof(float));
    if (!scratch) return false;
    const bool gated = gate.buf != NULL;
    id<MTLComputePipelineState> ps = qw_tmm_pipeline(@"qw_attn_masked_split_tensor");
    id<MTLComputePipelineState> ms = qw_pipeline(gated ? @"qw_attn_merge_gated" : @"qw_attn_merge");
    if (!ps || !ms) return false;

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)c->enc;
    const NSUInteger stat_off = n_part * (NSUInteger)256 * sizeof(float);
    [enc setComputePipelineState:ps];
    qw_set(enc, q, 0); qw_set(enc, kcache, 1); qw_set(enc, vcache, 2);
    [enc setBuffer:scratch offset:0 atIndex:3];
    [enc setBuffer:scratch offset:stat_off atIndex:4];
    qw_set(enc, list, 5);
    struct { uint32_t rows, q_heads, kv_heads, gqa, max_ctx, list_cap, splits, per_split; float scale; } args = {
        (uint32_t)rows, (uint32_t)q_heads, (uint32_t)kv_heads, (uint32_t)(q_heads / kv_heads),
        (uint32_t)max_ctx, cap, splits, per, scale };
    [enc setBytes:&args length:sizeof args atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(splits, (NSUInteger)(rows * kv_heads), 1)
        threadsPerThreadgroup:MTLSizeMake(32 * QW_DS_SG, 1, 1)];
    if (c->parallel > 0) [enc memoryBarrierWithResources:&scratch count:1];
    [enc setComputePipelineState:ms];
    [enc setBuffer:scratch offset:0 atIndex:0];
    [enc setBuffer:scratch offset:stat_off atIndex:1];
    qw_set(enc, out, 2);
    [enc setBytes:&splits length:sizeof splits atIndex:3];
    if (gated) qw_set(enc, gate, 4);
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows * q_heads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)256, 1, 1)];
    return true;
}

void qw_op_attn_masked(qw_cmd c, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache, qw_ref list,
                       int32_t rows, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
                       int32_t max_ctx, int32_t base_pos, float scale, int32_t block_topk, int32_t ratio) {
    qw_op_attn_masked_gated(c, out, (qw_ref){ 0 }, q, kcache, vcache, list, rows, q_heads, kv_heads,
                            head_dim, max_ctx, base_pos, scale, block_topk, ratio);
}

void qw_op_attn_masked_gated(qw_cmd c, qw_ref out, qw_ref gate, qw_ref q, qw_ref kcache, qw_ref vcache,
                             qw_ref list, int32_t rows, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
                             int32_t max_ctx, int32_t base_pos, float scale, int32_t block_topk, int32_t ratio) {
    qw_op_attn_masked_gated_part(c, out, gate, q, kcache, vcache, list, rows, rows, q_heads, kv_heads,
                                 head_dim, max_ctx, base_pos, scale, block_topk, ratio);
}

void qw_op_attn_masked_gated_part(qw_cmd c, qw_ref out, qw_ref gate, qw_ref q, qw_ref kcache, qw_ref vcache,
                                  qw_ref list, int32_t rows, int32_t step_rows, int32_t q_heads,
                                  int32_t kv_heads, int32_t head_dim, int32_t max_ctx, int32_t base_pos,
                                  float scale, int32_t block_topk, int32_t ratio) {
    if (head_dim != 256) {
        fprintf(stderr, "qwasar: attention head_dim %d unsupported (kernel is built for 256)\n", head_dim);
        return;
    }
    if (qw_attn_masked_tensor(c, out, gate, q, kcache, vcache, list, rows, step_rows, q_heads, kv_heads,
                              max_ctx, base_pos, scale, block_topk, ratio)) return;
    QW_BEGIN("qw_attn_masked")
    qw_set(enc, q, 0); qw_set(enc, kcache, 1); qw_set(enc, vcache, 2); qw_set(enc, out, 3); qw_set(enc, list, 4);
    qw_attn_args args = { (uint32_t)rows, (uint32_t)q_heads, (uint32_t)kv_heads,
                          (uint32_t)(q_heads / kv_heads), (uint32_t)max_ctx, (uint32_t)base_pos, scale };
    [enc setBytes:&args length:sizeof args atIndex:5];
    const uint32_t list_cap = (uint32_t)qw_qsa_list_cap(block_topk, ratio);
    [enc setBytes:&list_cap length:sizeof list_cap atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows * q_heads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * 32, 1, 1)];
    if (gate.buf) qw_op_mul_sigmoid(c, out, gate, rows * q_heads * head_dim);
}

void qw_op_ple_gate(qw_cmd c, qw_ref gv, qw_ref keyn, qw_ref qn, qw_ref value,
                    int32_t rows, int32_t H, int32_t S) {
    QW_BEGIN("qw_ple_gate")
    qw_set(enc, keyn, 0); qw_set(enc, qn, 1); qw_set(enc, value, 2); qw_set(enc, gv, 3);
    qw_hc_args args = { (uint32_t)rows, (uint32_t)H, (uint32_t)S };
    [enc setBytes:&args length:sizeof args atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * (NSUInteger)S, 1, 1)];
}

void qw_op_conv1d_dilated_silu(qw_cmd c, qw_ref y, qw_ref x, qw_ref state, qw_ref weight,
                               int32_t channels, int32_t rows, int32_t ksize, int32_t dilation) {
    if (ksize != 4 || dilation != 3) {
        fprintf(stderr, "qwasar: dilated conv %d/%d unsupported (kernel is built for 4/3)\n", ksize, dilation);
        return;
    }
    QW_BEGIN("qw_conv1d_dilated_silu")
    qw_set(enc, x, 0); qw_set(enc, state, 1); qw_set(enc, weight, 2); qw_set(enc, y, 3);
    qw_dconv_args args = { (uint32_t)channels, (uint32_t)rows };
    [enc setBytes:&args length:sizeof args atIndex:4];
    qw_dispatch_threads(enc, (NSUInteger)channels);
}
