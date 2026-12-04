/* qwasar -- Qwen3.8 27B inference on macOS Metal.
 *
 * This file owns model loading and the engine/session lifetime.  Weights are
 * mmap-backed and never copied: each safetensors shard is mapped once and
 * wrapped in a single device buffer, and every tensor is an (buffer, offset)
 * pair into it.  A 16 GB model therefore "loads" in milliseconds and becomes
 * resident lazily, as the graph first touches each layer. */

#include "qwasar.h"
#include "qwasar_gpu.h"
#include "qwasar_json.h"
#include "qwasar_model.h"

#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

/* ---- small utilities ----------------------------------------------------- */

/* Shared with the vision tower, which is a separate translation unit. */
void qw_verrf(char *err, size_t cap, const char *fmt, ...) {
    if (!err || !cap) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static void qw_errf(char *err, size_t cap, const char *fmt, ...) {
    if (!err || !cap) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

const char *qw_dtype_name(qw_dtype d) {
    switch (d) {
    case QW_DT_F32:  return "F32";
    case QW_DT_F16:  return "F16";
    case QW_DT_BF16: return "BF16";
    case QW_DT_U32:  return "U32";
    case QW_DT_I32:  return "I32";
    case QW_DT_U8:   return "U8";
    case QW_DT_I64:  return "I64";
    default:         return "?";
    }
}

size_t qw_dtype_size(qw_dtype d) {
    switch (d) {
    case QW_DT_F32: case QW_DT_U32: case QW_DT_I32: return 4;
    case QW_DT_F16: case QW_DT_BF16:                return 2;
    case QW_DT_U8:                                  return 1;
    case QW_DT_I64:                                 return 8;
    default:                                        return 0;
    }
}

/* Reads exactly `n` bytes at `off`, through short reads and interruptions. */
static bool qw_read_at(int fd, void *dst, size_t n, size_t off) {
    char *p = dst;
    while (n > 0) {
        const size_t chunk = n < ((size_t)1 << 30) ? n : ((size_t)1 << 30);
        const ssize_t r = pread(fd, p, chunk, (off_t)off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r; off += (size_t)r; n -= (size_t)r;
    }
    return true;
}

/* Tensors that live on the host whatever file holds them: the engram table's
 * row shards, in our naming (`shard_N`) and MLX's (`shards.N.{weight,...}`). */
static bool qw_name_is_host(const char *name, size_t len) {
    static const char mark[] = ".ngram_embedding.";
    for (size_t i = 0; i + sizeof mark - 1 <= len; i++)
        if (!memcmp(name + i, mark, sizeof mark - 1)) return true;
    return false;
}

/* The name a tensor is bound by.  mlx-lm's builds of the qwen4 family name
 * the text model `model.*` and `lm_head.*` and the vision tower
 * `model.vision_tower.*`; mlx-vlm's and our converter's name them
 * `language_model.model.*`, `language_model.lm_head.*` and `vision_tower.*`,
 * which are the names the binder uses.  Returns the length written to `out`. */
static size_t qw_canonical_name(bool flat, const char *name, size_t len, char *out, size_t cap) {
    static const char vis[] = "model.vision_tower.", mod[] = "model.", head[] = "lm_head.";
    const char *prefix = "";
    size_t skip = 0;
    if (flat && len >= sizeof vis - 1 && !memcmp(name, vis, sizeof vis - 1)) {
        skip = sizeof mod - 1;                       /* -> vision_tower.* */
    } else if (flat && ((len >= sizeof mod - 1 && !memcmp(name, mod, sizeof mod - 1))
                     || (len >= sizeof head - 1 && !memcmp(name, head, sizeof head - 1)))) {
        prefix = "language_model.";
    }
    const int n = snprintf(out, cap, "%s%.*s", prefix, (int)(len - skip), name + skip);
    return n < 0 ? 0 : (size_t)n < cap ? (size_t)n : cap - 1;
}

static qw_dtype qw_dtype_parse(const char *s, uint32_t len) {
    struct { const char *n; qw_dtype d; } map[] = {
        { "F32", QW_DT_F32 }, { "F16", QW_DT_F16 }, { "BF16", QW_DT_BF16 },
        { "U32", QW_DT_U32 }, { "I32", QW_DT_I32 }, { "U8", QW_DT_U8 },
        { "I64", QW_DT_I64 },
    };
    for (size_t i = 0; i < sizeof map / sizeof *map; i++)
        if (strlen(map[i].n) == len && !memcmp(map[i].n, s, len)) return map[i].d;
    return QW_DT_UNKNOWN;
}

void qw_config_derive(const qw_config *c, qw_shape *s) {
    memset(s, 0, sizeof *s);
    for (int i = 0; i < c->num_hidden_layers; i++)
        if (qw_layer_is_linear(c, i)) s->n_linear_attn_layers++;
        else                          s->n_full_attn_layers++;

    s->q_dim      = c->num_attention_heads * c->head_dim;
    s->q_proj_out = s->q_dim * (c->attn_output_gate ? 2 : 1);
    s->kv_dim     = c->num_key_value_heads * c->head_dim;
    s->gqa_factor = c->num_key_value_heads ? c->num_attention_heads / c->num_key_value_heads : 0;

    s->key_dim   = c->linear_num_key_heads   * c->linear_key_head_dim;
    s->value_dim = c->linear_num_value_heads * c->linear_value_head_dim;
    s->conv_dim  = 2 * s->key_dim + s->value_dim;
    s->gdn_gqa_factor = c->linear_num_key_heads
                      ? c->linear_num_value_heads / c->linear_num_key_heads : 0;
    s->hc_hidden = c->family == QW_FAMILY_QWEN4_EXP ? c->hc_count * c->hidden_size
                                                    : c->hidden_size;
}

/* ---- name arena ---------------------------------------------------------- */

typedef struct qw_arena_block {
    struct qw_arena_block *next;
    size_t used, cap;
    char   data[];
} qw_arena_block;

typedef struct { qw_arena_block *head; } qw_arena;

static char *qw_arena_str(qw_arena *a, const char *s, size_t len) {
    size_t need = len + 1;
    if (!a->head || a->head->cap - a->head->used < need) {
        size_t cap = need > (1u << 20) ? need : (1u << 20);
        qw_arena_block *b = malloc(sizeof *b + cap);
        if (!b) return NULL;
        b->next = a->head;
        b->used = 0;
        b->cap  = cap;
        a->head = b;
    }
    char *out = a->head->data + a->head->used;
    memcpy(out, s, len);
    out[len] = 0;
    a->head->used += need;
    return out;
}

static void qw_arena_free(qw_arena *a) {
    for (qw_arena_block *b = a->head; b; ) {
        qw_arena_block *n = b->next;
        free(b);
        b = n;
    }
    a->head = NULL;
}

/* ---- tensor table --------------------------------------------------------
 *
 * Open-addressed hash of name -> tensor index.  Names are resolved to direct
 * pointers once at load, so the hot path never hashes a string. */

typedef struct {
    qw_tensor *v;
    uint32_t   count, cap;
    uint32_t  *hash;      /* slot -> index+1, 0 = empty */
    uint32_t   hash_cap;  /* power of two */
} qw_table;

static uint64_t qw_hash_name(const char *s) {
    uint64_t h = 1469598103934665603ull;
    for (; *s; s++) { h ^= (unsigned char)*s; h *= 1099511628211ull; }
    return h;
}

static bool qw_table_rehash(qw_table *t, uint32_t cap) {
    uint32_t *h = calloc(cap, sizeof *h);
    if (!h) return false;
    free(t->hash);
    t->hash = h;
    t->hash_cap = cap;
    for (uint32_t i = 0; i < t->count; i++) {
        uint32_t m = (uint32_t)(qw_hash_name(t->v[i].name) & (cap - 1));
        while (h[m]) m = (m + 1) & (cap - 1);
        h[m] = i + 1;
    }
    return true;
}

static qw_tensor *qw_table_add(qw_table *t) {
    if (t->count == t->cap) {
        uint32_t cap = t->cap ? t->cap * 2 : 256;
        qw_tensor *v = realloc(t->v, (size_t)cap * sizeof *v);
        if (!v) return NULL;
        t->v = v;
        t->cap = cap;
    }
    qw_tensor *e = &t->v[t->count++];
    memset(e, 0, sizeof *e);
    return e;
}

static bool qw_table_index(qw_table *t) {
    uint32_t cap = 64;
    while (cap < t->count * 2) cap <<= 1;
    return qw_table_rehash(t, cap);
}

static const qw_tensor *qw_table_find(const qw_table *t, const char *name) {
    if (!t->hash_cap) return NULL;
    uint32_t m = (uint32_t)(qw_hash_name(name) & (t->hash_cap - 1));
    while (t->hash[m]) {
        const qw_tensor *e = &t->v[t->hash[m] - 1];
        if (!strcmp(e->name, name)) return e;
        m = (m + 1) & (t->hash_cap - 1);
    }
    return NULL;
}

static const qw_tensor *qw_table_findf(const qw_table *t, const char *fmt, ...) {
    char name[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);
    return qw_table_find(t, name);
}

static void qw_table_free(qw_table *t) {
    free(t->v);
    free(t->hash);
    memset(t, 0, sizeof *t);
}

/* ---- engine -------------------------------------------------------------- */

/* Tensors are read as uint (packed 4-bit words) and ushort (bf16 scales), so
 * their addresses must be 4-byte aligned.  Every safetensors tensor offset is
 * relative to the shard's data section and is itself 32-byte aligned, so
 * alignment is decided once per shard by where that data section starts --
 * which the writer is under no obligation to align at all.
 *
 * When a shard's data section is misaligned we copy it into an aligned device
 * buffer; when it is aligned we wrap the mmap and never touch the bytes.
 * (Phase 7's vectorised uint4 loads will want 16 here, at which point the right
 * answer is a disk-cached aligned repack rather than more resident copies.) */
#define QW_TENSOR_ALIGN 4
#define QW_PACK_ALIGN   16  /* where a repacked shard puts each tensor */

typedef struct {
    void  *addr;         /* mmap base */
    size_t len;          /* mapped length (page-rounded) */
    size_t file_len;
    size_t data_base;    /* byte offset of the data section within buf */
    qw_buf buf;
    bool   materialized; /* device tensors were copied out to satisfy alignment */
    char   path[1024];
} qw_shard;

struct qwasar_engine {
    qwasar_options opts;
    char           model_path[1024];

    qw_config config;
    qw_shape  shape;

    qw_shard  shards[QW_MAX_SHARDS];
    int       n_shards;

    qw_arena  names;
    qw_table  tensors;

    qw_layer  layers[QW_MAX_LAYERS];
    qw_qlinear embed_tokens, lm_head;
    const qw_tensor *final_norm;
    qw_hc     final_hc;        /* qwen4_exp: the mixer in place of a final norm */
    qw_ple    ple;             /* qwen4_exp: the one engram layer's weights */
    qw_mtp    mtp;
    qw_vision vision;

    size_t weight_bytes;       /* total bytes of bound tensors */
    size_t weight_bytes_text;
    size_t weight_bytes_mtp;
    size_t weight_bytes_mtp_q4;
    size_t weight_bytes_vision;
    size_t bytes_mapped;       /* zero-copy, file-backed */
    size_t bytes_copied;       /* materialized for alignment */

    int32_t context_size;      /* resolved from options and the model's limit */
    int32_t prefill_chunk;
    int32_t kv_host_tokens;    /* 0: the KV cache is on the GPU */

    /* Tensors the loader made rather than found: (1+w) norms given their +1,
     * and small weights an MLX build quantises that the graph reads as BF16. */
    qw_tensor **derived;
    qw_buf     *derived_bufs;
    int32_t     n_derived, cap_derived;
    size_t      bytes_derived;
    bool        norm_add_one;  /* the checkpoint's (1+w) gains are stored centred at 0 */
    qw_residency residency;    /* keeps every weight buffer resident while loaded */
    bool        mlx_experts;   /* experts stored as split switch_mlp banks */
};

/* ---- safetensors ---------------------------------------------------------
 *
 * Layout: [8-byte LE header length][JSON header][tensor data].  Every tensor's
 * data_offsets are relative to the start of the data section, so the absolute
 * offset into our whole-file mapping is 8 + header_len + start.  Mapping the
 * entire file (rather than each tensor) keeps us to one device buffer per
 * shard, well under the 20 GB per-buffer cap. */

static bool qw_load_shard(qwasar_engine *e, const char *path, char *err, size_t errcap) {
    if (e->n_shards >= QW_MAX_SHARDS) {
        qw_errf(err, errcap, "too many safetensors shards (max %d)", QW_MAX_SHARDS);
        return false;
    }
    qw_shard *sh = &e->shards[e->n_shards];
    memset(sh, 0, sizeof *sh);
    snprintf(sh->path, sizeof sh->path, "%s", path);

    int fd = open(path, O_RDONLY);
    if (fd < 0) { qw_errf(err, errcap, "cannot open %s", path); return false; }

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
        close(fd);
        qw_errf(err, errcap, "cannot stat %s", path);
        return false;
    }
    sh->file_len = (size_t)st.st_size;

    uint64_t header_len = 0;
    if (pread(fd, &header_len, 8, 0) != 8) {
        close(fd);
        qw_errf(err, errcap, "short read on %s", path);
        return false;
    }
    if (header_len == 0 || header_len > sh->file_len - 8) {
        close(fd);
        qw_errf(err, errcap, "bogus safetensors header length in %s", path);
        return false;
    }

    char *header = malloc(header_len + 1);
    if (!header) { close(fd); qw_errf(err, errcap, "out of memory"); return false; }
    if ((uint64_t)pread(fd, header, header_len, 8) != header_len) {
        free(header); close(fd);
        qw_errf(err, errcap, "short header read on %s", path);
        return false;
    }

    /* Map the whole file.  MAP_PRIVATE|PROT_READ keeps it file-backed and
     * evictable: resident set tracks what the graph actually touches. */
    size_t page = (size_t)getpagesize();
    size_t map_len = (sh->file_len + page - 1) & ~(page - 1);
    void  *map = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) {
        free(header);
        qw_errf(err, errcap, "mmap failed for %s", path);
        return false;
    }

    const size_t data_base = 8 + header_len;
    const size_t data_len  = sh->file_len - data_base;

    /* The header first: a shard can ask to stay on the host.  The engram
     * table's files do (converter: `placement: cpu`) -- read by row, never
     * a GPU operand, and beyond any single device buffer at 102 GB.  Such a
     * shard is the mapping and nothing else. */
    qj_doc doc;
    if (!qj_parse(&doc, header, header_len)) {
        qw_errf(err, errcap, "bad safetensors header in %s: %s", path, doc.err);
        qj_free(&doc);
        free(header);
        munmap(map, map_len);
        return false;
    }
    bool host_only = false;
    {
        const qj_node *meta = qj_get(&doc, qj_root(&doc), "__metadata__");
        char placement[16] = "";
        if (meta) qj_str_copy(&doc, meta, "placement", placement, sizeof placement);
        host_only = !strcmp(placement, "cpu");
    }

    /* The device buffer covers only the tensors the GPU reads.  The engram
     * table stays on the host wherever it is stored: its rows are gathered by
     * the CPU, a few per token, and a device buffer over it would make Metal
     * wire gigabytes of cold rows alongside the weights.  Our converter gives
     * the table files of its own; MLX conversions mix its shards into
     * ordinary model files, so the buffer here spans just the byte range of
     * everything else in the file, page-aligned, and a file holding nothing
     * else gets no buffer at all. */
    size_t dev_lo = SIZE_MAX, dev_hi = 0, packed_len = 0;
    bool misaligned = false;
    for (const qj_node *m = qj_first(&doc, qj_root(&doc)); m; m = qj_next(&doc, m)) {
        if (m->type != QJ_OBJECT) continue;
        if (host_only || qw_name_is_host(doc.text + m->key_off, m->key_len)) continue;
        const qj_node *offs = qj_get(&doc, m, "data_offsets");
        const qj_node *o0 = offs ? qj_idx(&doc, offs, 0) : NULL, *o1 = offs ? qj_idx(&doc, offs, 1) : NULL;
        if (!o0 || !o1) continue;
        if ((size_t)o0->u.num < dev_lo) dev_lo = (size_t)o0->u.num;
        if ((size_t)o1->u.num > dev_hi) dev_hi = (size_t)o1->u.num;
        if ((data_base + (size_t)o0->u.num) % QW_TENSOR_ALIGN) misaligned = true;
        packed_len += ((size_t)o1->u.num - (size_t)o0->u.num + QW_PACK_ALIGN - 1) & ~(size_t)(QW_PACK_ALIGN - 1);
    }
    const bool has_device = dev_lo < dev_hi;
    size_t buf_lo = 0;                  /* file offset where the device buffer starts */
    size_t packed_at = 0;               /* next free byte of a repacked buffer */

    sh->addr = map;
    sh->len  = map_len;
    sh->data_base = data_base;
    if (!has_device) {
        sh->buf = NULL;
        e->bytes_mapped += data_len;
    } else if (!misaligned) {
        buf_lo = (data_base + dev_lo) & ~(page - 1);
        const size_t buf_hi = (data_base + dev_hi + page - 1) & ~(page - 1);
        sh->buf = qw_buf_wrap((char *)map + buf_lo, (buf_hi < map_len ? buf_hi : map_len) - buf_lo);
        if (sh->buf) e->bytes_mapped += data_len;
    } else {
        /* A kernel reading packed words needs them 4-byte aligned, and a
         * device buffer can only begin on a page, so a tensor at an odd
         * offset cannot be handed to the GPU where it lies.  MLX's writer
         * packs tensors with no padding: one BF16 tensor of odd length (the
         * [1,1] scales of a one-group 8-bit gate) shifts every tensor after
         * it by two bytes -- 62 GB of Flash-Next's 80.  Such a file's device
         * tensors are copied once into a buffer of their own, each on a
         * 16-byte boundary, below as they are registered.  The copy is what
         * the GPU reads from then on; the mapping's pages behind it are clean
         * file cache the system can drop. */
        sh->materialized = true;
        sh->buf = qw_buf_alloc(packed_len);
        if (sh->buf) {
            e->bytes_copied += packed_len;
            if (e->opts.verbose)
                fprintf(stderr, "qwasar: %s has tensors off 4-byte alignment; "
                                "copying %.2f GB of them into aligned memory\n",
                        path, (double)packed_len / (1024.0 * 1024.0 * 1024.0));
        }
    }

    if (has_device && !sh->buf) {
        free(header);
        qj_free(&doc);
        munmap(map, map_len);
        sh->addr = NULL;
        qw_errf(err, errcap, "cannot bind %s as a device buffer", path);
        return false;
    }
    e->n_shards++;
    free(header);

    /* A repacked shard is read, not faulted in through the mapping: one
     * sequential read per tensor streams at the disk's speed where a page
     * fault per 16 KB did not, and F_NOCACHE keeps the file's pages out of
     * the cache, so the tensors are not held twice while the model loads. */
    int copy_fd = -1;
    if (sh->materialized) {
        copy_fd = open(path, O_RDONLY);
        if (copy_fd < 0) {
            qw_errf(err, errcap, "cannot reopen %s", path);
            qj_free(&doc);
            return false;
        }
        fcntl(copy_fd, F_NOCACHE, 1);
    }

    const qj_node *root = qj_root(&doc);
    for (const qj_node *m = qj_first(&doc, root); m; m = qj_next(&doc, m)) {
        if (m->key_len == 12 && !memcmp(doc.text + m->key_off, "__metadata__", 12)) continue;
        if (m->type != QJ_OBJECT) continue;

        const qj_node *dt   = qj_get(&doc, m, "dtype");
        const qj_node *shp  = qj_get(&doc, m, "shape");
        const qj_node *offs = qj_get(&doc, m, "data_offsets");
        if (!dt || !shp || !offs) continue;

        const qj_node *o0 = qj_idx(&doc, offs, 0), *o1 = qj_idx(&doc, offs, 1);
        if (!o0 || !o1) continue;

        qw_tensor *t = qw_table_add(&e->tensors);
        if (!t) { if (copy_fd >= 0) close(copy_fd); qj_free(&doc); qw_errf(err, errcap, "out of memory"); return false; }

        const bool host = !has_device || qw_name_is_host(doc.text + m->key_off, m->key_len);
        {
            char canon[512];
            const size_t cl = qw_canonical_name(e->config.family == QW_FAMILY_QWEN4_EXP,
                                                doc.text + m->key_off, m->key_len,
                                                canon, sizeof canon);
            t->name = qw_arena_str(&e->names, canon, cl);
        }
        t->nbytes = (size_t)o1->u.num - (size_t)o0->u.num;
        if (host) {
            t->buf    = NULL;
            t->offset = data_base + (size_t)o0->u.num;       /* into the mapping */
            t->cpu    = (const char *)sh->addr + t->offset;
            /* Read a few rows at a time, anywhere: no read-ahead.  Without
             * this each fault pulls in a cluster of neighbouring pages, and a
             * long prompt's ~16,000 scattered faults flood memory with cache
             * faster than it can be reclaimed -- enough to push the weights
             * themselves out to swap. */
            if (t->nbytes >= page) {
                const uintptr_t lo = (uintptr_t)t->cpu & ~(uintptr_t)(page - 1);
                const uintptr_t hi = ((uintptr_t)t->cpu + t->nbytes) & ~(uintptr_t)(page - 1);
                if (hi > lo) madvise((void *)lo, hi - lo, MADV_RANDOM);
            }
        } else if (sh->materialized) {
            t->buf    = sh->buf;
            t->offset = packed_at;
            t->cpu    = NULL;
            if (!qw_read_at(copy_fd, (char *)qw_buf_contents(sh->buf) + packed_at, t->nbytes,
                            data_base + (size_t)o0->u.num)) {
                qw_errf(err, errcap, "short read of %s from %s", t->name, path);
                close(copy_fd);
                qj_free(&doc);
                return false;
            }
            packed_at += (t->nbytes + QW_PACK_ALIGN - 1) & ~(size_t)(QW_PACK_ALIGN - 1);
        } else {
            t->buf    = sh->buf;
            t->offset = data_base + (size_t)o0->u.num - buf_lo;
            t->cpu    = NULL;
        }
        t->dtype  = qw_dtype_parse(doc.text + dt->u.str.off, dt->u.str.len);
        t->ndim   = 0;
        for (const qj_node *d = qj_first(&doc, shp); d && t->ndim < QW_MAX_DIMS;
             d = qj_next(&doc, d))
            t->shape[t->ndim++] = (int64_t)d->u.num;

        if (!t->name) { if (copy_fd >= 0) close(copy_fd); qj_free(&doc); qw_errf(err, errcap, "out of memory"); return false; }
        if (t->offset + t->nbytes > (host ? sh->file_len : qw_buf_length(sh->buf))) {
            qw_errf(err, errcap, "tensor %s runs past end of %s", t->name, path);
            if (copy_fd >= 0) close(copy_fd);
            qj_free(&doc);
            return false;
        }
    }
    if (copy_fd >= 0) close(copy_fd);
    qj_free(&doc);
    return true;
}

/* Bytes of a shard the GPU will hold: every tensor but the host-only ones.
 * Reads the header alone. */
static bool qw_shard_device_bytes(const char *path, uint64_t *bytes, char *err, size_t errcap) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { qw_errf(err, errcap, "cannot open %s", path); return false; }
    uint64_t header_len = 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || pread(fd, &header_len, 8, 0) != 8
        || header_len == 0 || header_len > (uint64_t)st.st_size - 8) {
        close(fd);
        qw_errf(err, errcap, "bad safetensors header in %s", path);
        return false;
    }
    char *header = malloc(header_len + 1);
    if (!header || (uint64_t)pread(fd, header, header_len, 8) != header_len) {
        free(header); close(fd);
        qw_errf(err, errcap, "short header read on %s", path);
        return false;
    }
    close(fd);
    qj_doc doc;
    const bool ok = qj_parse(&doc, header, header_len);
    free(header);
    if (!ok) { qw_errf(err, errcap, "bad safetensors header in %s", path); qj_free(&doc); return false; }
    const qj_node *meta = qj_get(&doc, qj_root(&doc), "__metadata__");
    char placement[16] = "";
    if (meta) qj_str_copy(&doc, meta, "placement", placement, sizeof placement);
    if (!strcmp(placement, "cpu")) { qj_free(&doc); return true; }
    for (const qj_node *m = qj_first(&doc, qj_root(&doc)); m; m = qj_next(&doc, m)) {
        if (m->type != QJ_OBJECT || qw_name_is_host(doc.text + m->key_off, m->key_len)) continue;
        const qj_node *offs = qj_get(&doc, m, "data_offsets");
        const qj_node *o0 = offs ? qj_idx(&doc, offs, 0) : NULL, *o1 = offs ? qj_idx(&doc, offs, 1) : NULL;
        if (o0 && o1) *bytes += (uint64_t)(o1->u.num - o0->u.num);
    }
    qj_free(&doc);
    return true;
}

/* Refuses a model that does not fit in the memory the machine has free now.
 *
 * The weights the GPU reads are wired while it reads them: the system can
 * neither compress nor swap them, so a model that does not fit squeezes
 * everything else until the kernel itself cannot run.  Two 80 GB loads side
 * by side on a 128 GB machine end in a watchdog panic, not an error message.
 * So the check comes first, from the headers, before a byte is mapped.
 *
 * "Free" is the system's own figure (kern.memorystatus_level, what
 * memory_pressure reports): unused memory plus what can be reclaimed without
 * compressing anyone, file cache included -- this model's own files, if a
 * previous run left them cached, count as available.  The margin covers the
 * KV cache, scratch buffers and the rest of the system at a modest context.
 * QWASAR_SKIP_MEMORY_CHECK=1 loads regardless; QWASAR_MEMORY_FREE_GB=<n>
 * pretends n GB are free, which is how tests reach the refusal. */
static bool qw_memory_check(qwasar_engine *e, uint64_t device_bytes, char *err, size_t errcap) {
    const char *skip = getenv("QWASAR_SKIP_MEMORY_CHECK");
    if (skip && *skip && strcmp(skip, "0")) return true;
    const double gb = 1024.0 * 1024.0 * 1024.0;
    const uint64_t need = device_bytes + device_bytes / 10 + ((uint64_t)2 << 30);

    const uint64_t limit = qw_gpu_working_set_limit();
    if (limit && need > limit) {
        qw_errf(err, errcap, "this model needs about %.1f GB of GPU memory and this Mac allows "
                "%.1f GB; it cannot run here", need / gb, limit / gb);
        return false;
    }
    uint64_t total = 0;
    size_t len = sizeof total;
    if (sysctlbyname("hw.memsize", &total, &len, NULL, 0) != 0 || !total) return true;
    const char *pretend = getenv("QWASAR_MEMORY_FREE_GB");   /* for testing the check */

    /* A process that just exited -- the previous server, on a restart -- is
     * still handing its memory back for a second or two; the figure climbs
     * as it does.  Look again for up to five seconds before refusing. */
    uint64_t avail = 0;
    for (int tries = 0; ; tries++) {
        int level = -1;
        len = sizeof level;
        if (sysctlbyname("kern.memorystatus_level", &level, &len, NULL, 0) != 0 || level < 0)
            return true;                                /* cannot tell: do not guess */
        avail = pretend && *pretend ? (uint64_t)(atof(pretend) * gb) : total / 100 * (uint64_t)level;
        if (need <= avail || tries >= 10 || (pretend && *pretend)) break;
        usleep(500 * 1000);
    }
    if (need > avail) {
        qw_errf(err, errcap, "this model needs about %.1f GB of memory and only %.1f GB of %.0f GB "
                "is free now; close other large programs (another model, a VM) and try again, "
                "or set QWASAR_SKIP_MEMORY_CHECK=1 to load anyway", need / gb, avail / gb, total / gb);
        return false;
    }
    if (e->opts.verbose)
        fprintf(stderr, "qwasar: memory check: %.1f GB needed, %.1f GB free\n", need / gb, avail / gb);
    return true;
}

static bool qw_load_shards(qwasar_engine *e, char *err, size_t errcap) {
    /* Prefer the index, which names every shard; fall back to the single-file
     * layout that small conversions use. */
    char path[1200];
    snprintf(path, sizeof path, "%s/model.safetensors.index.json", e->model_path);

    qj_doc idx;
    if (qj_parse_file(&idx, path)) {
        const qj_node *map = qj_get(&idx, qj_root(&idx), "weight_map");
        if (!map) {
            qw_errf(err, errcap, "index has no weight_map");
            qj_free(&idx);
            return false;
        }
        /* Collect the distinct shard filenames in first-seen order. */
        char seen[QW_MAX_SHARDS][256];
        int n_seen = 0;
        for (const qj_node *m = qj_first(&idx, map); m; m = qj_next(&idx, m)) {
            if (m->type != QJ_STRING) continue;
            const char *f = idx.text + m->u.str.off;
            uint32_t fl = m->u.str.len;
            bool dup = false;
            for (int i = 0; i < n_seen; i++)
                if (strlen(seen[i]) == fl && !memcmp(seen[i], f, fl)) { dup = true; break; }
            if (dup) continue;
            if (n_seen >= QW_MAX_SHARDS || fl >= sizeof seen[0]) {
                qw_errf(err, errcap, "too many shards in index");
                qj_free(&idx);
                return false;
            }
            memcpy(seen[n_seen], f, fl);
            seen[n_seen][fl] = 0;
            n_seen++;
        }
        qj_free(&idx);

        uint64_t device_bytes = 0;
        for (int i = 0; i < n_seen; i++) {
            snprintf(path, sizeof path, "%s/%s", e->model_path, seen[i]);
            if (!qw_shard_device_bytes(path, &device_bytes, err, errcap)) return false;
        }
        if (!qw_memory_check(e, device_bytes, err, errcap)) return false;

        for (int i = 0; i < n_seen; i++) {
            snprintf(path, sizeof path, "%s/%s", e->model_path, seen[i]);
            if (!qw_load_shard(e, path, err, errcap)) return false;
        }
        return n_seen > 0;
    }
    qj_free(&idx);

    snprintf(path, sizeof path, "%s/model.safetensors", e->model_path);
    uint64_t device_bytes = 0;
    if (!qw_shard_device_bytes(path, &device_bytes, err, errcap)) return false;
    if (!qw_memory_check(e, device_bytes, err, errcap)) return false;
    return qw_load_shard(e, path, err, errcap);
}

/* ---- config -------------------------------------------------------------- */

static bool qw_load_config(qwasar_engine *e, char *err, size_t errcap) {
    char path[1200];
    snprintf(path, sizeof path, "%s/config.json", e->model_path);

    qj_doc d;
    if (!qj_parse_file(&d, path)) {
        qw_errf(err, errcap, "cannot read config.json: %s", d.err);
        qj_free(&d);
        return false;
    }
    const qj_node *root = qj_root(&d);

    char model_type[64] = "";
    qj_str_copy(&d, root, "model_type", model_type, sizeof model_type);
    const qj_node *tc = qj_get(&d, root, "text_config");
    /* qwen4_moe is the release name of the qwen4_exp architecture: Qwen4
     * 35B-A3B has the layers of Flash-Next at other dimensions, and every
     * dimension is read from the config. */
    const bool qwen4_moe = !strcmp(model_type, "qwen4_moe") || !strcmp(model_type, "qwen4_moe_text");
    if (!tc && (!strcmp(model_type, "qwen4_exp_text") || !strcmp(model_type, "qwen4_moe_text"))) {
        /* A text-only checkpoint of the family keeps the text fields at the root. */
        tc = root;
    }
    if (qwen4_moe || !strcmp(model_type, "qwen4_exp_text"))
        snprintf(model_type, sizeof model_type, "qwen4_exp");
    if (!tc) {
        qw_errf(err, errcap, "config.json has no text_config -- is this a Qwen3.8 VLM checkpoint?");
        qj_free(&d);
        return false;
    }
    qw_family family;
    if (!strcmp(model_type, "qwen3_5"))       family = QW_FAMILY_QWEN3_5;
    else if (!strcmp(model_type, "qwen4_exp")) family = QW_FAMILY_QWEN4_EXP;
    else {
        qw_errf(err, errcap,
                "unsupported model_type \"%s\" (qwasar implements qwen3_5, qwen4_exp "
                "and qwen4_moe)", model_type);
        qj_free(&d);
        return false;
    }

    qw_config *c = &e->config;
    memset(c, 0, sizeof *c);
    c->family = family;
    c->qwen4_moe = qwen4_moe;

    c->hidden_size             = (int32_t)qj_int_or(&d, tc, "hidden_size", 0);
    c->intermediate_size       = (int32_t)qj_int_or(&d, tc, "intermediate_size", 0);
    c->num_hidden_layers       = (int32_t)qj_int_or(&d, tc, "num_hidden_layers", 0);
    c->num_attention_heads     = (int32_t)qj_int_or(&d, tc, "num_attention_heads", 0);
    c->num_key_value_heads     = (int32_t)qj_int_or(&d, tc, "num_key_value_heads", 0);
    c->head_dim                = (int32_t)qj_int_or(&d, tc, "head_dim", 0);
    c->vocab_size              = (int32_t)qj_int_or(&d, tc, "vocab_size", 0);
    c->full_attention_interval = (int32_t)qj_int_or(&d, tc, "full_attention_interval", 4);
    c->rms_norm_eps            = (float)qj_num_or(&d, tc, "rms_norm_eps", 1e-6);
    c->tie_word_embeddings     = qj_bool_or(&d, tc, "tie_word_embeddings", false);
    c->attn_output_gate        = qj_bool_or(&d, tc, "attn_output_gate", false);
    c->max_position_embeddings = (int32_t)qj_int_or(&d, tc, "max_position_embeddings", 32768);

    c->linear_num_value_heads  = (int32_t)qj_int_or(&d, tc, "linear_num_value_heads", 0);
    c->linear_num_key_heads    = (int32_t)qj_int_or(&d, tc, "linear_num_key_heads", 0);
    c->linear_key_head_dim     = (int32_t)qj_int_or(&d, tc, "linear_key_head_dim", 0);
    c->linear_value_head_dim   = (int32_t)qj_int_or(&d, tc, "linear_value_head_dim", 0);
    c->linear_conv_kernel_dim  = (int32_t)qj_int_or(&d, tc, "linear_conv_kernel_dim", 4);

    /* An explicit schedule wins over the interval when the config carries
     * one.  qwen4_exp spells its sparse layers "full_attention"; either
     * name that is not linear_attention is the attention kind. */
    const qj_node *lt = qj_get(&d, tc, "layer_types");
    if (lt && lt->type == QJ_ARRAY) {
        int i = 0;
        for (const qj_node *v = qj_first(&d, lt); v && i < QW_MAX_LAYERS; v = qj_next(&d, v), i++) {
            const char *sv = v->type == QJ_STRING ? d.text + v->u.str.off : "";
            const uint32_t sl = v->type == QJ_STRING ? v->u.str.len : 0;
            c->layer_linear[i] = (sl == 16 && !memcmp(sv, "linear_attention", 16)) ? 1 : 0;
        }
        c->layer_types_given = i > 0;
    }

    if (family == QW_FAMILY_QWEN4_EXP) {
        /* PLAN-flash-next.md, Phase 0: every one of these is a fact from the
         * modular source, and the shapes bound below are where a wrong one
         * shows up first. */
        c->attn_output_gate               = true;      /* q_proj is [q | gate] per head */
        c->num_experts                    = (int32_t)qj_int_or(&d, tc, "num_experts", 0);
        c->num_experts_per_tok            = (int32_t)qj_int_or(&d, tc, "num_experts_per_tok", 0);
        c->moe_intermediate_size          = (int32_t)qj_int_or(&d, tc, "moe_intermediate_size", 0);
        c->shared_expert_intermediate_size= (int32_t)qj_int_or(&d, tc, "shared_expert_intermediate_size", 0);
        c->norm_topk_prob                 = qj_bool_or(&d, tc, "norm_topk_prob", true);
        c->hc_count                       = (int32_t)qj_int_or(&d, tc, "hc_count", 4);
        c->hc_lowrank                     = (int32_t)qj_int_or(&d, tc, "hc_lowrank", 320);
        c->indexer_n_heads                = (int32_t)qj_int_or(&d, tc, "indexer_n_heads", 0);
        c->indexer_kv_heads               = (int32_t)qj_int_or(&d, tc, "indexer_kv_heads", 1);
        c->indexer_head_dim               = (int32_t)qj_int_or(&d, tc, "indexer_head_dim", 0);
        c->indexer_budget                 = (int32_t)qj_int_or(&d, tc, "indexer_budget", 0);
        c->indexer_compress_ratio         = (int32_t)qj_int_or(&d, tc, "indexer_compress_ratio", 1);
        c->ple_embed_dim                  = (int32_t)qj_int_or(&d, tc, "ple_embed_dim", c->hidden_size);
        c->ple_conv_kernel_size           = (int32_t)qj_int_or(&d, tc, "ple_conv_kernel_size", 4);
        c->ngram_size                     = (int32_t)qj_int_or(&d, tc, "ngram_size", 3);
        c->heads_per_ngram                = (int32_t)qj_int_or(&d, tc, "heads_per_ngram", 8);
        c->ngram_vocab_size_base          = (int64_t)qj_num_or(&d, tc, "ngram_vocab_size_base", 20000000);
        c->ngram_divisor                  = (int32_t)qj_int_or(&d, tc, "make_ngram_vocab_size_divisible_by", 128);
        c->ngram_seed                     = (int32_t)qj_int_or(&d, tc, "seed", 1234);
        c->ple_layer = -1;
        const qj_node *pl = qj_get(&d, tc, "ple_layer_ids");
        if (pl && pl->type == QJ_ARRAY) {
            const qj_node *v = qj_first(&d, pl);
            if (v && v->type == QJ_NUMBER) c->ple_layer = (int32_t)v->u.num - 1;   /* one-indexed */
        }
        char gate[32] = "";
        qj_str_copy(&d, tc, "output_gate_type", gate, sizeof gate);
        c->gdn_gate_sigmoid = !strcmp(gate, "sigmoid");
        /* The dense-MLP scratch is sized from this; the family has no dense
         * MLP, so it gets the expert width and the buffers stay small. */
        if (c->intermediate_size <= 0) c->intermediate_size = c->moe_intermediate_size;
        if (c->indexer_kv_heads != 1) {
            qw_errf(err, errcap, "qwen4_exp: indexer_kv_heads must be 1, got %d", c->indexer_kv_heads);
            qj_free(&d);
            return false;
        }
    }

    const qj_node *rp = qj_get(&d, tc, "rope_parameters");
    c->rope_theta            = (float)qj_num_or(&d, rp, "rope_theta", 10000.0);
    c->partial_rotary_factor = (float)qj_num_or(&d, rp, "partial_rotary_factor",
                                   qj_num_or(&d, tc, "partial_rotary_factor", 1.0));
    c->mrope_interleaved     = qj_bool_or(&d, rp, "mrope_interleaved", false);
    c->rotary_dim            = (int32_t)(c->head_dim * c->partial_rotary_factor);

    const qj_node *ms = qj_get(&d, rp, "mrope_section");
    for (int i = 0; i < 3; i++) {
        const qj_node *v = qj_idx(&d, ms, (uint32_t)i);
        c->mrope_section[i] = v ? (int32_t)v->u.num : 0;
    }

    /* YaRN, as Qwen's model cards add it: rope_type "yarn" with a factor and
     * the trained window, in rope_parameters or the older rope_scaling.  The
     * window is factor x trained whether or not max_position_embeddings was
     * raised to match -- the cards leave it alone. */
    c->rope_mscale = 1.0f;
    const qj_node *rs = qj_get(&d, tc, "rope_scaling");
    if (!rs || rs->type != QJ_OBJECT) rs = rp;
    char rope_type[16] = "";
    if (!qj_str_copy(&d, rs, "rope_type", rope_type, sizeof rope_type))
        qj_str_copy(&d, rs, "type", rope_type, sizeof rope_type);
    if (!strcmp(rope_type, "yarn")) {
        c->rope_yarn          = true;
        c->rope_yarn_factor   = (float)qj_num_or(&d, rs, "factor", 1.0);
        c->rope_yarn_original = (int32_t)qj_int_or(&d, rs, "original_max_position_embeddings",
                                                   c->max_position_embeddings);
        c->rope_yarn_beta_fast = (float)qj_num_or(&d, rs, "beta_fast", 32.0);
        c->rope_yarn_beta_slow = (float)qj_num_or(&d, rs, "beta_slow", 1.0);
        c->rope_mscale = (float)qj_num_or(&d, rs, "attention_factor",
                                          qw_yarn_mscale(c->rope_yarn_factor));
        if (c->rope_yarn_factor < 1.0f || c->rope_yarn_original <= 0) {
            qw_errf(err, errcap, "rope_scaling: yarn needs factor >= 1 and "
                                 "original_max_position_embeddings, got %g and %d",
                    (double)c->rope_yarn_factor, c->rope_yarn_original);
            qj_free(&d);
            return false;
        }
        const double window = (double)c->rope_yarn_factor * c->rope_yarn_original;
        if (window > c->max_position_embeddings)
            c->max_position_embeddings = window > INT32_MAX ? INT32_MAX : (int32_t)window;
        /* Flash-Next's indexer pools rotated keys with its own RoPE, and that
         * path has not been taught the scaling. */
        if (c->family == QW_FAMILY_QWEN4_EXP) {
            qw_errf(err, errcap, "rope_scaling: yarn is not implemented for qwen4_exp");
            qj_free(&d);
            return false;
        }
    } else if (*rope_type && strcmp(rope_type, "default")) {
        qw_errf(err, errcap, "rope_scaling: rope_type \"%s\" is not implemented", rope_type);
        qj_free(&d);
        return false;
    }

    /* Quantisation may appear as "quantization" or "quantization_config". */
    const qj_node *q = qj_get(&d, root, "quantization");
    if (!q) q = qj_get(&d, root, "quantization_config");
    c->quant_bits       = (int32_t)qj_int_or(&d, q, "bits", 0);
    c->quant_group_size = (int32_t)qj_int_or(&d, q, "group_size", 0);

    c->bos_token_id           = (int32_t)qj_int_or(&d, tc, "bos_token_id", -1);
    c->image_token_id         = (int32_t)qj_int_or(&d, root, "image_token_id", -1);
    c->video_token_id         = (int32_t)qj_int_or(&d, root, "video_token_id", -1);
    c->vision_start_token_id  = (int32_t)qj_int_or(&d, root, "vision_start_token_id", -1);
    c->vision_end_token_id    = (int32_t)qj_int_or(&d, root, "vision_end_token_id", -1);

    const qj_node *eos = qj_get(&d, root, "eos_token_id");
    if (!eos) eos = qj_get(&d, tc, "eos_token_id");
    if (eos && eos->type == QJ_ARRAY) {
        for (const qj_node *v = qj_first(&d, eos); v && c->n_eos < 8; v = qj_next(&d, v))
            c->eos_token_ids[c->n_eos++] = (int32_t)v->u.num;
    } else if (eos && eos->type == QJ_NUMBER) {
        c->eos_token_ids[c->n_eos++] = (int32_t)eos->u.num;
    }
    {
        bool has_im_end = false;
        for (int i = 0; i < c->n_eos; i++) has_im_end |= c->eos_token_ids[i] == QW_TOKEN_IM_END;
        if (!has_im_end && c->n_eos < 8) c->eos_token_ids[c->n_eos++] = QW_TOKEN_IM_END;
    }
    {
        const qj_node *me = qj_get(&d, tc ? tc : root, "eos_token_id");
        if (me && me->type == QJ_ARRAY) me = qj_first(&d, me);
        c->model_eos = (me && me->type == QJ_NUMBER) ? (int32_t)me->u.num
                     : (c->n_eos ? c->eos_token_ids[0] : -1);
    }

    const qj_node *vc = qj_get(&d, root, "vision_config");
    if (vc) {
        c->has_vision                = true;
        c->vis_depth                 = (int32_t)qj_int_or(&d, vc, "depth", 0);
        c->vis_hidden_size           = (int32_t)qj_int_or(&d, vc, "hidden_size", 0);
        c->vis_intermediate_size     = (int32_t)qj_int_or(&d, vc, "intermediate_size", 0);
        c->vis_num_heads             = (int32_t)qj_int_or(&d, vc, "num_heads", 0);
        c->vis_patch_size            = (int32_t)qj_int_or(&d, vc, "patch_size", 0);
        c->vis_temporal_patch_size   = (int32_t)qj_int_or(&d, vc, "temporal_patch_size", 0);
        c->vis_spatial_merge_size    = (int32_t)qj_int_or(&d, vc, "spatial_merge_size", 0);
        c->vis_in_channels           = (int32_t)qj_int_or(&d, vc, "in_channels", 3);
        c->vis_out_hidden_size       = (int32_t)qj_int_or(&d, vc, "out_hidden_size", 0);
        c->vis_num_position_embeddings = (int32_t)qj_int_or(&d, vc, "num_position_embeddings", 0);
    }

    qj_free(&d);

    if (c->num_hidden_layers <= 0 || c->num_hidden_layers > QW_MAX_LAYERS) {
        qw_errf(err, errcap, "unsupported num_hidden_layers %d", c->num_hidden_layers);
        return false;
    }
    /* The default here is only a default: every quantised tensor's group is
     * read from its own shapes at bind, since MLX builds mix them (group 32
     * for most of Flash-Next, 64 for its 8-bit router). */
    if (c->quant_bits != 4 || (c->quant_group_size != 64 && c->quant_group_size != 32)) {
        qw_errf(err, errcap,
                "unsupported quantisation (bits=%d group_size=%d); qwasar implements "
                "MLX affine 4-bit with group_size 64 or 32",
                c->quant_bits, c->quant_group_size);
        return false;
    }
    qw_config_derive(c, &e->shape);
    return true;
}

/* ---- weight resolution ---------------------------------------------------- */

/* The quantisation group of a bound linear or bank, from the scales' last
 * dimension: in_features / groups.  The kernels are built for 32 and 64. */
static bool qw_qgroup_from_shapes(qw_qlinear *ql, const char *prefix, char *err, size_t errcap) {
    const int64_t groups = ql->scales->shape[ql->scales->ndim - 1];
    const int32_t g = groups > 0 ? (int32_t)(ql->in_features / groups) : 0;
    if ((g != 32 && g != 64) || (int64_t)g * groups != ql->in_features) {
        qw_errf(err, errcap, "%s: %lld scale groups over %d inputs is not group 32 or 64",
                prefix, (long long)groups, ql->in_features);
        return false;
    }
    ql->group_size = g;
    return true;
}

/* Binds one quantised linear and cross-checks the shapes implied by the MLX
 * affine layout, which is where a mis-parsed config shows up first. */
/* `stored_rows` is the row count of the tensors; the linear reads the first
 * `out_features` of them.  The two differ only where a build appends other
 * rows to a matrix (qw_bind_hc). */
static bool qw_bind_qlinear_rows(qwasar_engine *e, qw_qlinear *ql, const char *prefix,
                                 int32_t in_features, int32_t out_features, int32_t stored_rows,
                                 char *err, size_t errcap) {
    ql->weight = qw_table_findf(&e->tensors, "%s.weight", prefix);
    ql->scales = qw_table_findf(&e->tensors, "%s.scales", prefix);
    ql->biases = qw_table_findf(&e->tensors, "%s.biases", prefix);
    if (!ql->weight || !ql->scales || !ql->biases) {
        qw_errf(err, errcap, "missing quantised tensors for %s", prefix);
        return false;
    }
    ql->in_features  = in_features;
    ql->out_features = out_features;

    const int32_t words   = in_features / 8;                    /* 8 nibbles per u32 */
    if (!qw_qgroup_from_shapes(ql, prefix, err, errcap)) return false;
    const int32_t groups  = in_features / ql->group_size;
    if (ql->weight->ndim != 2 || ql->weight->shape[0] != stored_rows
        || ql->weight->shape[1] != words) {
        qw_errf(err, errcap, "%s.weight is [%lld,%lld], expected [%d,%d]", prefix,
                (long long)ql->weight->shape[0], (long long)ql->weight->shape[1],
                stored_rows, words);
        return false;
    }
    if (ql->scales->ndim != 2 || ql->scales->shape[0] != stored_rows
        || ql->scales->shape[1] != groups || ql->biases->nbytes != ql->scales->nbytes) {
        qw_errf(err, errcap, "%s.scales is [%lld,%lld], expected [%d,%d]", prefix,
                (long long)ql->scales->shape[0], (long long)ql->scales->shape[1],
                stored_rows, groups);
        return false;
    }
    e->weight_bytes_text += ql->weight->nbytes + ql->scales->nbytes + ql->biases->nbytes;
    return true;
}

static bool qw_bind_qlinear(qwasar_engine *e, qw_qlinear *ql, const char *prefix,
                            int32_t in_features, int32_t out_features,
                            char *err, size_t errcap) {
    return qw_bind_qlinear_rows(e, ql, prefix, in_features, out_features, out_features, err, errcap);
}

static const qw_tensor *qw_bind_norm(qwasar_engine *e, const char *fmt, int layer,
                                     int32_t dim, char *err, size_t errcap) {
    const qw_tensor *t = qw_table_findf(&e->tensors, fmt, layer);
    if (!t) {
        char name[256];
        snprintf(name, sizeof name, fmt, layer);
        qw_errf(err, errcap, "missing tensor %s", name);
        return NULL;
    }
    if (t->ndim != 1 || t->shape[0] != dim) {
        qw_errf(err, errcap, "%s has shape [%lld], expected [%d]", t->name,
                (long long)t->shape[0], dim);
        return NULL;
    }
    e->weight_bytes_text += t->nbytes;
    return t;
}

/* ---- MTP draft head -------------------------------------------------------
 *
 * The head is a separate repository, not part of the checkpoint, and it has to
 * be: mlx-lm's qwen3_5 sanitize() reacts to the presence of any `mtp.` key by
 * shifting every trunk norm weight by one, so a merged directory is a trap for
 * the Python stack even though it would be nothing to us.  Its tensor names are
 * bare -- `fc.weight`, `layers.0.self_attn.q_proj.weight` -- and the base
 * model's are all under `language_model.`, so the two name sets share one table
 * without prefixing or collision. */

static bool qw_bind_dense(qwasar_engine *e, qw_dense *d, const char *name,
                          int32_t in_features, int32_t out_features,
                          char *err, size_t errcap) {
    d->weight = qw_table_find(&e->tensors, name);
    if (!d->weight) {
        qw_errf(err, errcap, "MTP head is missing %s", name);
        return false;
    }
    if (d->weight->dtype != QW_DT_BF16) {
        qw_errf(err, errcap, "%s is %s, expected bf16", name,
                qw_dtype_name(d->weight->dtype));
        return false;
    }
    if (d->weight->ndim != 2 || d->weight->shape[0] != out_features
        || d->weight->shape[1] != in_features) {
        qw_errf(err, errcap, "%s is [%lld,%lld], expected [%d,%d]", name,
                (long long)d->weight->shape[0], (long long)d->weight->shape[1],
                out_features, in_features);
        return false;
    }
    d->in_features  = in_features;
    d->out_features = out_features;
    e->weight_bytes_mtp += d->weight->nbytes;
    return true;
}

static const qw_tensor *qw_bind_mtp_norm(qwasar_engine *e, const char *name,
                                         int32_t dim, char *err, size_t errcap) {
    const qw_tensor *t = qw_table_find(&e->tensors, name);
    if (!t) {
        qw_errf(err, errcap, "MTP head is missing %s", name);
        return NULL;
    }
    if (t->ndim != 1 || t->shape[0] != dim) {
        qw_errf(err, errcap, "%s has shape [%lld], expected [%d]", name,
                (long long)t->shape[0], dim);
        return NULL;
    }
    e->weight_bytes_mtp += t->nbytes;
    return t;
}

/* ---- quantising the head --------------------------------------------------
 *
 * The head ships in bf16 and every drafted token reads all 849 MB of it, next
 * to the 715 MB of the base model's output head.  Converting it to the same
 * MLX affine 4-bit format the rest of the model uses cuts that to 239 MB, and
 * costs nothing that matters: the head only proposes, so quantisation error can
 * change which token it suggests but never which one is emitted.  It is the one
 * place in this engine where precision is purely an efficiency question.
 *
 * The format is described at the top of qwasar_gpu.h.  Groups are 64 wide along
 * the input dimension, the scale and bias are stored bf16, and the nibble is
 * unsigned -- so the bias carries the group's minimum rather than a zero point.
 *
 * Scale and bias are rounded to bf16 BEFORE the nibbles are chosen.  Choosing
 * them against the full-precision scale and then storing a rounded one would
 * bias every weight in the group by whatever the rounding moved. */

static uint16_t qw_f32_to_bf16_c(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof u);
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

static void qw_quant_row(const uint16_t *src, int32_t in_features,
                         uint32_t *w_out, uint16_t *sc_out, uint16_t *bi_out) {
    const int32_t groups = in_features / 64;
    for (int32_t g = 0; g < groups; g++) {
        const uint16_t *v = src + (size_t)g * 64;
        float lo = qw_bf16_to_f32_c(v[0]), hi = lo;
        for (int j = 1; j < 64; j++) {
            const float x = qw_bf16_to_f32_c(v[j]);
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
        const uint16_t bi_b = qw_f32_to_bf16_c(lo);
        const float    bi   = qw_bf16_to_f32_c(bi_b);
        const uint16_t sc_b = qw_f32_to_bf16_c((hi - lo) / 15.0f);
        const float    sc   = qw_bf16_to_f32_c(sc_b);
        sc_out[g] = sc_b;
        bi_out[g] = bi_b;

        const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        for (int j = 0; j < 64; j += 8) {
            uint32_t word = 0;
            for (int t = 0; t < 8; t++) {
                float q = (qw_bf16_to_f32_c(v[j + t]) - bi) * inv + 0.5f;
                int32_t n = (int32_t)q;
                if (n < 0) n = 0;
                if (n > 15) n = 15;
                word |= (uint32_t)n << (4 * t);
            }
            w_out[(g * 64 + j) / 8] = word;
        }
    }
}

/* Fills `ql` from `d`, writing into the arena at `*off` and advancing it. */
static void qw_quant_dense(qwasar_engine *e, qw_qlinear *ql, const qw_dense *d,
                           qw_tensor *slots, qw_buf buf, size_t *off) {
    const int32_t in = d->in_features, out = d->out_features;
    const int32_t words = in / 8, groups = in / 64;
    const size_t w_bytes  = (size_t)out * words  * 4;
    const size_t sb_bytes = (size_t)out * groups * 2;

    char *base = qw_buf_contents(buf);
    qw_tensor *tw = &slots[0], *ts = &slots[1], *tb = &slots[2];
    *tw = (qw_tensor){ "mtp.weight", buf, *off,            w_bytes,  QW_DT_U32,  2, { out, words }, NULL };
    *ts = (qw_tensor){ "mtp.scales", buf, *off + w_bytes,  sb_bytes, QW_DT_BF16, 2, { out, groups }, NULL };
    *tb = (qw_tensor){ "mtp.biases", buf, *off + w_bytes + sb_bytes, sb_bytes, QW_DT_BF16, 2, { out, groups }, NULL };

    const uint16_t *src = qw_tensor_data(d->weight);
    uint32_t *w  = (uint32_t *)(base + tw->offset);
    uint16_t *sc = (uint16_t *)(base + ts->offset);
    uint16_t *bi = (uint16_t *)(base + tb->offset);
    for (int32_t r = 0; r < out; r++)
        qw_quant_row(src + (size_t)r * in, in,
                     w + (size_t)r * words, sc + (size_t)r * groups,
                     bi + (size_t)r * groups);

    ql->weight = tw; ql->scales = ts; ql->biases = tb;
    ql->in_features = in; ql->out_features = out; ql->group_size = 64;
    *off += w_bytes + 2 * sb_bytes;
    e->weight_bytes_mtp_q4 += w_bytes + 2 * sb_bytes;
}

static bool qw_quantise_mtp(qwasar_engine *e, char *err, size_t errcap) {
    qw_mtp *m = &e->mtp;
    qw_dense *dense[8] = { &m->fc, &m->q_proj, &m->k_proj, &m->v_proj,
                           &m->o_proj, &m->gate_proj, &m->up_proj, &m->down_proj };
    qw_qlinear *out[8] = { &m->q_fc, &m->q_q, &m->q_k, &m->q_v,
                           &m->q_o, &m->q_gate, &m->q_up, &m->q_down };

    size_t total = 0;
    for (int i = 0; i < 8; i++) {
        const int32_t in = dense[i]->in_features, o = dense[i]->out_features;
        total += (size_t)o * (in / 8) * 4 + 2 * (size_t)o * (in / 64) * 2;
    }
    m->q4 = qw_buf_alloc(total);
    if (!m->q4) {
        qw_errf(err, errcap, "cannot allocate %.0f MB for the quantised MTP head",
                (double)total / 1e6);
        return false;
    }

    size_t off = 0;
    for (int i = 0; i < 8; i++)
        qw_quant_dense(e, out[i], dense[i], &m->q4t[i * 3], m->q4, &off);
    m->quantised = true;
    return true;
}

static bool qw_load_mtp(qwasar_engine *e, const char *dir, char *err, size_t errcap) {
    const qw_config *c = &e->config;
    qw_mtp *m = &e->mtp;
    char path[1200];

    /* The head's own config is not a load input -- the head is built from the
     * base model's dimensions -- but block_size lives only there, and reading it
     * is also the cheapest check that this directory is a head and not, say,
     * another copy of the model. */
    snprintf(path, sizeof path, "%s/config.json", dir);
    qj_doc cfg;
    if (!qj_parse_file(&cfg, path)) {
        qw_errf(err, errcap, "cannot read %s", path);
        return false;
    }
    char mt[64] = "";
    qj_str_copy(&cfg, qj_root(&cfg), "model_type", mt, sizeof mt);
    if (strcmp(mt, "qwen3_5_mtp")) {
        qw_errf(err, errcap, "%s declares model_type \"%s\", expected qwen3_5_mtp",
                path, mt);
        qj_free(&cfg);
        return false;
    }
    m->block_size = (int32_t)qj_int_or(&cfg, qj_root(&cfg), "block_size", 0);
    qj_free(&cfg);
    if (m->block_size < 1) {
        qw_errf(err, errcap, "MTP head declares no usable block_size");
        return false;
    }

    snprintf(path, sizeof path, "%s/model.safetensors", dir);
    const uint32_t before = e->tensors.count;
    if (!qw_load_shard(e, path, err, errcap)) return false;
    if (!qw_table_index(&e->tensors)) { qw_errf(err, errcap, "out of memory"); return false; }

    /* Fifteen tensors, no more and no less.  A head that gained or lost one is
     * not a head this code understands, and drafting from a partly bound one
     * would show up only as a mysteriously bad acceptance rate. */
    const uint32_t added = e->tensors.count - before;
    if (added != 15) {
        qw_errf(err, errcap, "MTP head has %u tensors, expected 15", added);
        return false;
    }

    const int32_t h  = c->hidden_size;
    const int32_t qd = c->num_attention_heads * c->head_dim;

    /* q_proj emits query and gate together, exactly as the base model's full
     * attention layers do (attn_output_gate). */
    if (!qw_bind_dense(e, &m->fc,        "fc.weight",                          2 * h, h, err, errcap)
     || !qw_bind_dense(e, &m->q_proj,    "layers.0.self_attn.q_proj.weight",   h, 2 * qd, err, errcap)
     || !qw_bind_dense(e, &m->k_proj,    "layers.0.self_attn.k_proj.weight",   h, c->num_key_value_heads * c->head_dim, err, errcap)
     || !qw_bind_dense(e, &m->v_proj,    "layers.0.self_attn.v_proj.weight",   h, c->num_key_value_heads * c->head_dim, err, errcap)
     || !qw_bind_dense(e, &m->o_proj,    "layers.0.self_attn.o_proj.weight",   qd, h, err, errcap)
     || !qw_bind_dense(e, &m->gate_proj, "layers.0.mlp.gate_proj.weight",      h, c->intermediate_size, err, errcap)
     || !qw_bind_dense(e, &m->up_proj,   "layers.0.mlp.up_proj.weight",        h, c->intermediate_size, err, errcap)
     || !qw_bind_dense(e, &m->down_proj, "layers.0.mlp.down_proj.weight",      c->intermediate_size, h, err, errcap))
        return false;

    m->pre_fc_norm_hidden    = qw_bind_mtp_norm(e, "pre_fc_norm_hidden.weight", h, err, errcap);
    m->pre_fc_norm_embedding = qw_bind_mtp_norm(e, "pre_fc_norm_embedding.weight", h, err, errcap);
    m->norm                  = qw_bind_mtp_norm(e, "norm.weight", h, err, errcap);
    m->input_layernorm       = qw_bind_mtp_norm(e, "layers.0.input_layernorm.weight", h, err, errcap);
    m->post_attention_layernorm =
        qw_bind_mtp_norm(e, "layers.0.post_attention_layernorm.weight", h, err, errcap);
    m->q_norm = qw_bind_mtp_norm(e, "layers.0.self_attn.q_norm.weight", c->head_dim, err, errcap);
    m->k_norm = qw_bind_mtp_norm(e, "layers.0.self_attn.k_norm.weight", c->head_dim, err, errcap);

    if (!m->pre_fc_norm_hidden || !m->pre_fc_norm_embedding || !m->norm
        || !m->input_layernorm || !m->post_attention_layernorm
        || !m->q_norm || !m->k_norm)
        return false;

    if (!qw_quantise_mtp(e, err, errcap)) return false;

    m->present = true;
    /* The bf16 originals stay mapped but are never touched again, so the
     * quantised copy is what the footprint should report. */
    e->weight_bytes += e->weight_bytes_mtp_q4;
    return true;
}

/* ---- vision tower ---------------------------------------------------------
 *
 * Bound whenever the checkpoint has one, whether or not an image is ever
 * passed: it costs pointer arithmetic, and the shape assertions are what catch
 * a checkpoint this code was not written against.  The tensors themselves are
 * already mapped and stay untouched until something asks for them.
 *
 * Everything here is bf16 with a bias, which is true of nothing in the text
 * model.  The binder therefore duplicates rather than shares qw_bind_qlinear:
 * the two formats have no overlap beyond both being weights. */

/* Total elements, whatever the rank.  The patch projection is stored as the
 * 5-D convolution kernel it was trained as, [out, T, H, W, C], and is used here
 * as the [out, T*H*W*C] matrix it is equivalent to. */
static int64_t qw_tensor_elems(const qw_tensor *t) {
    int64_t n = 1;
    for (int i = 0; i < t->ndim; i++) n *= t->shape[i];
    return n;
}

static bool qw_bind_vdense(qwasar_engine *e, qw_dense *d, const char *fmt, int idx,
                           int32_t in_features, int32_t out_features, bool want_bias,
                           char *err, size_t errcap) {
    char name[256];
    snprintf(name, sizeof name, fmt, idx);
    size_t n = strlen(name);
    snprintf(name + n, sizeof name - n, ".weight");
    d->weight = qw_table_find(&e->tensors, name);
    if (!d->weight) { qw_errf(err, errcap, "missing tensor %s", name); return false; }
    /* Rank is deliberately not checked: the patch projection is stored as the
     * 5-D convolution kernel it was trained as and used as the equivalent
     * matrix.  What has to hold is the output width and the element count. */
    if (d->weight->dtype != QW_DT_BF16 || d->weight->shape[0] != out_features
        || qw_tensor_elems(d->weight) != (int64_t)out_features * in_features) {
        qw_errf(err, errcap, "%s is %s [%lld,...] with %lld elements, "
                "expected bf16 %d x %d", name, qw_dtype_name(d->weight->dtype),
                (long long)d->weight->shape[0],
                (long long)qw_tensor_elems(d->weight), out_features, in_features);
        return false;
    }

    d->bias = NULL;
    if (want_bias) {
        snprintf(name + n, sizeof name - n, ".bias");
        d->bias = qw_table_find(&e->tensors, name);
        if (!d->bias || d->bias->ndim != 1 || d->bias->shape[0] != out_features) {
            qw_errf(err, errcap, "%s missing or not [%d]", name, out_features);
            return false;
        }
    }
    d->in_features  = in_features;
    d->out_features = out_features;
    return true;
}

static bool qw_bind_lnorm(qwasar_engine *e, qw_lnorm *n, const char *fmt, int idx,
                          int32_t dim, char *err, size_t errcap) {
    char name[256];
    snprintf(name, sizeof name, fmt, idx);
    size_t l = strlen(name);
    snprintf(name + l, sizeof name - l, ".weight");
    n->weight = qw_table_find(&e->tensors, name);
    snprintf(name + l, sizeof name - l, ".bias");
    n->bias = qw_table_find(&e->tensors, name);
    if (!n->weight || !n->bias) {
        qw_errf(err, errcap, "layer norm %s is missing a weight or a bias", name);
        return false;
    }
    if (n->weight->shape[0] != dim || n->bias->shape[0] != dim) {
        qw_errf(err, errcap, "layer norm %s is not [%d]", name, dim);
        return false;
    }
    return true;
}

static bool qw_bind_vision(qwasar_engine *e, char *err, size_t errcap) {
    const qw_config *c = &e->config;
    qw_vision *v = &e->vision;
    if (!c->has_vision) return true;

    if (c->vis_depth > QW_MAX_VIS_BLOCKS) {
        qw_errf(err, errcap, "vision tower has %d blocks, the limit is %d",
                c->vis_depth, QW_MAX_VIS_BLOCKS);
        return false;
    }

    /* 2304 learned positions is a 48 x 48 grid, and the interpolation below
     * assumes it is square.  Check rather than assume. */
    int32_t side = 1;
    while (side * side < c->vis_num_position_embeddings) side++;
    if (side * side != c->vis_num_position_embeddings) {
        qw_errf(err, errcap, "%d position embeddings is not a square grid",
                c->vis_num_position_embeddings);
        return false;
    }
    v->grid_side = side;

    const int32_t h = c->vis_hidden_size;
    const int32_t patch = c->vis_temporal_patch_size * c->vis_patch_size
                        * c->vis_patch_size * c->vis_in_channels;
    const int32_t merged = h * c->vis_spatial_merge_size * c->vis_spatial_merge_size;

    if (!qw_bind_vdense(e, &v->patch_embed, "vision_tower.patch_embed.proj", 0,
                        patch, h, true, err, errcap))
        return false;

    v->pos_embed = qw_table_find(&e->tensors, "vision_tower.pos_embed.weight");
    if (!v->pos_embed || v->pos_embed->ndim != 2
        || v->pos_embed->shape[0] != c->vis_num_position_embeddings
        || v->pos_embed->shape[1] != h) {
        qw_errf(err, errcap, "vision_tower.pos_embed.weight is not [%d,%d]",
                c->vis_num_position_embeddings, h);
        return false;
    }

    for (int32_t i = 0; i < c->vis_depth; i++) {
        qw_vis_block *b = &v->blocks[i];
        if (!qw_bind_lnorm(e, &b->norm1, "vision_tower.blocks.%d.norm1", i, h, err, errcap)
         || !qw_bind_lnorm(e, &b->norm2, "vision_tower.blocks.%d.norm2", i, h, err, errcap)
         || !qw_bind_vdense(e, &b->qkv,  "vision_tower.blocks.%d.attn.qkv",  i, h, 3 * h, true, err, errcap)
         || !qw_bind_vdense(e, &b->proj, "vision_tower.blocks.%d.attn.proj", i, h, h, true, err, errcap)
         || !qw_bind_vdense(e, &b->fc1,  "vision_tower.blocks.%d.mlp.linear_fc1", i, h, c->vis_intermediate_size, true, err, errcap)
         || !qw_bind_vdense(e, &b->fc2,  "vision_tower.blocks.%d.mlp.linear_fc2", i, c->vis_intermediate_size, h, true, err, errcap))
            return false;
    }

    /* The merger normalises a single patch and then projects four of them at
     * once, so its norm is `hidden` wide while its first linear is four times
     * that.  Those two disagreeing is what a spatial-merge mistake looks like. */
    if (!qw_bind_lnorm(e, &v->merger_norm, "vision_tower.merger.norm", 0, h, err, errcap)
     || !qw_bind_vdense(e, &v->merger_fc1, "vision_tower.merger.linear_fc1", 0, merged, merged, true, err, errcap)
     || !qw_bind_vdense(e, &v->merger_fc2, "vision_tower.merger.linear_fc2", 0, merged, c->vis_out_hidden_size, true, err, errcap))
        return false;

    v->present = true;
    return true;
}

/* ---- qwen4_exp binding ------------------------------------------------------ */

static const qw_tensor *qw_bind_bf16(qwasar_engine *e, const char *name, int ndim,
                                     int64_t d0, int64_t d1, char *err, size_t errcap);

/* A BF16 tensor the loader makes: its own device buffer, owned by the engine.
 * `*data` receives the bytes to fill. */
static qw_tensor *qw_derived_bf16(qwasar_engine *e, const char *name, int ndim,
                                  int64_t d0, int64_t d1, uint16_t **data) {
    if (e->n_derived == e->cap_derived) {
        const int32_t cap = e->cap_derived ? e->cap_derived * 2 : 256;
        qw_tensor **t = realloc(e->derived, (size_t)cap * sizeof *t);
        if (!t) return NULL;
        e->derived = t;
        qw_buf *b = realloc(e->derived_bufs, (size_t)cap * sizeof *b);
        if (!b) return NULL;
        e->derived_bufs = b;
        e->cap_derived = cap;
    }
    const size_t n = (size_t)d0 * (size_t)(ndim > 1 ? d1 : 1);
    qw_buf buf = qw_buf_alloc(n * 2);
    qw_tensor *t = calloc(1, sizeof *t);
    const char *nm = qw_arena_str(&e->names, name, strlen(name));
    if (!buf || !t || !nm) { if (buf) qw_buf_free(buf); free(t); return NULL; }
    t->name = nm;
    t->buf = buf;
    t->nbytes = n * 2;
    t->dtype = QW_DT_BF16;
    t->ndim = ndim;
    t->shape[0] = d0;
    if (ndim > 1) t->shape[1] = d1;
    e->derived[e->n_derived] = t;
    e->derived_bufs[e->n_derived++] = buf;
    e->bytes_derived += n * 2;
    *data = qw_buf_contents(buf);
    return t;
}

/* A (1+w) RMSNorm gain, BF16 [dim].  The engine applies the gain as stored,
 * so a checkpoint that keeps it centred at zero -- the released weights, and
 * MLX's builds of them -- gets a copy with the +1 added, rounded to BF16 as
 * our converter rounds it when it folds. */
static const qw_tensor *qw_bind_gain(qwasar_engine *e, const char *name, int64_t dim,
                                     char *err, size_t errcap) {
    const qw_tensor *t = qw_bind_bf16(e, name, 1, dim, 0, err, errcap);
    if (!t || !e->norm_add_one) return t;
    uint16_t *out;
    qw_tensor *d = qw_derived_bf16(e, name, 1, dim, 0, &out);
    if (!d) { qw_errf(err, errcap, "out of memory for %s", name); return NULL; }
    const uint16_t *in = qw_tensor_data(t);
    for (int64_t i = 0; i < dim; i++)
        out[i] = qw_f32_to_bf16_c(qw_bf16_to_f32_c(in[i]) + 1.0f);
    return d;
}

/* A per-head gated-delta scalar (A_log, dt_bias), BF16 [hv] as the gate
 * kernels read it.  Most builds store both BF16, but some MLX conversions of
 * Qwen3.5 keep A_log in F32; read as BF16 it gives a decay that is wrong from
 * the second token on, while the first -- decaying a zero state -- is still
 * exact.  An F32 copy is rounded to BF16 here. */
static const qw_tensor *qw_bind_gdn_scalar(qwasar_engine *e, const char *fmt, int layer,
                                           int64_t hv, char *err, size_t errcap) {
    char name[300];
    snprintf(name, sizeof name, fmt, layer);
    const qw_tensor *t = qw_table_find(&e->tensors, name);
    if (!t) { qw_errf(err, errcap, "layer %d: missing %s", layer, name); return NULL; }
    if (t->ndim != 1 || t->shape[0] != hv
        || (t->dtype != QW_DT_BF16 && t->dtype != QW_DT_F32)) {
        qw_errf(err, errcap, "%s is not BF16 or F32 [%lld]", name, (long long)hv);
        return NULL;
    }
    if (t->dtype == QW_DT_BF16) return t;
    uint16_t *out;
    qw_tensor *d = qw_derived_bf16(e, name, 1, hv, 0, &out);
    if (!d) { qw_errf(err, errcap, "out of memory for %s", name); return NULL; }
    const float *in = qw_tensor_data(t);
    for (int64_t i = 0; i < hv; i++) out[i] = qw_f32_to_bf16_c(in[i]);
    return d;
}

/* A small matrix the graph reads as BF16 [rows, cols]: bound as stored when
 * it is BF16, or dequantised into a BF16 copy when the checkpoint quantised
 * it -- MLX stores the router 8-bit and the injection weights 4-bit.  Both
 * are a few MB in all, and the router decides top-k, so it is not worth a
 * kernel of its own. */
static const qw_tensor *qw_dequant_rows(qwasar_engine *e, const char *name, const qw_tensor *w,
                                        const qw_tensor *sc, const qw_tensor *bi, int64_t row0,
                                        int64_t rows, int64_t cols, char *err, size_t errcap);

static const qw_tensor *qw_bind_small(qwasar_engine *e, const char *prefix, int64_t rows,
                                      int64_t cols, char *err, size_t errcap) {
    char p[320];
    snprintf(p, sizeof p, "%s.weight", prefix);
    const qw_tensor *w = qw_table_find(&e->tensors, p);
    if (w && w->dtype == QW_DT_BF16) return qw_bind_bf16(e, p, 2, rows, cols, err, errcap);
    const qw_tensor *sc = qw_table_findf(&e->tensors, "%s.scales", prefix);
    const qw_tensor *bi = qw_table_findf(&e->tensors, "%s.biases", prefix);
    if (!w || !sc || !bi || w->ndim != 2 || w->shape[0] != rows || sc->ndim != 2
        || sc->shape[0] != rows || bi->nbytes != sc->nbytes) {
        qw_errf(err, errcap, "%s: neither bf16 [%lld,%lld] nor a quantised matrix of that shape",
                prefix, (long long)rows, (long long)cols);
        return NULL;
    }
    const qw_tensor *d = qw_dequant_rows(e, p, w, sc, bi, 0, rows, cols, err, errcap);
    if (d) e->weight_bytes_text += w->nbytes + sc->nbytes + bi->nbytes;
    return d;
}

/* Rows [row0, row0 + rows) of a 4- or 8-bit MLX affine matrix, as a BF16
 * [rows, cols] tensor the engine owns, named `name`. */
static const qw_tensor *qw_dequant_rows(qwasar_engine *e, const char *name, const qw_tensor *w,
                                        const qw_tensor *sc, const qw_tensor *bi, int64_t row0,
                                        int64_t rows, int64_t cols, char *err, size_t errcap) {
    const int64_t bits = w->shape[1] * 32 / cols, groups = sc->shape[1];
    const int64_t group = groups ? cols / groups : 0;
    if ((bits != 4 && bits != 8) || w->shape[1] * 32 != bits * cols || group * groups != cols
        || group % (32 / bits) != 0 || row0 + rows > w->shape[0] || row0 + rows > sc->shape[0]) {
        qw_errf(err, errcap, "%s: %lld words and %lld groups per row do not describe %lld inputs",
                name, (long long)w->shape[1], (long long)groups, (long long)cols);
        return NULL;
    }
    uint16_t *out;
    qw_tensor *d = qw_derived_bf16(e, name, 2, rows, cols, &out);
    if (!d) { qw_errf(err, errcap, "out of memory for %s", name); return NULL; }
    const uint32_t *wd = (const uint32_t *)qw_tensor_data(w) + row0 * w->shape[1];
    const uint16_t *sd = (const uint16_t *)qw_tensor_data(sc) + row0 * groups;
    const uint16_t *bd = (const uint16_t *)qw_tensor_data(bi) + row0 * groups;
    const int64_t per_word = 32 / bits;
    const uint32_t mask = (1u << bits) - 1;
    for (int64_t r = 0; r < rows; r++)
        for (int64_t j = 0; j < cols; j++) {
            const uint32_t word = wd[r * w->shape[1] + j / per_word];
            const uint32_t q = (word >> (bits * (j % per_word))) & mask;
            const float v = qw_bf16_to_f32_c(sd[r * groups + j / group]) * (float)q
                          + qw_bf16_to_f32_c(bd[r * groups + j / group]);
            out[r * cols + j] = qw_f32_to_bf16_c(v);
        }
    return d;
}

/* A bank of `count` quantised matrices in one 3-D tensor, quantised along
 * the input axis: weight [count, out, in/8], scales/biases [count, out, in/64]. */
static bool qw_bind_qbank(qwasar_engine *e, qw_qlinear *ql, const char *prefix, int32_t count,
                          int32_t in_features, int32_t out_features, char *err, size_t errcap) {
    ql->weight = qw_table_findf(&e->tensors, "%s.weight", prefix);
    ql->scales = qw_table_findf(&e->tensors, "%s.scales", prefix);
    ql->biases = qw_table_findf(&e->tensors, "%s.biases", prefix);
    if (!ql->weight || !ql->scales || !ql->biases) {
        qw_errf(err, errcap, "missing quantised bank %s", prefix);
        return false;
    }
    ql->in_features = in_features;
    ql->out_features = out_features;
    if (!qw_qgroup_from_shapes(ql, prefix, err, errcap)) return false;
    const int32_t words = in_features / 8, groups = in_features / ql->group_size;
    if (ql->weight->ndim != 3 || ql->weight->shape[0] != count
        || ql->weight->shape[1] != out_features || ql->weight->shape[2] != words) {
        qw_errf(err, errcap, "%s.weight is [%lld,%lld,%lld], expected [%d,%d,%d]", prefix,
                (long long)ql->weight->shape[0], (long long)ql->weight->shape[1],
                (long long)ql->weight->shape[2], count, out_features, words);
        return false;
    }
    if (ql->scales->ndim != 3 || ql->scales->shape[2] != groups) {
        qw_errf(err, errcap, "%s.scales has %lld groups, expected %d", prefix,
                (long long)ql->scales->shape[2], groups);
        return false;
    }
    e->weight_bytes_text += ql->weight->nbytes + ql->scales->nbytes + ql->biases->nbytes;
    return true;
}

static const qw_tensor *qw_bind_bf16(qwasar_engine *e, const char *name, int ndim,
                                     int64_t d0, int64_t d1, char *err, size_t errcap) {
    const qw_tensor *t = qw_table_find(&e->tensors, name);
    if (!t) { qw_errf(err, errcap, "missing tensor %s", name); return NULL; }
    if (t->dtype != QW_DT_BF16 || t->ndim != ndim || t->shape[0] != d0
        || (ndim > 1 && t->shape[1] != d1)) {
        qw_errf(err, errcap, "%s is %s [%lld,%lld], expected bf16 [%lld,%lld]", name,
                qw_dtype_name(t->dtype), (long long)t->shape[0], (long long)t->shape[1],
                (long long)d0, (long long)d1);
        return NULL;
    }
    e->weight_bytes_text += t->nbytes;
    return t;
}

static bool qw_bind_hc(qwasar_engine *e, qw_hc *hc, const char *prefix, bool inject,
                       char *err, size_t errcap) {
    const qw_config *c = &e->config;
    const int32_t HH = e->shape.hc_hidden;
    char p[300];
    snprintf(p, sizeof p, "%s.hc_norm.weight", prefix);
    if (!(hc->hc_norm = qw_bind_gain(e, p, HH, err, errcap))) return false;
    /* mlx-lm stores the injection weights as `hc_count` more rows of the
     * mix-down, after its `hc_lowrank` own: one matrix, and no
     * block_inject_weight tensor.  The mix-down then reads the first
     * hc_lowrank rows where they lie, and the injection rows -- 4 of them --
     * are dequantised into the BF16 matrix the injection kernel reads. */
    char q[320];
    snprintf(q, sizeof q, "%s.block_inject_weight.weight", prefix);
    const bool merged = inject && !qw_table_find(&e->tensors, q);
    snprintf(p, sizeof p, "%s.input_mix_weight_down", prefix);
    if (!qw_bind_qlinear_rows(e, &hc->mix_down, p, HH, c->hc_lowrank,
                              c->hc_lowrank + (merged ? c->hc_count : 0), err, errcap)) return false;
    hc->block_inject = NULL;
    if (merged) {
        hc->block_inject = qw_dequant_rows(e, q, hc->mix_down.weight, hc->mix_down.scales,
                                           hc->mix_down.biases, c->hc_lowrank, c->hc_count, HH,
                                           err, errcap);
        if (!hc->block_inject) return false;
    } else if (inject) {
        snprintf(p, sizeof p, "%s.block_inject_weight", prefix);
        if (!(hc->block_inject = qw_bind_small(e, p, c->hc_count, HH, err, errcap))) return false;
    }
    snprintf(p, sizeof p, "%s.input_mix_weight_up", prefix);
    if (!qw_bind_qlinear(e, &hc->mix_up, p, c->hc_lowrank, HH, err, errcap)) return false;
    return true;
}

static bool qw_bind_moe(qwasar_engine *e, qw_moe *m, const char *prefix, char *err, size_t errcap) {
    const qw_config *c = &e->config;
    const int32_t H = c->hidden_size, I = c->moe_intermediate_size, SI = c->shared_expert_intermediate_size;
    char p[300];
    m->n_experts = c->num_experts;
    snprintf(p, sizeof p, "%s.gate", prefix);
    if (!(m->router = qw_bind_small(e, p, c->num_experts, H, err, errcap))) return false;
    m->split = e->mlx_experts;
    if (m->split) {
        snprintf(p, sizeof p, "%s.switch_mlp.gate_proj", prefix);
        if (!qw_bind_qbank(e, &m->gate, p, c->num_experts, H, I, err, errcap)) return false;
        snprintf(p, sizeof p, "%s.switch_mlp.up_proj", prefix);
        if (!qw_bind_qbank(e, &m->up, p, c->num_experts, H, I, err, errcap)) return false;
        snprintf(p, sizeof p, "%s.switch_mlp.down_proj", prefix);
    } else {
        snprintf(p, sizeof p, "%s.experts.gate_up_proj", prefix);
        if (!qw_bind_qbank(e, &m->gate_up, p, c->num_experts, H, 2 * I, err, errcap)) return false;
        snprintf(p, sizeof p, "%s.experts.down_proj", prefix);
    }
    if (!qw_bind_qbank(e, &m->down, p, c->num_experts, I, H, err, errcap)) return false;
    snprintf(p, sizeof p, "%s.shared_expert.gate_proj", prefix);
    if (!qw_bind_qlinear(e, &m->sh_gate, p, H, SI, err, errcap)) return false;
    snprintf(p, sizeof p, "%s.shared_expert.up_proj", prefix);
    if (!qw_bind_qlinear(e, &m->sh_up, p, H, SI, err, errcap)) return false;
    snprintf(p, sizeof p, "%s.shared_expert.down_proj", prefix);
    if (!qw_bind_qlinear(e, &m->sh_down, p, SI, H, err, errcap)) return false;
    snprintf(p, sizeof p, "%s.shared_expert_gate", prefix);
    if (!(m->sh_gate_w = qw_bind_small(e, p, 1, H, err, errcap))) return false;
    return true;
}

/* Sieve-free primality is fine here: sixteen primes near 2e7 by trial
 * division is milliseconds, once, at load. */
static bool qw_is_prime(int64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (int64_t d = 3; d * d <= v; d += 2) if (v % d == 0) return false;
    return true;
}

static bool qw_bind_ple(qwasar_engine *e, qw_ple *P, const char *prefix, char *err, size_t errcap) {
    const qw_config *c = &e->config;
    const int32_t H = c->hidden_size, HH = e->shape.hc_hidden, E = c->ple_embed_dim;
    char p[300];
    P->n_heads = (c->ngram_size - 1) * c->heads_per_ngram;
    if (P->n_heads <= 0 || P->n_heads > QW_MAX_NGRAM_HEADS || E % P->n_heads != 0) {
        qw_errf(err, errcap, "qwen4_exp: bad n-gram head count %d for ple_embed_dim %d", P->n_heads, E);
        return false;
    }
    P->head_dim = E / P->n_heads;

    /* head h's vocabulary is the (h+1)-th prime after base-1; the table is
     * their sum padded to the divisor.  Only one PLE layer exists, so the
     * global head index is the local one. */
    int64_t prime = c->ngram_vocab_size_base - 1;
    P->table_rows = 0;
    for (int32_t h = 0; h < P->n_heads; h++) {
        prime++;
        while (!qw_is_prime(prime)) prime++;
        P->head_size[h] = prime;
        P->head_off[h] = P->table_rows;
        P->table_rows += prime;
    }
    P->table_rows = (P->table_rows + c->ngram_divisor - 1) / c->ngram_divisor * c->ngram_divisor;
    qw_ple_multipliers(P->mult, c->vocab_size, c->ngram_size, 0, c->ngram_seed);

    /* The hash, checked against the checkpoint's own copy of it.  A wrong
     * multiplier or head size would not fail anywhere else: every id would
     * still land in the table, on the wrong rows, and the model would get
     * quietly worse.  Checkpoints that dropped these buffers load unchecked. */
    {
        static const char *const names[3] = { "layer_multipliers", "ngram_heads_vocab_sizes",
                                              "ngram_heads_offsets" };
        const int64_t *mine[3] = { P->mult, P->head_size, P->head_off };
        const int32_t count[3] = { c->ngram_size, P->n_heads, P->n_heads };
        for (int k = 0; k < 3; k++) {
            const qw_tensor *t = qw_table_findf(&e->tensors, "%s.ple_embedding.%s", prefix, names[k]);
            if (!t) continue;
            if (t->dtype != QW_DT_I64 || t->ndim != 1 || t->shape[0] != count[k]) {
                qw_errf(err, errcap, "%s.ple_embedding.%s is not I64 [%d]", prefix, names[k], count[k]);
                return false;
            }
            int64_t v[QW_MAX_NGRAM_HEADS];
            memcpy(v, t->cpu ? t->cpu : qw_tensor_data(t), (size_t)count[k] * sizeof *v);
            for (int32_t i = 0; i < count[k]; i++)
                if (v[i] != mine[k][i]) {
                    qw_errf(err, errcap, "engram hash: %s[%d] is %lld in the checkpoint, "
                            "%lld as derived from config", names[k], i, (long long)v[i],
                            (long long)mine[k][i]);
                    return false;
                }
        }
    }

    /* The table's shards, in order, until the names run out; together they
     * must be exactly the padded row count the hash was sized for. */
    /* Our converter keeps the table BF16 as `shard_N`; mlx-vlm quantises it
     * 4-bit as `shards.N.{weight,scales,biases}`, equal row shards of the
     * padded table.  mlx-lm stores one 4-bit table per head, `N.{weight,
     * scales,biases}`, head N's rows only and no padding: a shard then
     * starts at its head's offset, so the lookup is the same. */
    static const char *const qnames[2] = { "shards.%d", "%d" };
    bool per_head = false;
    P->n_shards = 0;
    P->q_group = 0;
    P->shard_start[0] = 0;
    for (;;) {
        snprintf(p, sizeof p, "%s.ple_embedding.ngram_embedding.shard_%d.weight", prefix, P->n_shards);
        const qw_tensor *t = qw_table_find(&e->tensors, p), *ts = NULL, *tb = NULL;
        for (int k = 0; !t && k < 2; k++) {
            if (P->n_shards > 0 && per_head != (k == 1)) continue;   /* one naming per table */
            char part[32];
            snprintf(part, sizeof part, qnames[k], P->n_shards);
            snprintf(p, sizeof p, "%s.ple_embedding.ngram_embedding.%s.weight", prefix, part);
            t = qw_table_find(&e->tensors, p);
            if (!t) continue;
            ts = qw_table_findf(&e->tensors, "%s.ple_embedding.ngram_embedding.%s.scales", prefix, part);
            tb = qw_table_findf(&e->tensors, "%s.ple_embedding.ngram_embedding.%s.biases", prefix, part);
            per_head = k == 1;
        }
        if (!t) break;
        if (P->n_shards >= QW_MAX_ENGRAM_SHARDS) {
            qw_errf(err, errcap, "qwen4_exp: more than %d engram shards", QW_MAX_ENGRAM_SHARDS);
            return false;
        }
        if (ts || tb) {
            const int64_t groups = ts && ts->ndim == 2 ? ts->shape[1] : 0;
            const int32_t g = groups ? (int32_t)(P->head_dim / groups) : 0;
            if (!ts || !tb || t->dtype != QW_DT_U32 || t->ndim != 2 || t->shape[1] * 8 != P->head_dim
                || g * groups != P->head_dim || g % 8 != 0 || ts->shape[0] != t->shape[0]
                || tb->nbytes != ts->nbytes || (P->q_group && P->q_group != g)) {
                qw_errf(err, errcap, "%s is not a 4-bit table of %d-wide rows", p, P->head_dim);
                return false;
            }
            P->q_group = g;
            P->shard_scales[P->n_shards] = ts;
            P->shard_biases[P->n_shards] = tb;
        } else if (t->dtype != QW_DT_BF16 || t->ndim != 2 || t->shape[1] != P->head_dim
                   || P->q_group) {
            qw_errf(err, errcap, "%s is not bf16 [rows, %d]", p, P->head_dim);
            return false;
        }
        if (!t->cpu) {
            qw_errf(err, errcap, "%s is not host-mapped", p);
            return false;
        }
        P->shard[P->n_shards] = t;
        P->shard_start[P->n_shards + 1] = P->shard_start[P->n_shards] + t->shape[0];
        P->n_shards++;
    }
    if (P->n_shards == 0) {
        qw_errf(err, errcap, "missing engram table %s.ple_embedding.ngram_embedding.shard_0.weight", prefix);
        return false;
    }
    if (per_head) {
        /* Each table is one head's vocabulary, a prime derived from the
         * config: a table of another size is a different hash. */
        if (P->n_shards != P->n_heads) {
            qw_errf(err, errcap, "engram table has %d per-head tables, expected %d",
                    P->n_shards, P->n_heads);
            return false;
        }
        for (int32_t h = 0; h < P->n_heads; h++)
            if (P->shard[h]->shape[0] != P->head_size[h]) {
                qw_errf(err, errcap, "engram head %d has %lld rows, %lld as derived from config",
                        h, (long long)P->shard[h]->shape[0], (long long)P->head_size[h]);
                return false;
            }
    } else if (P->shard_start[P->n_shards] != P->table_rows) {
        qw_errf(err, errcap, "engram table has %lld rows across %d shards, expected %lld",
                (long long)P->shard_start[P->n_shards], P->n_shards, (long long)P->table_rows);
        return false;
    }
    snprintf(p, sizeof p, "%s.key_proj", prefix);
    if (!qw_bind_qlinear(e, &P->key_proj, p, E, HH, err, errcap)) return false;
    snprintf(p, sizeof p, "%s.value_proj", prefix);
    if (!qw_bind_qlinear(e, &P->value_proj, p, E, H, err, errcap)) return false;
    snprintf(p, sizeof p, "%s.norm_key.weight", prefix);
    if (!(P->norm_key = qw_bind_gain(e, p, HH, err, errcap))) return false;
    snprintf(p, sizeof p, "%s.norm_query.weight", prefix);
    if (!(P->norm_query = qw_bind_gain(e, p, HH, err, errcap))) return false;
    snprintf(p, sizeof p, "%s.norm_conv.weight", prefix);
    if (!(P->norm_conv = qw_bind_gain(e, p, HH, err, errcap))) return false;
    snprintf(p, sizeof p, "%s.conv1d.weight", prefix);
    P->conv1d = qw_table_find(&e->tensors, p);
    if (!P->conv1d || P->conv1d->ndim != 3 || P->conv1d->shape[0] != HH
        || P->conv1d->shape[1] != c->ple_conv_kernel_size || P->conv1d->shape[2] != 1) {
        qw_errf(err, errcap, "%s is missing or not [%d,%d,1]", p, HH, c->ple_conv_kernel_size);
        return false;
    }
    e->weight_bytes_text += P->conv1d->nbytes;
    return true;
}

static bool qw_bind_weights_qwen4(qwasar_engine *e, char *err, size_t errcap) {
    const qw_config *c = &e->config;
    const qw_shape  *s = &e->shape;
    char p[300];

    e->mlx_experts = qw_table_find(&e->tensors,
                                   "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight") != NULL;
    /* Which convention the (1+w) gains follow is read from the gains
     * themselves -- the check MLX's own build notes describe.  Stored centred
     * at zero (the released weights; MLX builds since mlx-vlm #2032) they
     * average near +0.2; with the +1 folded in (our converter; earlier MLX
     * builds) near +1.2.  A hyper-connection gain is 4 x hidden values and
     * every layer has two, so the first is a fair sample. */
    {
        const qw_tensor *g = qw_table_find(&e->tensors,
                                           "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight");
        if (!g || g->dtype != QW_DT_BF16 || g->ndim != 1) {
            qw_errf(err, errcap, "missing layer 0 hyper-connection norm");
            return false;
        }
        const uint16_t *v = qw_tensor_data(g);
        double sum = 0.0;
        for (int64_t i = 0; i < g->shape[0]; i++) sum += qw_bf16_to_f32_c(v[i]);
        e->norm_add_one = sum / (double)g->shape[0] < 0.5;
    }

    if (!qw_bind_qlinear(e, &e->embed_tokens, "language_model.model.embed_tokens",
                         c->hidden_size, c->vocab_size, err, errcap)) return false;
    if (!qw_bind_qlinear(e, &e->lm_head, "language_model.lm_head",
                         c->hidden_size, c->vocab_size, err, errcap)) return false;
    if (!qw_bind_hc(e, &e->final_hc, "language_model.model.hyper_connection_mixer", false, err, errcap))
        return false;
    e->final_norm = NULL;   /* there is none; the mixer feeds lm_head */

    for (int i = 0; i < c->num_hidden_layers; i++) {
        qw_layer *L = &e->layers[i];
        memset(L, 0, sizeof *L);
        L->is_linear_attn = qw_layer_is_linear(c, i);

        snprintf(p, sizeof p, "language_model.model.layers.%d.attn_hyper_connection", i);
        if (!qw_bind_hc(e, &L->attn_hc, p, true, err, errcap)) return false;
        snprintf(p, sizeof p, "language_model.model.layers.%d.mlp_hyper_connection", i);
        if (!qw_bind_hc(e, &L->mlp_hc, p, true, err, errcap)) return false;

        if (L->is_linear_attn) {
            snprintf(p, sizeof p, "language_model.model.layers.%d.linear_attn.in_proj_qkv", i);
            if (!qw_bind_qlinear(e, &L->in_proj_qkv, p, c->hidden_size, s->conv_dim, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.linear_attn.in_proj_z", i);
            if (!qw_bind_qlinear(e, &L->in_proj_z, p, c->hidden_size, s->value_dim, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.linear_attn.in_proj_b", i);
            if (!qw_bind_qlinear(e, &L->in_proj_b, p, c->hidden_size, c->linear_num_value_heads, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.linear_attn.in_proj_a", i);
            if (!qw_bind_qlinear(e, &L->in_proj_a, p, c->hidden_size, c->linear_num_value_heads, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.linear_attn.out_proj", i);
            if (!qw_bind_qlinear(e, &L->out_proj, p, s->value_dim, c->hidden_size, err, errcap)) return false;
            L->conv1d  = qw_table_findf(&e->tensors, "language_model.model.layers.%d.linear_attn.conv1d.weight", i);
            L->A_log   = qw_bind_gdn_scalar(e, "language_model.model.layers.%d.linear_attn.A_log", i,
                                            c->linear_num_value_heads, err, errcap);
            L->dt_bias = qw_bind_gdn_scalar(e, "language_model.model.layers.%d.linear_attn.dt_bias", i,
                                            c->linear_num_value_heads, err, errcap);
            L->gdn_norm = qw_bind_norm(e, "language_model.model.layers.%d.linear_attn.norm.weight", i,
                                       c->linear_value_head_dim, err, errcap);
            if (!L->conv1d || !L->A_log || !L->dt_bias || !L->gdn_norm) {
                qw_errf(err, errcap, "layer %d: missing gated-delta tensors", i);
                return false;
            }
            if (L->conv1d->ndim != 3 || L->conv1d->shape[0] != s->conv_dim
                || L->conv1d->shape[1] != c->linear_conv_kernel_dim || L->conv1d->shape[2] != 1) {
                qw_errf(err, errcap, "layer %d: conv1d.weight is not [%d,%d,1]", i,
                        s->conv_dim, c->linear_conv_kernel_dim);
                return false;
            }
            e->weight_bytes_text += L->conv1d->nbytes + L->A_log->nbytes + L->dt_bias->nbytes;
        } else {
            snprintf(p, sizeof p, "language_model.model.layers.%d.self_attn.q_proj", i);
            if (!qw_bind_qlinear(e, &L->q_proj, p, c->hidden_size, s->q_proj_out, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.self_attn.k_proj", i);
            if (!qw_bind_qlinear(e, &L->k_proj, p, c->hidden_size, s->kv_dim, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.self_attn.v_proj", i);
            if (!qw_bind_qlinear(e, &L->v_proj, p, c->hidden_size, s->kv_dim, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.self_attn.o_proj", i);
            if (!qw_bind_qlinear(e, &L->o_proj, p, s->q_dim, c->hidden_size, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.self_attn.q_norm.weight", i);
            L->q_norm = qw_bind_gain(e, p, c->head_dim, err, errcap);
            snprintf(p, sizeof p, "language_model.model.layers.%d.self_attn.k_norm.weight", i);
            if (L->q_norm) L->k_norm = qw_bind_gain(e, p, c->head_dim, err, errcap);
            if (!L->q_norm || !L->k_norm) return false;

            const int32_t idim = c->indexer_head_dim;
            snprintf(p, sizeof p, "language_model.model.layers.%d.self_attn.indexer.index_qk_proj", i);
            if (!qw_bind_qlinear(e, &L->indexer.qk_proj, p, c->hidden_size,
                                 (c->indexer_n_heads + c->indexer_kv_heads) * idim, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.self_attn.indexer.q_layernorm.weight", i);
            L->indexer.q_norm = qw_bind_gain(e, p, idim, err, errcap);
            snprintf(p, sizeof p, "language_model.model.layers.%d.self_attn.indexer.k_layernorm.weight", i);
            if (L->indexer.q_norm) L->indexer.k_norm = qw_bind_gain(e, p, idim, err, errcap);
            if (!L->indexer.q_norm || !L->indexer.k_norm) return false;
        }

        snprintf(p, sizeof p, "language_model.model.layers.%d.mlp", i);
        if (!qw_bind_moe(e, &L->moe, p, err, errcap)) return false;

        if (i == c->ple_layer) {
            snprintf(p, sizeof p, "language_model.model.layers.%d.ple", i);
            if (!qw_bind_ple(e, &e->ple, p, err, errcap)) return false;
            L->ple = &e->ple;
        }
    }

    for (uint32_t i = 0; i < e->tensors.count; i++)
        if (!strncmp(e->tensors.v[i].name, "vision_tower.", 13))
            e->weight_bytes_vision += e->tensors.v[i].nbytes;
    e->weight_bytes = e->weight_bytes_text + e->weight_bytes_vision;
    return true;   /* the vision tower is not bound for this family yet */
}

static bool qw_bind_weights(qwasar_engine *e, char *err, size_t errcap) {
    const qw_config *c = &e->config;
    const qw_shape  *s = &e->shape;
    if (c->family == QW_FAMILY_QWEN4_EXP) return qw_bind_weights_qwen4(e, err, errcap);

    if (!qw_bind_qlinear(e, &e->embed_tokens, "language_model.model.embed_tokens",
                         c->hidden_size, c->vocab_size, err, errcap)) return false;
    if (!c->tie_word_embeddings
        && !qw_bind_qlinear(e, &e->lm_head, "language_model.lm_head",
                            c->hidden_size, c->vocab_size, err, errcap)) return false;
    if (c->tie_word_embeddings) e->lm_head = e->embed_tokens;

    e->final_norm = qw_table_find(&e->tensors, "language_model.model.norm.weight");
    if (!e->final_norm) { qw_errf(err, errcap, "missing language_model.model.norm.weight"); return false; }
    e->weight_bytes_text += e->final_norm->nbytes;

    char p[256];
    for (int i = 0; i < c->num_hidden_layers; i++) {
        qw_layer *L = &e->layers[i];
        memset(L, 0, sizeof *L);
        L->is_linear_attn = qw_layer_is_linear(c, i);

        L->input_layernorm = qw_bind_norm(e,
            "language_model.model.layers.%d.input_layernorm.weight", i,
            c->hidden_size, err, errcap);
        if (!L->input_layernorm) return false;
        L->post_attention_layernorm = qw_bind_norm(e,
            "language_model.model.layers.%d.post_attention_layernorm.weight", i,
            c->hidden_size, err, errcap);
        if (!L->post_attention_layernorm) return false;

        if (L->is_linear_attn) {
            snprintf(p, sizeof p, "language_model.model.layers.%d.linear_attn.in_proj_qkv", i);
            if (!qw_bind_qlinear(e, &L->in_proj_qkv, p, c->hidden_size, s->conv_dim, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.linear_attn.in_proj_z", i);
            if (!qw_bind_qlinear(e, &L->in_proj_z, p, c->hidden_size, s->value_dim, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.linear_attn.in_proj_b", i);
            if (!qw_bind_qlinear(e, &L->in_proj_b, p, c->hidden_size, c->linear_num_value_heads, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.linear_attn.in_proj_a", i);
            if (!qw_bind_qlinear(e, &L->in_proj_a, p, c->hidden_size, c->linear_num_value_heads, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.linear_attn.out_proj", i);
            if (!qw_bind_qlinear(e, &L->out_proj, p, s->value_dim, c->hidden_size, err, errcap)) return false;

            L->conv1d  = qw_table_findf(&e->tensors, "language_model.model.layers.%d.linear_attn.conv1d.weight", i);
            L->A_log   = qw_bind_gdn_scalar(e, "language_model.model.layers.%d.linear_attn.A_log", i,
                                            c->linear_num_value_heads, err, errcap);
            L->dt_bias = qw_bind_gdn_scalar(e, "language_model.model.layers.%d.linear_attn.dt_bias", i,
                                            c->linear_num_value_heads, err, errcap);
            L->gdn_norm = qw_bind_norm(e,
                "language_model.model.layers.%d.linear_attn.norm.weight", i,
                c->linear_value_head_dim, err, errcap);
            if (!L->conv1d || !L->A_log || !L->dt_bias || !L->gdn_norm) {
                qw_errf(err, errcap, "layer %d: missing gated-delta tensors", i);
                return false;
            }
            /* [conv_dim, K, 1]: MLX stores the depthwise taps transposed, tap 0
             * oldest.  A [conv_dim, 1, K] here would mean an unsanitised
             * checkpoint and a silently wrong convolution. */
            if (L->conv1d->ndim != 3 || L->conv1d->shape[0] != s->conv_dim
                || L->conv1d->shape[1] != c->linear_conv_kernel_dim
                || L->conv1d->shape[2] != 1) {
                qw_errf(err, errcap,
                        "layer %d: conv1d.weight is [%lld,%lld,%lld], expected [%d,%d,1]", i,
                        (long long)L->conv1d->shape[0], (long long)L->conv1d->shape[1],
                        (long long)L->conv1d->shape[2], s->conv_dim, c->linear_conv_kernel_dim);
                return false;
            }
            e->weight_bytes_text += L->conv1d->nbytes + L->A_log->nbytes + L->dt_bias->nbytes;
        } else {
            snprintf(p, sizeof p, "language_model.model.layers.%d.self_attn.q_proj", i);
            if (!qw_bind_qlinear(e, &L->q_proj, p, c->hidden_size, s->q_proj_out, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.self_attn.k_proj", i);
            if (!qw_bind_qlinear(e, &L->k_proj, p, c->hidden_size, s->kv_dim, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.self_attn.v_proj", i);
            if (!qw_bind_qlinear(e, &L->v_proj, p, c->hidden_size, s->kv_dim, err, errcap)) return false;
            snprintf(p, sizeof p, "language_model.model.layers.%d.self_attn.o_proj", i);
            if (!qw_bind_qlinear(e, &L->o_proj, p, s->q_dim, c->hidden_size, err, errcap)) return false;

            L->q_norm = qw_bind_norm(e, "language_model.model.layers.%d.self_attn.q_norm.weight",
                                     i, c->head_dim, err, errcap);
            if (!L->q_norm) return false;
            L->k_norm = qw_bind_norm(e, "language_model.model.layers.%d.self_attn.k_norm.weight",
                                     i, c->head_dim, err, errcap);
            if (!L->k_norm) return false;
        }

        snprintf(p, sizeof p, "language_model.model.layers.%d.mlp.gate_proj", i);
        if (!qw_bind_qlinear(e, &L->gate_proj, p, c->hidden_size, c->intermediate_size, err, errcap)) return false;
        snprintf(p, sizeof p, "language_model.model.layers.%d.mlp.up_proj", i);
        if (!qw_bind_qlinear(e, &L->up_proj, p, c->hidden_size, c->intermediate_size, err, errcap)) return false;
        snprintf(p, sizeof p, "language_model.model.layers.%d.mlp.down_proj", i);
        if (!qw_bind_qlinear(e, &L->down_proj, p, c->intermediate_size, c->hidden_size, err, errcap)) return false;
    }

    /* The vision tower is unquantised and is not bound until Milestone 3; count
     * its bytes so --info reports the true resident footprint. */
    for (uint32_t i = 0; i < e->tensors.count; i++)
        if (!strncmp(e->tensors.v[i].name, "vision_tower.", 13))
            e->weight_bytes_vision += e->tensors.v[i].nbytes;

    e->weight_bytes = e->weight_bytes_text + e->weight_bytes_vision;
    return qw_bind_vision(e, err, errcap);
}

/* ---- finding the model ----------------------------------------------------
 *
 * download_model.sh leaves a `qwasar-model` symlink beside the binaries, which
 * is what makes `./qwasar -p "Hello"` work with no arguments.  Two places are
 * searched because the two obvious ways to run this disagree about which one is
 * right: from a checkout the working directory is the project, but a binary
 * copied onto a PATH is run from anywhere, and only its own directory still
 * points at the download. */

#define QW_MODEL_LINK "qwasar-model"

static bool qw_is_model_dir(const char *dir) {
    char probe[1200];
    struct stat st;
    snprintf(probe, sizeof probe, "%s/config.json", dir);
    return stat(probe, &st) == 0 && S_ISREG(st.st_mode);
}

const char *qwasar_default_model_path(void) {
    static char buf[1200];

    /* An explicit setting is returned whether or not it exists.  The user said
     * where the model is; a failure should name their path rather than quietly
     * fall through and complain about a default they never mentioned. */
    const char *env = getenv("QWASAR_MODEL");
    if (env && *env) {
        snprintf(buf, sizeof buf, "%s", env);
        return buf;
    }

    if (qw_is_model_dir(QW_MODEL_LINK)) {
        snprintf(buf, sizeof buf, "%s", QW_MODEL_LINK);
        return buf;
    }

    char exe[1024];
    uint32_t cap = sizeof exe;
    if (_NSGetExecutablePath(exe, &cap) == 0) {
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            snprintf(buf, sizeof buf, "%s/%s", exe, QW_MODEL_LINK);
            if (qw_is_model_dir(buf)) return buf;
        }
    }
    return NULL;
}

/* ---- lifecycle ------------------------------------------------------------ */

qwasar_engine *qwasar_engine_load(const qwasar_options *opts, char *err, size_t errcap) {
    if (!opts || !opts->model_path) {
        qw_errf(err, errcap, "no model path given");
        return NULL;
    }
    if (!qw_gpu_init(err, errcap)) return NULL;

    qwasar_engine *e = calloc(1, sizeof *e);
    if (!e) { qw_errf(err, errcap, "out of memory"); return NULL; }
    e->opts = *opts;
    snprintf(e->model_path, sizeof e->model_path, "%s", opts->model_path);

    if (!qw_load_config(e, err, errcap))   goto fail;

    /* Context length is the caller's choice, bounded by the model's window --
     * what it was trained for, or YaRN's extension of it.  The 27B's full
     * 262144 is a 16 GB KV cache, so the default is deliberately far lower. */
    e->context_size = opts->context_size > 0 ? opts->context_size : 32768;
    if (e->context_size > e->config.max_position_embeddings)
        e->context_size = e->config.max_position_embeddings;
    /* The host cache mode (qwasar_flash_graph.c).  The GPU buffer must hold
     * the largest selection of one query: indexer_budget positions and one
     * more block.  A buffer as large as the context has no use: the cache
     * then stays on the GPU. */
    if (opts->kv_host_tokens > 0) {
        if (e->config.family != QW_FAMILY_QWEN4_EXP) {
            qw_errf(err, errcap, "the host cache mode needs a Qwen4-family model");
            goto fail;
        }
        const int32_t least = e->config.indexer_budget + e->config.indexer_compress_ratio;
        e->kv_host_tokens = opts->kv_host_tokens > least ? opts->kv_host_tokens : least;
        if (e->kv_host_tokens >= e->context_size) e->kv_host_tokens = 0;
    }
    /* Flash-Next prefers long chunks: a chunk reads close to every expert's
     * weights once per layer whatever its length, so more tokens per chunk is
     * fewer reads per token -- measured on the M5 Max at 1.6K tokens, 325 t/s
     * at 256, 379 at 512, 427 at 1024.  Scratch grows with it, a few hundred
     * MB at 1024.  The 27B's dense prefill has no such term. */
    e->prefill_chunk = opts->prefill_chunk > 0 ? opts->prefill_chunk
                     : e->config.family == QW_FAMILY_QWEN4_EXP ? 1024 : 256;

    if (!qw_load_shards(e, err, errcap))   goto fail;
    if (!qw_table_index(&e->tensors))      { qw_errf(err, errcap, "out of memory"); goto fail; }
    if (!qw_bind_weights(e, err, errcap))  goto fail;
    if (opts->mtp_path && *opts->mtp_path && e->config.family == QW_FAMILY_QWEN4_EXP) {
        qw_errf(err, errcap, "the MTP draft head is not implemented for qwen4_exp yet "
                             "(PLAN-flash-next.md, Phase 7)");
        goto fail;
    }
    if (opts->mtp_path && *opts->mtp_path
        && !qw_load_mtp(e, opts->mtp_path, err, errcap)) goto fail;

    /* Every weight buffer -- shards, repacked copies, what the loader made --
     * held resident while the model is loaded (qw_residency_new). */
    {
        qw_buf bufs[QW_MAX_SHARDS + 1];
        int32_t n = 0;
        for (int i = 0; i < e->n_shards; i++) if (e->shards[i].buf) bufs[n++] = e->shards[i].buf;
        if (e->mtp.q4) bufs[n++] = e->mtp.q4;
        qw_buf *all = malloc(((size_t)n + (size_t)e->n_derived) * sizeof *all);
        if (all) {
            memcpy(all, bufs, (size_t)n * sizeof *all);
            memcpy(all + n, e->derived_bufs, (size_t)e->n_derived * sizeof *all);
            e->residency = qw_residency_new(all, n + e->n_derived);
            free(all);
        }
    }
    return e;

fail:
    qwasar_engine_free(e);
    return NULL;
}

void qwasar_engine_free(qwasar_engine *e) {
    if (!e) return;
    qw_residency_free(e->residency);
    for (int32_t i = 0; i < e->n_derived; i++) {
        qw_buf_free(e->derived_bufs[i]);
        free(e->derived[i]);
    }
    free(e->derived);
    free(e->derived_bufs);
    for (int i = 0; i < e->n_shards; i++) {
        if (e->shards[i].buf)  qw_buf_free(e->shards[i].buf);
        if (e->shards[i].addr) munmap(e->shards[i].addr, e->shards[i].len);
    }
    qw_table_free(&e->tensors);
    qw_arena_free(&e->names);
    free(e);
}

/* ---- internal accessors ---------------------------------------------------
 *
 * The graph code and the tests need to see inside the engine; qwasar.h's
 * consumers do not.  These are declared in qwasar_model.h. */

const qw_config *qwasar_engine_config(const qwasar_engine *e) { return &e->config; }
const qw_qlinear *qwasar_engine_embed(const qwasar_engine *e) { return &e->embed_tokens; }
const qw_qlinear *qwasar_engine_head (const qwasar_engine *e) { return &e->lm_head; }
const qw_tensor  *qwasar_engine_final_norm(const qwasar_engine *e) { return e->final_norm; }
const qw_hc      *qwasar_engine_final_hc(const qwasar_engine *e) { return &e->final_hc; }
const qw_mtp     *qwasar_engine_mtp(const qwasar_engine *e) { return &e->mtp; }
const qw_vision  *qwasar_engine_vision(const qwasar_engine *e) { return &e->vision; }
int32_t qwasar_engine_context_size (const qwasar_engine *e) { return e->context_size; }
int32_t qwasar_engine_prefill_chunk(const qwasar_engine *e) { return e->prefill_chunk; }
int32_t qwasar_engine_kv_host_tokens(const qwasar_engine *e) { return e->kv_host_tokens; }

int32_t qwasar_vocab_size(const qwasar_engine *e) { return e->config.vocab_size; }

/* "Small" is narrower than the 27B's 5120: Qwen3.5's 9B, 4B, 2B and 0.8B.
 * The Qwen4 MoE (35B-A3B) is small in the way that matters here too -- 3B
 * active parameters -- and its model card recommends the same 1.5: without a
 * penalty it loops in long reasoning.  The wider models (27B, Flash-Next) get
 * 0, and their sampling is as it was. */
float qwasar_default_presence_penalty(const qwasar_engine *e) {
    if (e->config.qwen4_moe) return 1.5f;
    return e->config.family == QW_FAMILY_QWEN3_5 && e->config.hidden_size < 5120 ? 1.5f : 0.0f;
}
int32_t qwasar_n_layers  (const qwasar_engine *e) { return e->config.num_hidden_layers; }
/* The small Qwen3.5 dense models share the 27B's model_type and are told
 * apart by width; anything at the 27B's width (Qwen3.5 and 3.6's 27B too)
 * reports as the 27B. */
static const struct { int32_t hidden; const char *id, *name; } qw_small_models[] = {
    { 4096, "qwen3.5-9b",   "Qwen3.5 9B"   },
    { 2560, "qwen3.5-4b",   "Qwen3.5 4B"   },
    { 2048, "qwen3.5-2b",   "Qwen3.5 2B"   },
    { 1024, "qwen3.5-0.8b", "Qwen3.5 0.8B" },
};

static int qw_small_model(const qwasar_engine *e) {
    if (e->config.family != QW_FAMILY_QWEN3_5) return -1;
    for (int i = 0; i < (int)(sizeof qw_small_models / sizeof qw_small_models[0]); i++)
        if (qw_small_models[i].hidden == e->config.hidden_size) return i;
    return -1;
}

/* qwen4_moe at Qwen4 35B-A3B's width is that model; any other width is a
 * Qwen4 model the engine has no name for. */
static bool qw_is_35b_a3b(const qwasar_engine *e) {
    return e->config.qwen4_moe && e->config.hidden_size == 2048 && e->config.num_hidden_layers == 40;
}

const char *qwasar_model_id(const qwasar_engine *e) {
    if (e->config.qwen4_moe) return qw_is_35b_a3b(e) ? "qwen4-35b-a3b" : "qwen4-moe";
    if (e->config.family == QW_FAMILY_QWEN4_EXP) return "qwen3.8-flash-next";
    const int s = qw_small_model(e);
    return s >= 0 ? qw_small_models[s].id : "qwen3.8-27b";
}
const char *qwasar_model_name(const qwasar_engine *e) {
    if (e->config.qwen4_moe) return qw_is_35b_a3b(e) ? "Qwen4 35B-A3B" : "Qwen4 MoE";
    if (e->config.family == QW_FAMILY_QWEN4_EXP) return "Qwen3.8 Flash-Next";
    const int s = qw_small_model(e);
    return s >= 0 ? qw_small_models[s].name : "Qwen3.8 27B";
}

bool qwasar_is_eos(const qwasar_engine *e, int32_t token) {
    for (int32_t i = 0; i < e->config.n_eos; i++)
        if (e->config.eos_token_ids[i] == token) return true;
    return false;
}

const qw_shape  *qwasar_engine_shape (const qwasar_engine *e) { return &e->shape;  }

const qw_layer *qwasar_engine_layer(const qwasar_engine *e, int index) {
    if (index < 0 || index >= e->config.num_hidden_layers) return NULL;
    return &e->layers[index];
}

const qw_tensor *qwasar_engine_tensor(const qwasar_engine *e, const char *name) {
    return qw_table_find(&e->tensors, name);
}

const void *qw_tensor_data(const qw_tensor *t) {
    if (!t) return NULL;
    if (!t->buf) return t->cpu;               /* host-only shard */
    const char *base = qw_buf_contents(t->buf);
    return base ? base + t->offset : NULL;
}

qw_ref qw_tensor_ref(const qw_tensor *t) {
    qw_ref r = { t ? t->buf : NULL, t ? t->offset : 0 };
    return r;
}

/* ---- info ----------------------------------------------------------------- */

static double qw_gb(size_t bytes) { return (double)bytes / (1024.0 * 1024.0 * 1024.0); }

void qwasar_engine_print_info(const qwasar_engine *e, FILE *out) {
    const qw_config *c = &e->config;
    const qw_shape  *s = &e->shape;

    fprintf(out, "model      %s\n", e->model_path);
    fprintf(out, "device     %s  (working set %.1f GB, max buffer %.1f GB)\n",
            qw_gpu_name(), qw_gb(qw_gpu_working_set_limit()), qw_gb(qw_gpu_max_buffer_length()));
    fprintf(out, "shards     %d, %u tensors  (%.2f GB mapped, %.2f GB copied for alignment)\n",
            e->n_shards, e->tensors.count, qw_gb(e->bytes_mapped), qw_gb(e->bytes_copied));
    fprintf(out, "\n");

    fprintf(out, "text       hidden %d  layers %d  vocab %d  ffn %d  eps %.0e\n",
            c->hidden_size, c->num_hidden_layers, c->vocab_size,
            c->intermediate_size, (double)c->rms_norm_eps);
    fprintf(out, "schedule   %s attention every %d layers -> %d %s, %d gated-delta\n",
            c->family == QW_FAMILY_QWEN4_EXP ? "sparse" : "full",
            c->full_attention_interval, s->n_full_attn_layers,
            c->family == QW_FAMILY_QWEN4_EXP ? "sparse" : "full", s->n_linear_attn_layers);
    fprintf(out, "attention  %d q heads x %d dim, %d kv heads (gqa %d), output gate %s\n",
            c->num_attention_heads, c->head_dim, c->num_key_value_heads,
            s->gqa_factor, c->attn_output_gate ? "on" : "off");
    fprintf(out, "rope       theta %.0f  partial %.2f -> rotate %d of %d dims  "
                 "mrope %s [%d,%d,%d]\n",
            (double)c->rope_theta, (double)c->partial_rotary_factor,
            c->rotary_dim, c->head_dim,
            c->mrope_interleaved ? "interleaved" : "chunked",
            c->mrope_section[0], c->mrope_section[1], c->mrope_section[2]);
    if (c->rope_yarn)
        fprintf(out, "yarn       factor %.2f over %d trained -> window %d, mscale %.4f\n",
                (double)c->rope_yarn_factor, c->rope_yarn_original,
                c->max_position_embeddings, (double)c->rope_mscale);
    fprintf(out, "delta-net  %d v heads x %d, %d k heads x %d (gqa %d), conv k=%d over %d ch\n",
            c->linear_num_value_heads, c->linear_value_head_dim,
            c->linear_num_key_heads, c->linear_key_head_dim,
            s->gdn_gqa_factor, c->linear_conv_kernel_dim, s->conv_dim);
    fprintf(out, "quant      MLX affine %d-bit, group %d\n",
            c->quant_bits, c->quant_group_size);

    if (c->family == QW_FAMILY_QWEN4_EXP) {
        const qw_ple *P = &e->ple;
        fprintf(out, "residual   %d streams x %d = %d wide, mixers through rank %d\n",
                c->hc_count, c->hidden_size, s->hc_hidden, c->hc_lowrank);
        fprintf(out, "moe        %d experts x %d wide, top %d%s, shared expert %d wide\n",
                c->num_experts, c->moe_intermediate_size, c->num_experts_per_tok,
                c->norm_topk_prob ? " renormalised" : "",
                c->shared_expert_intermediate_size);
        fprintf(out, "qsa        indexer %d heads x %d, budget %d tokens in blocks of %d\n",
                c->indexer_n_heads, c->indexer_head_dim, c->indexer_budget,
                c->indexer_compress_ratio);
        if (c->ple_layer >= 0) {
            size_t tbytes = 0;
            for (int32_t i = 0; i < P->n_shards; i++)
                tbytes += P->shard[i]->nbytes
                        + (P->q_group ? P->shard_scales[i]->nbytes + P->shard_biases[i]->nbytes : 0);
            char q[32] = "bf16";
            if (P->q_group) snprintf(q, sizeof q, "4-bit, group %d", P->q_group);
            fprintf(out, "engram     layer %d: %d heads x %d, %lld rows in %d host shard%s "
                         "(%s, %.2f GB, not on the device)\n",
                    c->ple_layer, P->n_heads, P->head_dim, (long long)P->table_rows,
                    P->n_shards, P->n_shards == 1 ? "" : "s", q, qw_gb(tbytes));
        }
    }

    if (c->has_vision)
        fprintf(out, "vision     %d blocks x %d, %d heads, patch %d (t%d), merge %d -> %d\n",
                c->vis_depth, c->vis_hidden_size, c->vis_num_heads, c->vis_patch_size,
                c->vis_temporal_patch_size, c->vis_spatial_merge_size, c->vis_out_hidden_size);

    fprintf(out, "\n");
    if (e->mtp.present)
        fprintf(out, "mtp head   1 full-attention layer, %.0f MB bf16 quantised to "
                     "%.0f MB 4-bit\n",
                qw_gb(e->weight_bytes_mtp) * 1024.0,
                qw_gb(e->weight_bytes_mtp_q4) * 1024.0);

    fprintf(out, "weights    %.2f GB text + %.2f GB vision",
            qw_gb(e->weight_bytes_text), qw_gb(e->weight_bytes_vision));
    if (e->mtp.present) fprintf(out, " + %.2f GB mtp", qw_gb(e->weight_bytes_mtp_q4));
    fprintf(out, " = %.2f GB\n", qw_gb(e->weight_bytes));

    /* Per-token cache cost.  The hybrid schedule is what makes long context
     * affordable: only the full-attention layers grow with position, and the
     * recurrent state is constant no matter how long the conversation runs. */
    size_t kv_per_token = (size_t)s->n_full_attn_layers * 2 * (size_t)s->kv_dim * sizeof(uint16_t);
    size_t ssm_state = (size_t)s->n_linear_attn_layers *
        ((size_t)c->linear_num_value_heads * c->linear_value_head_dim * c->linear_key_head_dim * 4
         + (size_t)(c->linear_conv_kernel_dim - 1) * s->conv_dim * 2);
    fprintf(out, "kv cache   %.0f KB/token (%.2f GB at 32K)\n",
            kv_per_token / 1024.0, qw_gb(kv_per_token * 32768));
    fprintf(out, "ssm state  %.0f MB, constant in context length\n",
            ssm_state / (1024.0 * 1024.0));

    fprintf(out, "\n");
    fprintf(out, "eos        ");
    for (int i = 0; i < c->n_eos; i++) fprintf(out, "%s%d", i ? ", " : "", c->eos_token_ids[i]);
    fprintf(out, "\n");
}
