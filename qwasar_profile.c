/* qwasar_profile -- context per session and the live-session budget, from the
 * model and the machine.
 *
 * Crucible's MemoryProfile.derive (PLAN.md 2.3), ported: the server is the
 * one process that knows how many sessions exist, so it is the one to size
 * them.  Reads config.json and the safetensors headers -- the same bytes the
 * engine's own memory check reads -- and touches no weights. */

#include "qwasar_sessions.h"
#include "qwasar_gpu.h"

#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

/* Bytes of a shard the GPU will hold: every tensor but the host-only ones --
 * a file whose metadata places it on the cpu, and any tensor of the engram
 * table (`.ngram_embedding.`), which MLX's build mixes into model files. */
static bool shard_device_bytes(const char *path, uint64_t *bytes) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    uint64_t header_len = 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || pread(fd, &header_len, 8, 0) != 8
        || header_len == 0 || header_len > (uint64_t)st.st_size - 8 || header_len > (512u << 20)) {
        close(fd);
        return false;
    }
    char *header = malloc(header_len + 1);
    if (!header || (uint64_t)pread(fd, header, header_len, 8) != header_len) {
        free(header); close(fd);
        return false;
    }
    close(fd);
    qj_doc doc;
    const bool ok = qj_parse(&doc, header, header_len);
    free(header);
    if (!ok) { qj_free(&doc); return false; }
    const qj_node *meta = qj_get(&doc, qj_root(&doc), "__metadata__");
    char placement[16] = "";
    if (meta) qj_str_copy(&doc, meta, "placement", placement, sizeof placement);
    if (!strcmp(placement, "cpu")) { qj_free(&doc); return true; }
    static const char mark[] = ".ngram_embedding.";
    for (const qj_node *m = qj_first(&doc, qj_root(&doc)); m; m = qj_next(&doc, m)) {
        if (m->type != QJ_OBJECT) continue;
        bool host = false;
        for (uint32_t i = 0; i + sizeof mark - 1 <= m->key_len; i++)
            if (!memcmp(doc.text + m->key_off + i, mark, sizeof mark - 1)) { host = true; break; }
        if (host) continue;
        const qj_node *offs = qj_get(&doc, m, "data_offsets");
        const qj_node *o0 = offs ? qj_idx(&doc, offs, 0) : NULL, *o1 = offs ? qj_idx(&doc, offs, 1) : NULL;
        if (o0 && o1 && o1->u.num > o0->u.num) *bytes += (uint64_t)(o1->u.num - o0->u.num);
    }
    qj_free(&doc);
    return true;
}

static bool resident_bytes(const char *dir, uint64_t *out) {
    DIR *d = opendir(dir);
    if (!d) return false;
    uint64_t total = 0;
    int shards = 0;
    bool ok = true;
    struct dirent *ent;
    while (ok && (ent = readdir(d))) {
        const size_t n = strlen(ent->d_name);
        if (n < 12 || strcmp(ent->d_name + n - 12, ".safetensors")) continue;
        char path[1400];
        snprintf(path, sizeof path, "%s/%s", dir, ent->d_name);
        ok = shard_device_bytes(path, &total);
        shards++;
    }
    closedir(d);
    if (!ok || shards == 0) return false;
    *out = total;
    return true;
}

/* Context stepped down to a multiple of 8192 -- a tidy number to show a
 * user -- and never past the model's window. */
static int32_t context_fitting(double budget, int sessions, uint64_t fixed,
                               int32_t ceiling, uint64_t per_token) {
    const double each = budget / sessions - (double)fixed;
    if (each <= 0) return 0;
    double raw = each / (double)per_token;
    if (raw > 2147483647.0) raw = 2147483647.0;
    int32_t stepped = ((int32_t)raw / 8192) * 8192;
    return stepped < ceiling ? stepped : ceiling;
}

bool qw_profile_derive(const char *model_path, uint64_t working_set, double reserve, int32_t host_tokens,
                       qw_profile *p,
                       char *err, size_t errcap) {
    memset(p, 0, sizeof *p);
    char path[1300];
    snprintf(path, sizeof path, "%s/config.json", model_path);
    qj_doc d;
    if (!qj_parse_file(&d, path)) {
        snprintf(err, errcap, "cannot read %s: %s", path, d.err);
        qj_free(&d);
        return false;
    }
    const qj_node *root = qj_root(&d);
    const qj_node *text = qj_get(&d, root, "text_config");
    if (!text) text = root;
    char type[32] = "";
    qj_str_copy(&d, root, "model_type", type, sizeof type);
    /* Qwen4 35B-A3B (qwen4_moe) has the Flash-Next architecture.  Its own
     * figures are used at its own dimensions; another qwen4_moe size gets
     * the Flash-Next figures. */
    const bool moe = !strncmp(type, "qwen4_moe", 9);
    const bool a3b = moe && qj_int_or(&d, text, "hidden_size", 0) == 2048
                  && qj_int_or(&d, text, "num_hidden_layers", 0) == 40;
    const bool flash = moe || !strncmp(type, "qwen4_exp", 9);
    snprintf(p->family, sizeof p->family, "%s", flash ? "qwen4_exp" : "qwen3_5");
    /* The KV cache of a token: full-attention layers x KV heads x head dim
     * x (K+V) x fp16.  The host cache mode moves it to host memory. */
    const int64_t interval = qj_int_or(&d, text, "full_attention_interval", 4);
    const uint64_t kv_token = (uint64_t)(qj_int_or(&d, text, "num_hidden_layers", 0) / (interval > 0 ? interval : 4))
                            * (uint64_t)qj_int_or(&d, text, "num_key_value_heads", 0)
                            * (uint64_t)qj_int_or(&d, text, "head_dim", 0) * 4;
    const uint64_t kv_gpu_buffer = (uint64_t)qj_int_or(&d, text, "num_key_value_heads", 0)
                                 * (uint64_t)(host_tokens > 0 ? host_tokens : 0)
                                 * (uint64_t)qj_int_or(&d, text, "head_dim", 0) * 4;
    p->max_ctx = (int32_t)qj_int_or(&d, text, "max_position_embeddings", 262144);
    if (p->max_ctx <= 0) p->max_ctx = 262144;
    p->native_ctx = p->max_ctx;
    /* YaRN widens the window to factor x the trained one (qw_load_config's
     * rule); the trained one stays the default, because past it the model
     * is extrapolating and the cache is the machine's to spend. */
    const qj_node *rs = qj_get(&d, text, "rope_scaling");
    if (!rs || rs->type != QJ_OBJECT) rs = qj_get(&d, text, "rope_parameters");
    char rope_type[16] = "";
    if (!qj_str_copy(&d, rs, "rope_type", rope_type, sizeof rope_type))
        qj_str_copy(&d, rs, "type", rope_type, sizeof rope_type);
    if (!strcmp(rope_type, "yarn")) {
        const double factor = qj_num_or(&d, rs, "factor", 1.0);
        const int64_t original = qj_int_or(&d, rs, "original_max_position_embeddings", p->max_ctx);
        if (original > 0 && original < p->native_ctx) p->native_ctx = (int32_t)original;
        const double window = factor * (double)original;
        if (window > p->max_ctx) p->max_ctx = window > 2147483647.0 ? 2147483647 : (int32_t)window;
    }
    qj_free(&d);

    /* Per token: the KV cache -- full-attention layers x KV heads x head dim
     * x (K+V) x fp16 -- plus, for Flash-Next, the indexer's key cache, its
     * block scores and the attention mask: 64 KB and 32 KB respectively.
     * Fixed: the delta layers' recurrent state and a prefill chunk's scratch,
     * 351 MB and ~1.1 GB (the allocations in qwasar_graph.c and
     * qwasar_flash_graph.c). */
    p->kv_per_token = flash ? 32 * 1024 : 64 * 1024;
    p->fixed = flash ? 1100000000ull : 351ull * 1024 * 1024;
    /* Qwen4 35B-A3B, from the same allocations at a 1024-row chunk.
     * Per token, 28,928 bytes:
     *   20,480  KV cache: 10 layers x 2 heads x 256 x (K+V) x fp16
     *    5,120  indexer keys: 10 layers x 128 x fp32
     *    1,280  indexer block keys: a quarter of the indexer keys
     *    1,024  attention mask: one byte per chunk row
     *    1,024  block scores: 1024 rows x fp32 / 4 tokens per block
     * Fixed, 762 MB, taken as 800 MB:
     *    231 MB  scratch of qwasar_graph.c
     *    464 MB  scratch of qwasar_flash_graph.c
     *     66 MB  recurrent and convolution state of the 30 delta layers */
    if (a3b) {
        p->kv_per_token = 28928;
        p->fixed = 800000000ull;
    }
    p->reserve = reserve > 0 ? reserve : 0.85;
    if (p->reserve < 0.50) p->reserve = 0.50;
    if (p->reserve > 0.98) p->reserve = 0.98;

    /* Zero is a failed read, not a weightless model: under a sandbox a
     * header may be unreadable in ways open() does not report.  The known
     * figures stand in, and the log says so. */
    if (!resident_bytes(model_path, &p->weights) || p->weights == 0) {
        p->weights = moe ? 19750000000ull : flash ? 79520000000ull : 16020000000ull;
        fprintf(stderr, "qwasar: could not read the shard headers under %s; assuming %.1f GB resident\n",
                model_path, p->weights / 1e9);
    }

    size_t len = sizeof p->physical;
    if (sysctlbyname("hw.memsize", &p->physical, &len, NULL, 0) != 0) p->physical = 0;
    /* Metal, brought up early (qw_gpu_init is idempotent; the engine load
     * finds it done), for the working set the engine itself budgets by. */
    char gerr[128];
    p->working_set = working_set ? working_set
                   : qw_gpu_init(gerr, sizeof gerr) ? qw_gpu_working_set_limit() : 0;
    if (!p->working_set) p->working_set = p->physical * 84 / 100;

    const double usable = (double)p->working_set * p->reserve;
    const double for_sessions = usable - (double)p->weights;
    if (for_sessions <= (double)p->fixed) {
        p->ctx = 4096;
        p->live = 1;
        snprintf(p->note, sizeof p->note,
                 "this machine cannot hold the weights and a usable session at once");
        return true;
    }

    /* The host cache mode.  The GPU budget is charged for a token without
     * its KV cache, and for the one buffer of host_tokens positions.  The
     * whole of a token is charged to the machine's memory: the share of
     * physical memory planned for is the reserve less 0.08, so the reserve
     * setting governs both limits.  At the default reserve of 0.85 a 32 GB
     * machine keeps 7.9 GB for the system and other programs; at 0.95 it
     * keeps 4.5 GB.  One live session.
     * The mode stays off where it gives no context past the GPU buffer. */
    if (host_tokens > 0 && flash && kv_token > 0 && kv_token < p->kv_per_token) {
        const uint64_t gpu_token = p->kv_per_token - kv_token;
        const uint64_t fixed = p->fixed + kv_gpu_buffer;
        const double machine = (double)p->physical * (p->reserve - 0.08) - (double)p->weights;
        const int32_t by_gpu = context_fitting(for_sessions, 1, fixed, p->max_ctx, gpu_token);
        const int32_t by_ram = context_fitting(machine, 1, fixed, p->max_ctx, p->kv_per_token);
        const int32_t ctx = by_gpu < by_ram ? by_gpu : by_ram;
        if (ctx > host_tokens) {
            p->kv_per_token = gpu_token;
            p->host_per_token = kv_token;
            p->fixed = fixed;
            p->ctx = ctx;
            p->live = 1;
            return true;
        }
        snprintf(p->note, sizeof p->note,
                 "the host cache mode gives no larger context on this machine; it is off");
    } else if (host_tokens > 0) {
        snprintf(p->note, sizeof p->note, "the host cache mode needs a Qwen4-family model; it is off");
    }

    /* Context first, then live sessions -- and another live session only
     * where it still leaves the model's whole window. */
    int live = 1;
    int32_t ctx = context_fitting(for_sessions, 1, p->fixed, p->native_ctx, p->kv_per_token);
    while (live < 4) {
        const int32_t c = context_fitting(for_sessions, live + 1, p->fixed, p->native_ctx, p->kv_per_token);
        if (c >= p->native_ctx) { live++; ctx = c; } else break;
    }
    if (ctx < 4096) ctx = 4096;
    p->ctx = ctx;
    p->live = live;
    return true;
}

/* Live sessions that fit when each holds `ctx` -- for a context chosen over
 * the profile's, which sized its live set for its own.  At least one. */
int qw_profile_live_for(const qw_profile *p, int32_t ctx) {
    const double for_sessions = (double)p->working_set * p->reserve - (double)p->weights;
    const double each = (double)p->fixed + (double)ctx * (double)p->kv_per_token;
    int live = each > 0 ? (int)(for_sessions / each) : 1;
    if (live > 4) live = 4;
    return live < 1 ? 1 : live;
}

/* Whether one session at the model's whole window -- YaRN's extension
 * included -- fits beside the weights in the share of the working set the
 * profile spends.  In the host cache mode the profile's context is already
 * the largest that both the GPU and host memory hold, up to the window. */
bool qw_profile_fits_window(const qw_profile *p) {
    if (p->host_per_token) return p->ctx >= p->max_ctx;
    const double for_sessions = (double)p->working_set * p->reserve - (double)p->weights;
    return for_sessions >= (double)p->fixed + (double)p->max_ctx * (double)p->kv_per_token;
}
