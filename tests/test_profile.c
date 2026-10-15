/* The server's profile: the context it chooses, and when --ctx max may take
 * a YaRN model's whole window.  No weights needed: a model directory holding
 * only config.json makes the profile assume the 27B's known resident size
 * (16.02 GB), and the working set is given rather than asked of the GPU.
 *
 *   tests/test_profile */
#include "qwasar_sessions.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fails;
#define CHECK(cond, ...) do { \
    if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
                   fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); fails++; } \
} while (0)

/* A 27B config.json, with YaRN's rope parameters or the trained ones. */
static void write_model(const char *dir, bool yarn) {
    char path[512];
    snprintf(path, sizeof path, "%s/config.json", dir);
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); exit(1); }
    fprintf(f, "{\"model_type\": \"qwen3_5\", \"text_config\": {\"hidden_size\": 5120, "
               "\"max_position_embeddings\": %d, \"rope_parameters\": {\"rope_theta\": 10000000, "
               "\"partial_rotary_factor\": 0.25, \"rope_type\": \"%s\"%s}}}\n",
            yarn ? 1048576 : 262144, yarn ? "yarn" : "default",
            yarn ? ", \"factor\": 4.0, \"original_max_position_embeddings\": 262144" : "");
    fclose(f);
}

static void check(const char *label, const char *dir, uint64_t ws, int32_t want_native, int32_t want_max,
                  bool want_fits) {
    qw_profile p;
    char err[256] = "";
    CHECK(qw_profile_derive(dir, ws, 0, 0, &p, err, sizeof err), "%s: %s", label, err);
    CHECK(p.native_ctx == want_native, "%s: native window %d, expected %d", label, p.native_ctx, want_native);
    CHECK(p.max_ctx == want_max, "%s: whole window %d, expected %d", label, p.max_ctx, want_max);
    CHECK(p.ctx <= p.native_ctx, "%s: the default context %d passes the trained window", label, p.ctx);
    CHECK(qw_profile_fits_window(&p) == want_fits, "%s: whole window %s, expected to %s",
          label, qw_profile_fits_window(&p) ? "fits" : "does not fit", want_fits ? "fit" : "not");
    printf("  %-34s ctx %-7d of %d / %-7d, %d live; whole window %s\n", label, p.ctx, p.native_ctx,
           p.max_ctx, p.live, qw_profile_fits_window(&p) ? "fits" : "does not fit");
}

int main(void) {
    char yarn[] = "/tmp/qwasar_profile_yarn_XXXXXX", plain[] = "/tmp/qwasar_profile_plain_XXXXXX";
    if (!mkdtemp(yarn) || !mkdtemp(plain)) { perror("mkdtemp"); return 1; }
    write_model(yarn, true);
    write_model(plain, false);

    /* An M5 Max's 115.4 GB working set: 98 GB spent, 82 beside the weights;
     * 1M tokens at 64 KB is 69 GB.  At 64 GB, 38 beside them: it does not. */
    check("27B YaRN, 115 GB working set", yarn, 115400000000ull, 262144, 1048576, true);
    check("27B YaRN, 64 GB working set", yarn, 64000000000ull, 262144, 1048576, false);
    /* Without YaRN the whole window is the trained one; it fits wherever the
     * default does, and --ctx max takes nothing more. */
    check("27B, 115 GB working set", plain, 115400000000ull, 262144, 262144, true);

    char cmd[256];
    snprintf(cmd, sizeof cmd, "rm -rf %s %s", yarn, plain);
    if (system(cmd) != 0) fprintf(stderr, "could not remove the temporary models\n");
    if (fails) { fprintf(stderr, "%d failure(s)\n", fails); return 1; }
    printf("ok: profile\n");
    return 0;
}
