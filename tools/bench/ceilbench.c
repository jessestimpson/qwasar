/* ceilbench: the matrix units' sustained rate by operand type.
 *
 *   tools/bench/ceilbench <hh|i8i8|u8u4|hu4> [secs]
 *
 * The 27B's gate_proj shape (M 256 tokens, N 17408, K 5120) through
 * qw_ceil_mm (metal4/qmm_tensor.metal): both operands read by the op from
 * device memory, nothing staged or unpacked, 16 to a command buffer, run
 * back to back for secs (default 60) with the rate printed every 5 s -- the
 * first windows the burst, the last the power limit a long prefill runs at.
 * Operands are filled with small values; the result is not checked. */
#include "qwasar_gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

static double now(void) { struct timeval tv; gettimeofday(&tv, NULL); return tv.tv_sec + tv.tv_usec * 1e-6; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: ceilbench <hh|i8i8|u8u4|hu4> [secs]\n"); return 2; }
    const char *t = argv[1];
    const double secs = argc > 2 ? atof(argv[2]) : 60.0;
    char err[256];
    if (!qw_gpu_init(err, sizeof err) || !qw_tmm_available()) { fprintf(stderr, "no tensor ops\n"); return 1; }
    const uint32_t M = 256, N = 17408, K = 5120;
    size_t abytes, bbytes, cbytes;
    const char *name;
    if (!strcmp(t, "hh"))        { name = "qw_ceil_hh";   abytes = (size_t)M * K * 2; bbytes = (size_t)N * K * 2; cbytes = (size_t)M * N * 4; }
    else if (!strcmp(t, "i8i8")) { name = "qw_ceil_i8i8"; abytes = (size_t)M * K;     bbytes = (size_t)N * K;     cbytes = (size_t)M * N * 4; }
    else if (!strcmp(t, "u8u4")) { name = "qw_ceil_u8u4"; abytes = (size_t)M * K;     bbytes = (size_t)N * K / 2; cbytes = (size_t)M * N * 4; }
    else if (!strcmp(t, "hu4"))  { name = "qw_ceil_hu4";  abytes = (size_t)M * K * 2; bbytes = (size_t)N * K / 2; cbytes = (size_t)M * N * 4; }
    else { fprintf(stderr, "unknown type %s\n", t); return 2; }
    qw_buf a = qw_buf_alloc(abytes), b = qw_buf_alloc(bbytes), c = qw_buf_alloc(cbytes);
    if (!a || !b || !c) { fprintf(stderr, "allocation failed\n"); return 1; }
    /* Small values of every type: 0x01 bytes are 1 as int8 and uint8, 1/1 as
     * nibbles, and 0x0101 halves are tiny positive numbers. */
    memset(qw_buf_contents(a), 1, abytes);
    memset(qw_buf_contents(b), 0x11, bbytes);
    const uint32_t mnk[3] = { M, N, K };
    const qw_ref bufs[3] = { qw_ref_at(a, 0), qw_ref_at(b, 0), qw_ref_at(c, 0) };
    const double flop = 2.0 * M * N * K * 16;
    printf("ceil %s:", t);
    const double t0 = now();
    double tw = t0; long nw = 0;
    while (now() - t0 < secs) {
        qw_cmd cmd = qw_cmd_begin();
        for (int i = 0; i < 16; i++)
            if (!qw_op_tmm_raw(cmd, name, bufs, 3, mnk, sizeof mnk, (N + 127) / 128, (M + 63) / 64, 256)) {
                fprintf(stderr, "dispatch failed\n"); return 1;
            }
        qw_cmd_wait(cmd);
        if (qw_cmd_error(cmd)) { fprintf(stderr, "GPU error: %s\n", qw_cmd_error(cmd)); return 1; }
        qw_cmd_free(cmd);
        nw++;
        if (now() - tw >= 5.0) { printf(" %.1f", flop * nw / (now() - tw) / 1e12); fflush(stdout); tw = now(); nw = 0; }
    }
    printf("  TFLOP/s (or TOP/s) per 5 s\n");
    return 0;
}
