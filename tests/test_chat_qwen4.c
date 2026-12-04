/* Qwen4's chat template, against the model's own chat_template.jinja.
 *
 * tests/tokens_qwen4.json holds each conversation as transformers renders and
 * tokenizes it (tools/dump_tokens_qwen4.py).  The engine's C rendering must
 * give the same ids.  Also checks the two properties the Session API relies
 * on: the system prefix is a token prefix of the first turn, and a tool
 * result or a user turn appended to a conversation gives the ids of the
 * conversation rendered whole.
 *
 * Needs Qwen4 35B-A3B's config.json and tokenizer.json, which are not in the
 * repository: set QWASAR_TEST_QWEN4 to the model directory.  Skips without. */

#include "qwasar.h"
#include "qwasar_json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;

#define CHECK(cond, ...) do { \
    if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
                   fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); fails++; } \
} while (0)

static const char *const TOOLS[] = {
    "{\"type\": \"function\", \"function\": {\"name\": \"read\", "
    "\"description\": \"Read a file from disk.\", \"parameters\": "
    "{\"type\": \"object\", \"properties\": {\"path\": {\"type\": "
    "\"string\", \"description\": \"File path.\"}}, \"required\": "
    "[\"path\"]}}}",
    "{\"type\": \"function\", \"function\": {\"name\": \"bash\", "
    "\"description\": \"Run a shell command.\", \"parameters\": "
    "{\"type\": \"object\", \"properties\": {\"command\": {\"type\": "
    "\"string\", \"description\": \"Command.\"}}, \"required\": "
    "[\"command\"]}}}",
};

/* The calls as qwasar-server rebuilds them from a client's JSON. */
#define CALL_READ "<tool_call>\n<function=read>\n<parameter=path>\n/tmp/a.txt\n</parameter>\n</function>\n</tool_call>"
#define CALL_BASH "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\nwc -l a.txt\n</parameter>\n</function>\n</tool_call>"

static void show(const qwasar_tokenizer *t, const int32_t *ids, int32_t n) {
    for (int32_t i = 0; i < n; i++) {
        size_t len = 0;
        const char *b = qwasar_token_bytes(t, ids[i], &len, NULL);
        if (b) fwrite(b, 1, len, stderr);
    }
    fputc('\n', stderr);
}

int main(void) {
    const char *model = getenv("QWASAR_TEST_QWEN4");
    if (!model || !*model) {
        printf("skip: set QWASAR_TEST_QWEN4 to a Qwen4 35B-A3B model directory\n");
        return 0;
    }
    char err[512] = "";
    qwasar_tokenizer *t = qwasar_tokenizer_load(model, err, sizeof err);
    if (!t) { fprintf(stderr, "tokenizer load failed: %s\n", err); return 1; }
    CHECK(qwasar_chat_is_qwen4(t), "model_type qwen4_moe selects Qwen4's template");
    CHECK(!strcmp(qwasar_chat_think_gap(t), ""), "no text between </think> and the answer");

    qj_doc d;
    if (!qj_parse_file(&d, "tests/tokens_qwen4.json")) {
        fprintf(stderr, "cannot read tests/tokens_qwen4.json: %s\n", d.err);
        return 1;
    }

    /* The engine's arguments for each reference case.  Options are
     * { enable_thinking, effort, add_generation_prompt, tools, n_tools }. */
    struct { const char *name; qwasar_chat_options o; int n; qwasar_message m[5]; } chats[] = {
        { "simple", { true, "xhigh", true, NULL, 0, false }, 1,
          { { .role = "user", .content = "What is 2+2?" } } },
        /* The engine's medium is Qwen4's high. */
        { "high_effort", { true, "medium", true, NULL, 0, false }, 1,
          { { .role = "user", .content = "Hi" } } },
        { "default_effort", { true, "medium", true, NULL, 0, false }, 1,
          { { .role = "user", .content = "Hi" } } },
        { "low_effort", { true, "low", true, NULL, 0, false }, 1,
          { { .role = "user", .content = "Hi" } } },
        { "no_thinking", { false, "xhigh", true, NULL, 0, false }, 1,
          { { .role = "user", .content = "Hi" } } },
        { "with_system", { true, "xhigh", true, NULL, 0, false }, 2,
          { { .role = "system", .content = "  You are terse.\n" },
            { .role = "user", .content = "Hi \n" } } },
        { "with_tools", { true, "xhigh", true, TOOLS, 2, false }, 1,
          { { .role = "user", .content = "Read /tmp/a.txt" } } },
        { "tools_and_system", { true, "xhigh", true, TOOLS, 2, false }, 2,
          { { .role = "system", .content = "Be careful." },
            { .role = "user", .content = "Read /tmp/a.txt" } } },
        { "multi_turn", { true, "xhigh", true, NULL, 0, false }, 3,
          { { .role = "user", .content = "First question" },
            { .role = "assistant", .content = " First answer\n", .reasoning = "\nthinking here\n" },
            { .role = "user", .content = "Second question" } } },
        { "multi_turn_no_reasoning", { true, "xhigh", true, NULL, 0, false }, 3,
          { { .role = "user", .content = "First question" },
            { .role = "assistant", .content = "First answer." },
            { .role = "user", .content = "Second question" } } },
        { "multi_turn_no_thinking", { false, "xhigh", true, NULL, 0, false }, 3,
          { { .role = "user", .content = "First question" },
            { .role = "assistant", .content = "First answer." },
            { .role = "user", .content = "Second question" } } },
        { "tool_round", { true, "xhigh", true, TOOLS, 2, false }, 4,
          { { .role = "user", .content = "Read /tmp/a.txt" },
            { .role = "assistant", .content = "Reading it.", .reasoning = "I need the file.",
              .tool_calls = CALL_READ CALL_BASH },
            { .role = "tool", .content = "line one\nline two" },
            { .role = "tool", .content = "2 a.txt" } } },
        { "tool_round_no_content", { true, "low", true, TOOLS, 2, false }, 5,
          { { .role = "user", .content = "Read /tmp/a.txt" },
            { .role = "assistant", .content = "", .tool_calls = CALL_READ },
            { .role = "tool", .content = "line one" },
            { .role = "assistant", .content = "It has one line." },
            { .role = "user", .content = "Thanks" } } },
    };

    const qj_node *jchats = qj_get(&d, qj_root(&d), "chats");
    for (size_t i = 0; i < sizeof chats / sizeof *chats; i++) {
        const qj_node *want = NULL;
        for (const qj_node *j = qj_first(&d, jchats); j; j = qj_next(&d, j))
            if (qj_str_eq(&d, qj_get(&d, j, "name"), chats[i].name)) { want = qj_get(&d, j, "ids"); break; }
        if (!want) { CHECK(false, "no fixture for chat '%s'", chats[i].name); continue; }

        int32_t n = 0;
        int32_t *ids = qwasar_apply_chat_template(t, chats[i].m, chats[i].n, &chats[i].o, &n, err, sizeof err);
        if (!ids) { CHECK(false, "chat '%s': %s", chats[i].name, err); continue; }
        bool ok = (int32_t)qj_count(want) == n;
        int32_t k = 0;
        for (const qj_node *v = qj_first(&d, want); ok && v; v = qj_next(&d, v), k++)
            ok = ids[k] == (int32_t)v->u.num;
        if (ok) {
            printf("  chat %-24s %3d tokens  exact\n", chats[i].name, n);
        } else {
            CHECK(false, "chat '%s': %d ids, reference has %d, first difference at %d; rendered:",
                  chats[i].name, n, (int32_t)qj_count(want), k - 1);
            show(t, ids, n);
        }
        free(ids);
    }

    /* The system prefix alone, with no generation prompt, is a token prefix
     * of the first turn: the Session API evaluates it once and shares it.
     * An empty system message is no turn. */
    for (int with_system = 0; with_system < 2; with_system++) {
        qwasar_message m[2] = { { .role = "system", .content = with_system ? "Be careful." : "" },
                                { .role = "user", .content = "Read /tmp/a.txt" } };
        qwasar_chat_options o = { .enable_thinking = true, .reasoning_effort = "xhigh",
                                  .tools = TOOLS, .n_tools = 2 };
        int32_t np = 0, nf = 0;
        int32_t *prefix = qwasar_apply_chat_template(t, m, 1, &o, &np, err, sizeof err);
        o.add_generation_prompt = true;
        int32_t *full = qwasar_apply_chat_template(t, m, 2, &o, &nf, err, sizeof err);
        CHECK(prefix && full && np < nf && !memcmp(prefix, full, (size_t)np * sizeof *prefix),
              "the system prefix (%d tokens) is not a prefix of the first turn (%d)", np, nf);
        free(prefix); free(full);
    }

    /* Appending to a conversation gives the ids of the conversation rendered
     * whole.  The assistant turn is what the model wrote: its reasoning,
     * </think>, its answer and its calls, left open. */
    {
        qwasar_chat_options o = { .enable_thinking = true, .reasoning_effort = "xhigh",
                                  .add_generation_prompt = true, .tools = TOOLS, .n_tools = 2 };
        qwasar_message m[4] = {
            { .role = "user", .content = "Read /tmp/a.txt" },
            { .role = "assistant", .content = "Reading it.", .reasoning = "I need the file.",
              .tool_calls = CALL_READ CALL_BASH },
            { .role = "tool", .content = "line one\nline two" },
            { .role = "tool", .content = "2 a.txt" },
        };
        int32_t n_open = 0, n_tail = 0, n_whole = 0;
        o.continue_final_message = true;
        int32_t *open = qwasar_apply_chat_template(t, m, 2, &o, &n_open, err, sizeof err);
        o.continue_final_message = false;
        const char *res[2] = { m[2].content, m[3].content };
        int32_t *tail = qwasar_render_tool_results(t, res, 2, &o, &n_tail);
        int32_t *whole = qwasar_apply_chat_template(t, m, 4, &o, &n_whole, err, sizeof err);
        CHECK(open && tail && whole && n_open + n_tail == n_whole
              && !memcmp(open, whole, (size_t)n_open * sizeof *open)
              && !memcmp(tail, whole + n_open, (size_t)n_tail * sizeof *tail),
              "tool results appended (%d + %d tokens) differ from the conversation whole (%d)",
              n_open, n_tail, n_whole);
        if (tail && whole && n_open + n_tail != n_whole) show(t, tail, n_tail);
        free(open); free(tail); free(whole);

        qwasar_message u[3] = {
            { .role = "user", .content = "First question" },
            { .role = "assistant", .content = "First answer.", .reasoning = "thinking" },
            { .role = "user", .content = "Second question" },
        };
        o.tools = NULL; o.n_tools = 0;
        o.continue_final_message = true;
        open = qwasar_apply_chat_template(t, u, 2, &o, &n_open, err, sizeof err);
        o.continue_final_message = false;
        tail = qwasar_render_user_turn(t, u[2].content, 0, false, &o, &n_tail);
        whole = qwasar_apply_chat_template(t, u, 3, &o, &n_whole, err, sizeof err);
        CHECK(open && tail && whole && n_open + n_tail == n_whole
              && !memcmp(open, whole, (size_t)n_open * sizeof *open)
              && !memcmp(tail, whole + n_open, (size_t)n_tail * sizeof *tail),
              "a user turn appended (%d + %d tokens) differs from the conversation whole (%d)",
              n_open, n_tail, n_whole);
        free(open); free(tail); free(whole);
    }

    qj_free(&d);
    qwasar_tokenizer_free(t);
    if (fails) { fprintf(stderr, "%d check(s) failed\n", fails); return 1; }
    printf("ok: qwen4 chat template\n");
    return 0;
}
