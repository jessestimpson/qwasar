#ifndef QWASAR_H
#define QWASAR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* Public engine boundary.
 *
 * `qwasar_engine` is the loaded model: immutable weights plus the compiled GPU
 * pipelines, shared by every session.  `qwasar_session` is one mutable
 * inference timeline -- it owns the KV cache for the 16 full-attention layers
 * and the recurrent state for the 48 gated-delta layers.
 *
 * Keep this header narrow: CLI, agent, and server code must never need to know
 * what a tensor looks like. */

typedef struct qwasar_engine  qwasar_engine;
typedef struct qwasar_session qwasar_session;

/* The positions the GPU holds in the host cache mode, as the tools set it:
 * 134 MB of keys and values for Qwen4 35B-A3B. */
#define QWASAR_KV_HOST_TOKENS 65536

typedef struct {
    const char *model_path;   /* directory holding config.json + *.safetensors */
    const char *mtp_path;     /* optional MTP draft head directory; NULL to skip */
    int         context_size;  /* max tokens; 0 = engine default (32768) */
    int         prefill_chunk; /* tokens per forward pass; 0 = default (256) */
    int         kv_host_tokens; /* > 0: the host cache mode.  The KV cache is in
                                 * host memory and the GPU holds this many
                                 * positions of it.  Qwen4 family only.
                                 * 0 = the KV cache is on the GPU. */
    bool        verbose;
} qwasar_options;

/* Where the model is when the caller did not say: $QWASAR_MODEL if set, then a
 * `qwasar-model` directory beside the working directory or beside the running
 * binary -- which is what download_model.sh links.  Returns NULL if none of
 * them is a model directory.  The result points at static storage. */
const char *qwasar_default_model_path(void);

/* Loads config and binds weights.  Returns NULL and fills `err` on failure. */
qwasar_engine *qwasar_engine_load(const qwasar_options *opts, char *err, size_t errcap);
void           qwasar_engine_free(qwasar_engine *e);

/* Human-readable architecture and weight inventory. */
void qwasar_engine_print_info(const qwasar_engine *e, FILE *out);

int32_t qwasar_vocab_size(const qwasar_engine *e);
int32_t qwasar_n_layers(const qwasar_engine *e);
/* Which model is loaded, for an API to report: an id ("qwen3.8-27b",
 * "qwen3.8-flash-next", "qwen4-35b-a3b", "qwen3.5-9b") and a display name
 * ("Qwen3.8 27B").
 * Sessions are pinned to the id they ran on, so models whose state differs in
 * shape must not share one. */
const char *qwasar_model_id(const qwasar_engine *e);
const char *qwasar_model_name(const qwasar_engine *e);
/* True if `token` ends generation. */
bool    qwasar_is_eos(const qwasar_engine *e, int32_t token);

/* ---- tokenizer ------------------------------------------------------------
 *
 * Decoding only, for now; BPE encoding lands with the chat template. */

typedef struct qwasar_tokenizer qwasar_tokenizer;

qwasar_tokenizer *qwasar_tokenizer_load(const char *model_path, char *err, size_t errcap);
void              qwasar_tokenizer_free(qwasar_tokenizer *t);
int32_t           qwasar_tokenizer_size(const qwasar_tokenizer *t);

/* Raw UTF-8 bytes for one token.  `special` reports control tokens such as
 * <|im_end|>, which callers usually suppress from display. */
const char *qwasar_token_bytes(const qwasar_tokenizer *t, int32_t id,
                               size_t *len, bool *special);

/* Id of a control token by its literal spelling, e.g. "<|im_end|>", or -1. */
int32_t qwasar_token_id(const qwasar_tokenizer *t, const char *literal);

/* Encodes plain text.  Control tokens are never produced, however the text is
 * spelled, so untrusted content cannot introduce a role marker.  Caller frees. */
int32_t *qwasar_encode(const qwasar_tokenizer *t, const char *text, int32_t *out_n);

/* ---- chat template --------------------------------------------------------- */

typedef struct {
    const char *role;       /* "system" | "user" | "assistant" | "tool" */
                            /* Qwen4's template also takes "developer", as a system turn. */
    const char *content;
    const char *reasoning;  /* assistant only; may be NULL */
    /* Assistant tool calls, already rendered in the model's XML call format.
     *
     * A client replaying a conversation sends tool calls back as normalised
     * JSON, but the model has to see what it originally produced, control
     * tokens included.  Content goes through the encoder that never emits
     * control tokens; this field goes through the one that maps them, because
     * it is reconstructed by the server rather than supplied by a user. */
    const char *tool_calls;
    /* Image placeholders to emit before the content, for a user turn: one
     * <|vision_start|>, this many <|image_pad|>, one <|vision_end|>.
     *
     * Declared here rather than written into `content` on purpose.  The
     * content encoder does not honour control tokens -- that is what stops a
     * user's text from injecting them -- so an image has to be stated as
     * structure, and the count has to match the rows the vision tower
     * produced. */
    int32_t     n_image_tokens;
    /* Whether those placeholders are <|video_pad|> rather than <|image_pad|>.
     * The two are different tokens and the model was trained to tell them
     * apart, so a video announced as an image is a quietly worse answer. */
    bool        vision_is_video;
} qwasar_message;

typedef struct {
    bool        enable_thinking;       /* default on for this model */
    const char *reasoning_effort;      /* "xhigh" (default), "medium", "low" */
    bool        add_generation_prompt;
    /* Tool definitions as JSON objects, one per tool.  When present the system
     * turn is rebuilt around them, as the model's own template does: the call
     * format is XML rather than JSON, and the format description is part of the
     * prompt the model was trained against. */
    const char *const *tools;
    int32_t            n_tools;
    /* When the last message is an assistant turn, leave it open -- no
     * <|im_end|> and no new generation prompt -- so the model continues it.
     * This is Anthropic's "prefill".  The turn's reasoning block is written
     * closed, so generation starts in the answer rather than in reasoning. */
    bool               continue_final_message;
} qwasar_chat_options;

/* Whether the tokenizer renders Qwen4's chat template (model_type qwen4_moe)
 * rather than Qwen3.8's.  Under Qwen4's template the reasoning efforts map
 * to Qwen4's names: "xhigh" to xhigh, "medium" to high, "low" to low, and
 * enable_thinking false to off. */
bool qwasar_chat_is_qwen4(const qwasar_tokenizer *t);

/* The text the chat template writes between </think> and the answer: "\n\n"
 * for Qwen3.8, "" for Qwen4.  Code that closes a reasoning block on the
 * model's behalf writes it after </think>. */
const char *qwasar_chat_think_gap(const qwasar_tokenizer *t);

/* Renders the conversation as ChatML and encodes it.  Caller frees the result. */
int32_t *qwasar_apply_chat_template(const qwasar_tokenizer *t,
                                    const qwasar_message *msgs, int32_t n_msgs,
                                    const qwasar_chat_options *opts,
                                    int32_t *out_n, char *err, size_t errcap);

/* Continuations, for an agent loop that feeds back the tokens it generated
 * rather than re-rendering the whole conversation each turn.  Both close the
 * open assistant turn, add their own turn, and reopen a generation prompt.
 * Caller frees. */
int32_t *qwasar_render_tool_result(const qwasar_tokenizer *t, const char *result,
                                   const qwasar_chat_options *opts, int32_t *out_n);
/* Several results from one step, in the order the calls were made: one user
 * turn, each result in its own <tool_response> block -- the template's
 * rendering of consecutive tool messages.  n >= 1. */
int32_t *qwasar_render_tool_results(const qwasar_tokenizer *t, const char *const *results,
                                    int32_t n, const qwasar_chat_options *opts,
                                    int32_t *out_n);
int32_t *qwasar_render_user_turn(const qwasar_tokenizer *t, const char *text,
                                 int32_t n_image_tokens, bool is_video,
                                 const qwasar_chat_options *opts, int32_t *out_n);

/* ---- sessions -------------------------------------------------------------
 *
 * A session owns one inference timeline: the KV cache for the 16 full-attention
 * layers, and the recurrent conv and delta-rule state for the other 48.
 *
 * That second half is why a session is append-only.  A KV cache can be
 * truncated to any prefix, but a recurrent state keeps no per-position history,
 * so there is nothing to roll back to.  Extending a session is cheap; rewinding
 * it means starting over.  Callers that need to edit earlier turns must build a
 * fresh session and re-evaluate. */

qwasar_session *qwasar_session_new(qwasar_engine *e, char *err, size_t errcap);
void            qwasar_session_free(qwasar_session *s);

/* Makes `s` a new session again -- n_past 0, nothing evaluated, as
 * qwasar_session_new returns it -- while keeping its cache and scratch
 * memory.  For a caller that frees one session and starts another: a new
 * session's pages are committed on first write, by the CPU on a restore and
 * again by the GPU on the first eval that reads them, and at a long context
 * that costs seconds a reset session does not pay.  Returns false (with
 * `err`) if the reset session could not be completed; free it then. */
bool            qwasar_session_reset(qwasar_session *s, char *err, size_t errcap);

/* Appends `n` tokens and returns logits for the last one, valid until the next
 * eval on this session.  Returns NULL and fills `err` on failure. */
const float *qwasar_session_eval(qwasar_session *s, const int32_t *tokens, int32_t n,
                                 char *err, size_t errcap);

int32_t qwasar_session_n_past(const qwasar_session *s);

/* Logits from this session's last eval, or NULL if it has not run one.
 *
 * A caller that finds the session already sitting at the end of its prompt has
 * nothing left to evaluate, and must not re-run the final token: that would
 * append a duplicate rather than reproduce the step. */
const float *qwasar_session_logits(const qwasar_session *s);

/* Progress during prefill, reported once per chunk.  Prompt processing is the
 * one part of a turn with no visible output, and on a long prompt it is the
 * longest part, so callers that face a person should show it something.
 * Decoding does not report -- its progress is the text appearing. */
typedef void (*qwasar_progress_fn)(void *ud, int32_t done, int32_t total);
void qwasar_session_set_progress(qwasar_session *s, qwasar_progress_fn fn, void *ud);

/* ---- images ----------------------------------------------------------------
 *
 * An image is encoded once by the vision tower and then handed to a session
 * alongside the prompt that references it.  Its rows replace the embeddings of
 * the prompt's <|image_pad|> tokens, and its grid is what makes the three MRoPE
 * position axes diverge -- text advances all three together, an image gives its
 * tokens a frame, a row and a column, and the text after it resumes from one
 * past the largest. */
typedef struct qwasar_image_input {
    const float *rows;                /* [n_rows, hidden], from the tower */
    int32_t      n_rows;
    int32_t      grid_t, grid_h, grid_w;   /* in patches, before the 2x2 merge */
    int32_t      src_w, src_h, n_patches;  /* for reporting; unused by the model */
} qwasar_image_input;

/* Loads an image file and runs the vision tower on it.  jpeg, png, bmp, gif.
 *
 * `n_rows` is also the number of <|image_pad|> tokens the prompt must carry,
 * which is why encoding happens before the prompt is rendered rather than
 * beside the evaluation that uses it. */
bool qwasar_image_encode(qwasar_engine *e, const char *path,
                         qwasar_image_input *out, char *err, size_t errcap);

/* The same for a video file, decoded with the platform's own decoder and
 * sampled at the rate the model's preprocessor config asks for.  `grid_t` comes
 * back greater than one, which is what makes the position axes diverge in time
 * as well as space. */
bool qwasar_video_encode(qwasar_engine *e, const char *path,
                         qwasar_image_input *out, char *err, size_t errcap);
/* The same, from bytes already in memory: images arrive over HTTP as base64 in
 * a JSON body and never touch the filesystem. */
bool qwasar_image_encode_memory(qwasar_engine *e, const void *bytes, size_t len,
                                qwasar_image_input *out, char *err, size_t errcap);
/* Video from bytes.  AVFoundation reads assets rather than buffers, so this
 * writes to an unlinked temporary file; see the comment on the definition. */
bool qwasar_video_encode_memory(qwasar_engine *e, const void *bytes, size_t len,
                                const char *ext, qwasar_image_input *out,
                                char *err, size_t errcap);
void qwasar_image_release(qwasar_image_input *in);

/* Like qwasar_session_eval, but with images to place.  `tokens` must contain
 * exactly the pad tokens the grids account for. */
const float *qwasar_session_eval_images(qwasar_session *s, const int32_t *tokens,
                                        int32_t n, const qwasar_image_input *im,
                                        int32_t n_images, char *err, size_t errcap);

/* ---- speculative drafting -------------------------------------------------
 *
 * True when the engine was loaded with an MTP draft head.  The head proposes
 * tokens; it never decides one, so nothing here can change what the model
 * emits -- only how many forward passes it takes to emit it. */
bool qwasar_session_has_mtp(const qwasar_session *s);

/* Longest chained draft the head will produce in one round.  The head's own
 * config says it was trained for a block of 3; this is the ceiling on asking
 * for more than that. */
#define QWASAR_MAX_DRAFT 8

/* Drafts up to `n_draft` tokens for the positions after `emitted`, which must
 * be the token the session's last evaluation produced.  Writes them oldest
 * first and returns how many were produced, or -1 with `err` filled.
 *
 * The first draft costs a pass over the head; each one after it is chained from
 * the head's own output, so acceptance falls with depth.  Committed history is
 * maintained by the session itself: the head attends over the whole conversation
 * so far, which is worth roughly three times the acceptance rate of drafting
 * from a single position. */
int32_t qwasar_session_draft(qwasar_session *s, int32_t emitted,
                             int32_t *drafts, int32_t n_draft,
                             char *err, size_t errcap);

/* Evaluates `block` -- the token already decided, followed by its drafts -- in
 * one pass over the weights, commits the longest correct prefix, and rewinds
 * whatever was rejected.  Writes the committed tokens to `out` (at most
 * n_block of them) and returns how many, or -1 with `err` filled.
 *
 * At least one token is always committed: the pass computes the token that
 * follows the last accepted draft whether or not anything was accepted, so a
 * fully rejected round costs a forward and still advances like an ordinary
 * decode step.
 *
 * The emitted sequence is identical to greedy decoding without any of this.
 * That is the property the whole design exists to keep, and tests/test_verify
 * is what holds it. */
int32_t qwasar_session_verify(qwasar_session *s, const int32_t *block, int32_t n_block,
                              int32_t *out, char *err, size_t errcap);

/* The same verify under SAMPLING, by rejection (Leviathan et al. / Chen et
 * al.).  Draft block[i+1] is accepted with probability p(block[i+1]), where p
 * is the target's filtered distribution at that position; the first rejection
 * is replaced by a sample from p with the rejected token removed and the rest
 * renormalised, and a fully accepted block ends with a sample from the final
 * row.  Because the draft proposes deterministically, that scheme emits
 * tokens distributed EXACTLY as serial sampling with `sp` -- the property
 * that replaces greedy equality, held distributionally by tests/test_sample
 * and against the engine by tests/test_verify.
 *
 * The sequence is not the serial one, only its law: acceptance tests consume
 * randomness serial decoding would not, so the same seed produces a different
 * (equally distributed) continuation.  `sp` NULL or temperature 0 is exactly
 * qwasar_session_verify.  Declared in the sampling section below, which
 * defines its parameter types. */

/* How deep to draft the next round, from the acceptance this session has
 * actually seen and the measured price of a wider verify.  Returns 0 when
 * drafting is not worth it, which is a real answer: turning it on at all costs
 * a third of a decode step, so a stretch the head keeps getting wrong is
 * cheaper decoded serially.
 *
 * Updated by qwasar_session_verify, so it needs no bookkeeping from callers. */
int32_t qwasar_session_draft_depth(qwasar_session *s);

/* ---- sampling ---------------------------------------------------------------
 *
 * Filters apply in a fixed order: temperature, top-k, min-p and top-n-sigma,
 * top-p.  `temperature = 0` means greedy and is exactly reproducible. */
typedef struct {
    float    temperature;
    int32_t  top_k;        /* 0 = off */
    float    top_p;        /* 1 = off */
    float    min_p;        /* 0 = off */
    /* Keeps tokens whose logit is within top_n_sigma standard deviations (over
     * the whole vocabulary, masked tokens aside) of the largest; the same set
     * at any temperature.  0 = off; the paper's default is 1. */
    float    top_n_sigma;
    /* Subtracted from the logit of every token the reply has already produced
     * (qwasar_presence below); 0 = off, negative = the model's default
     * (qwasar_default_presence_penalty).  Not read by qwasar_sample: the
     * generation loop, which knows the reply, applies it to the logits first. */
    float    presence_penalty;
    /* Reasoning tokens a step may spend before the server closes its <think>
     * block for it, with the sentence Qwen3 was trained to answer from (its
     * technical report, arXiv 2505.09388, section 4.3); 0 = no cap.  Like
     * presence_penalty, read by the generation loop, not by qwasar_sample. */
    int32_t  thinking_budget;
    uint64_t seed;
} qwasar_sampling;

/* The model's own generation_config: temp 1.0, top_k 20, top_p 0.95, and the
 * model's default presence penalty. */
void    qwasar_sampling_defaults(qwasar_sampling *sp);

/* The presence penalty a reply gets when the caller does not set one.  Qwen's
 * models that loop in long reasoning without a penalty -- the small Qwen3.5
 * dense models (9B and below), and the Qwen4 MoE (35B-A3B, 3B active) -- get
 * 1.5, the value their model cards recommend and the reference implementation
 * uses; the 27B and Flash-Next get 0, and their sampling is as it was. */
float   qwasar_default_presence_penalty(const qwasar_engine *e);

/* OpenAI's presence_penalty: each token the reply has produced so far has
 * `penalty` subtracted from its logit, once, however often it appeared.
 * Callers add only content tokens -- a control token such as <tool_call> or
 * </think> is structure, and penalising it would make a second tool call in
 * one reply less likely, not the prose less repetitive. */
typedef struct {
    float    penalty;
    uint8_t *seen;      /* [vocab] */
    int32_t *ids;       /* the distinct tokens seen, in order */
    int32_t  n, vocab;
} qwasar_presence;

/* Returns false on allocation failure.  A penalty of 0 allocates nothing and
 * makes add and apply no-ops. */
bool    qwasar_presence_init(qwasar_presence *p, int32_t vocab, float penalty);
void    qwasar_presence_add(qwasar_presence *p, int32_t token);
void    qwasar_presence_apply(const qwasar_presence *p, float *logits);
void    qwasar_presence_free(qwasar_presence *p);

/* The content tokens a reply has produced so far, in order -- the other half
 * of the defence against a repetition loop.  A presence penalty cannot stop
 * one: it is flat, so a high-probability word stays cheaper than any fresh one
 * however many times it comes back.  The obvious repair, a penalty that grows
 * with every recurrence (OpenAI's frequency_penalty), cannot be left on: at
 * 1.5 a word used seven times is 10 logits down and gone for good, and
 * ordinary prose uses its common words far more often than that.  So the
 * growing penalty is kept for a reply that has locked on, and what tells a
 * lock from a frequent word is persistence over a window, not the tail: a
 * rule of dashes or a table header is a brief burst among otherwise diverse
 * text and leaves the window mostly new tokens, while a cycle fills it.
 *
 * qwasar_toklog_locked is that test.  While it holds, the generation loop
 * calls qwasar_toklog_escalate before sampling, and the reply runs on to its
 * own end -- it is steered, never cut, so a turn that was repeating itself
 * for a reason (a table, a quotation) loses a few tokens of its pattern
 * rather than its tail.  Escalation takes QW_LOCK_PENALTY from each token
 * that recurs in the locked window, once for every time the whole reply has
 * produced it.  Only those tokens: they are the cycle, and a common word
 * that is not part of it is left alone.  The whole reply's count rather than the
 * window's: a cycle that survives one round comes back to a larger penalty,
 * so none outlasts it.
 *
 * An off-cycle token or two widens the window past the budget and the lock
 * lifts, but the cycle's tokens stay marked down for a while yet
 * (qwasar_toklog_escalating): the context still holds dozens of copies of the
 * cycle, and a model let straight back to them goes straight back.  The
 * while is one window the first time -- long enough for the cycle to have
 * left it -- and a window longer on each relapse.  After that only the flat
 * penalty remains.
 *
 * Reasoning that locks again once its hold has run out (QW_LOCK_RELAPSES) has
 * shown that steering does not free it, and the generation loop closes the
 * block the way a spent thinking budget does, so the turn goes on to its
 * answer instead of circling to the output limit -- which, for a session
 * step that names none, is the whole of the window.  Only reasoning: there
 * is something to go on to.  An answer that relapses is only steered again.
 *
 * Callers add only content tokens, as with qwasar_presence, so </think> and
 * the end of the turn are never marked down -- under a lock they are the
 * ways out.  The coefficient is its own constant, not the caller's
 * presence_penalty: a client that sends presence_penalty 0, as OpenAI
 * clients do by default, has declined the flat penalty, not asked to loop. */
#define QW_LOCK_WINDOW  64     /* tokens of recent reply the test looks back over */
#define QW_LOCK_BUDGET  16     /* a window with no more distinct tokens than this is a cycle */
#define QW_LOCK_PENALTY 1.5f   /* per recurrence, while escalating */
#define QW_LOCK_RELAPSES 2     /* locks at which a reasoning block is closed for it */
typedef struct {
    int32_t *id;
    int32_t  n, cap;
    int32_t  cyc[QW_LOCK_BUDGET];   /* the last locked window's recurring tokens */
    int32_t  n_cyc;
    int32_t  until;                 /* escalating while n < until */
    int32_t  locks;                 /* separate locks so far */
} qwasar_toklog;                    /* zero it to start */
bool    qwasar_toklog_add(qwasar_toklog *l, int32_t tok);    /* false on allocation failure */
bool    qwasar_toklog_locked(const qwasar_toklog *l);          /* stuck, over the whole window */
bool    qwasar_toklog_escalating(const qwasar_toklog *l);      /* locked, or lately was */
/* logits is [vocab].  A no-op unless escalating. */
void    qwasar_toklog_escalate(const qwasar_toklog *l, float *logits, int32_t vocab);
void    qwasar_toklog_free(qwasar_toklog *l);

int32_t qwasar_sample(const float *logits, int32_t n, const qwasar_sampling *sp,
                      uint64_t *rng);

/* The sampled verify -- documented above with qwasar_session_verify, declared
 * here because it takes the types this section defines. */
int32_t qwasar_session_verify_sampled(qwasar_session *s, const int32_t *block,
                                      int32_t n_block, const qwasar_sampling *sp,
                                      uint64_t *rng, int32_t *out,
                                      char *err, size_t errcap);

/* The pieces the sampled verify is built from, public because the
 * distributional test needs to exercise them without a model.
 *
 * qwasar_sample_prob is the probability the FILTERED distribution assigns to
 * `token` -- zero when a filter cut it, which is what makes rejection against
 * it correct: a token the filters exclude can never be emitted, so a draft
 * proposing it is always rejected.
 *
 * qwasar_sample_excluding samples with `banned` removed and the remaining
 * mass renormalised; pass -1 to ban nothing.  Greedy (temperature 0) picks
 * the best non-banned token and consumes no randomness. */
float   qwasar_sample_prob(const float *logits, int32_t n,
                           const qwasar_sampling *sp, int32_t token);
int32_t qwasar_sample_excluding(const float *logits, int32_t n,
                                const qwasar_sampling *sp, uint64_t *rng,
                                int32_t banned);

/* One uniform draw in [0, 1) from the sampler's own generator, so a caller
 * running an acceptance test draws from the same stream the sampler uses. */
float   qwasar_rng_uniform(uint64_t *state);

/* How many leading tokens of `tokens` this session has already evaluated.
 *
 * A stateless client that resends a longer version of the same conversation can
 * continue from here instead of prefilling from zero.  Because the recurrent
 * layers cannot rewind, only a true prefix is reusable: the first differing
 * token makes everything after it worthless, and the caller must start a fresh
 * session. */
int32_t qwasar_session_common_prefix(const qwasar_session *s,
                                     const int32_t *tokens, int32_t n);

/* Where `tokens` first departs from what the session has evaluated: the
 * length of their common prefix, whether or not it covers the session.  For
 * diagnosing a prompt that cannot reuse the session; `history` and
 * `n_history`, when given, receive the session's own tokens. */
int32_t qwasar_session_divergence(const qwasar_session *s, const int32_t *tokens, int32_t n,
                                  const int32_t **history, int32_t *n_history);

/* A rewind point, for when the next prompt keeps this one but not what was
 * generated after it -- a client that drops the reasoning it was sent, a
 * reply cut at a stop sequence, a retry of the same request.
 * qwasar_session_mark records the session as it stands (one copy of its
 * recurrent state, ~115 MB for Flash-Next; false where the session has an
 * MTP head or images, which it does not cover).  qwasar_session_rewind goes
 * back to it if the marked tokens are a proper prefix of `tokens`, returning
 * how many they are, else 0 and nothing changes. */
bool    qwasar_session_mark(qwasar_session *s);
int32_t qwasar_session_rewind(qwasar_session *s, const int32_t *tokens, int32_t n);
/* Back to the rewind point unconditionally: what a checkpoint written on the
 * way out should hold, since the next request in the conversation repeats the
 * last prompt but not necessarily the reply.  Returns its length, or 0. */
int32_t qwasar_session_rewind_to_mark(qwasar_session *s);

/* ---- disk checkpoints -------------------------------------------------------
 *
 * Saves the session so a later run can skip prefilling whatever prefix it
 * shares.  Because 48 of this model's 64 layers are recurrent, a checkpoint
 * carries their state as well as the KV cache, and can only be reused as a
 * strict prefix -- a recurrent state cannot be rewound the way a KV cache can
 * be truncated.
 *
 * qwasar_session_restore fills a *fresh* session from the longest cached prefix
 * of `tokens` and returns how many tokens it covered; the caller then evaluates
 * only the remainder.  Returns 0 when nothing matched, which is not an error. */
bool    qwasar_session_save(qwasar_session *s, const qwasar_engine *e,
                            char *err, size_t errcap);
int32_t qwasar_session_restore(qwasar_session *s, const qwasar_engine *e,
                               const int32_t *tokens, int32_t n);
void    qwasar_kv_cache_stats(uint64_t *bytes, int *entries);

/* Explicit-path checkpoints, for a caller that owns the file's lifetime --
 * the server's session store parking a session.  The same format, header
 * check and stored-token comparison as the cache above; what differs is that
 * the caller names the file and deletes it.  No eviction and no minimum
 * length: a parked session's state is the caller's to keep, and at a large
 * context it is bigger than the whole cache's budget.
 *
 * save_file writes atomically (a temporary and a rename).  restore_file fills
 * a *fresh* session from `path` when the file's tokens are a prefix of
 * `tokens`, returning how many it covered, else 0 and the session untouched.
 * probe_file is restore_file's check without the load. */
bool    qwasar_session_save_file(qwasar_session *s, const qwasar_engine *e,
                                 const char *path, char *err, size_t errcap);
int32_t qwasar_session_restore_file(qwasar_session *s, const qwasar_engine *e,
                                    const char *path, const int32_t *tokens, int32_t n);
int32_t qwasar_kv_probe_file(const qwasar_engine *e, const char *path,
                             const int32_t *tokens, int32_t n);

/* How many leading tokens of `tokens` a checkpoint on disk covers RIGHT NOW,
 * without loading it: qwasar_session_restore's own scan and validation, minus
 * the unpack.  For a UI that claims "resumes from checkpoint" only when the
 * file verifiably exists -- the cache is LRU and evicts. */
int32_t qwasar_kv_probe(const qwasar_engine *e, const int32_t *tokens, int32_t n);

/* Diagnostic: record the residual stream for the final token after each of the
 * given layers, so a divergence can be located rather than just detected.
 * Pass n = 0 to turn off.  Returns false if the capture buffer cannot be sized. */
bool         qwasar_session_set_capture(qwasar_session *s, const int32_t *layers, int32_t n);
const float *qwasar_session_captured(const qwasar_session *s, int32_t which);

#endif /* QWASAR_H */
