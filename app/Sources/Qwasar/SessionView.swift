// SessionView.swift -- the transcript and the composer.
//
// PLAN.md 5.2: items, not a text stream. A tool call and a reasoning block are
// each one quiet line until opened, and the turn footer states what the turn
// cost. PLAN.md 5.4: prefill is
// a determinate bar with real numbers, because a cold prompt is the longest
// part of a turn and a spinner during it reads as a hang.

import AppKit
import SwiftUI
import QwasarKit

struct SessionView: View {
    @Bindable var state: AppState

    var body: some View {
        VStack(spacing: 0) {
            SessionHeader(state: state)
            Divider()
            ScrollView {
                // Not lazy.  A LazyVStack estimates the heights of rows it
                // has not built and corrects them as it builds them, so the
                // content height moves whenever the view scrolls -- and
                // following the tail is scrolling.  Estimate, scroll,
                // correct, scroll: a hang report caught that loop pinning
                // the main thread for 108 s with nothing arriving.  Real
                // heights only change when content does.
                VStack(alignment: .leading, spacing: 16) {
                    // The earlier segments of the chain, read-only, each
                    // followed by the divider where its context ended.
                    ForEach(state.earlierSegments) { seg in
                        if state.isSegmentShown(seg.id) {
                            ForEach(state.segmentItems(seg.id)) { item in
                                TranscriptRow(item: item).id(item.id)
                            }
                        }
                        SegmentDivider(segment: seg, shown: state.isSegmentShown(seg.id)) {
                            state.showSegment(seg.id, $0)
                        }
                        .id(seg.id)
                    }
                    ForEach(state.transcript) { item in
                        if state.isTurnSelected, let qs = state.pendingQuestions,
                           case .tool(let name, _, nil) = item.kind, name == UserQuestions.toolName {
                            // The model is waiting on the user: its questions,
                            // answerable in place.
                            QuestionCard(questions: qs) { state.answerQuestions($0) }
                                .id(item.id)
                        } else {
                            // Only the tail item can be mid-generation, and
                            // only then is a fence possibly still open.
                            TranscriptRow(item: item,
                                          isStreaming: state.phase == .generating
                                                       && state.isTurnSelected
                                                       && item.id == state.transcript.last?.id,
                                          callState: state.callState(of: item))
                                .id(item.id)
                        }
                    }
                    if state.canContinueAfterBudget {
                        // The last step stopped at its token budget, which
                        // ends the turn.  One click resumes it.
                        Button("Continue") { state.continueAfterBudget() }
                            .controlSize(.small)
                            .help("The model stopped at the token budget of one step. "
                                  + "Continue sends a message that asks the model to go on.")
                    }
                    if state.isTurnSelected, let p = state.pendingCall {
                        PendingCallRow(name: p.name, keys: p.keys, tokens: p.tokens)
                    }
                    if let d = state.liveDelegationHere {
                        DelegationCard(model: d.model, task: d.task, log: d.log,
                                       costUSD: d.costUSD, ended: d.ended,
                                       waiting: d.waiting, state: state)
                    }
                    // A tool call waiting on the user (spec §16.6) -- the
                    // local model's or a delegation's; the turn holds.
                    if let a = state.pendingApprovalHere {
                        ApprovalCard(request: a.request) { state.answerApproval(a.id, $0) }
                            .id(a.id)
                    }
                }
                .padding(20)
                .frame(maxWidth: .infinity, alignment: .leading)
                // Follows the tail while the view is at the bottom, and
                // leaves it alone once the user scrolls up.  Re-pinned when
                // a session is opened or a message is sent from it.
                .background(BottomFollower(repin: [AnyHashable(state.selectedSessionID),
                                                   AnyHashable(state.sentCount)]))
            }
            Divider()
            if state.pendingHandoff != nil {
                HStack(spacing: 6) {
                    Image(systemName: "arrow.down.forward.circle")
                    Text("the delegation's answer will accompany your next message")
                        .font(.caption)
                    Spacer()
                    Button { state.pendingHandoff = nil } label: {
                        Image(systemName: "xmark.circle.fill")
                    }
                    .buttonStyle(.plain)
                    .help("Discard: the local model will not see the answer")
                }
                .padding(.horizontal, 20).padding(.vertical, 6)
                .foregroundStyle(.secondary)
                .background(Color.accentColor.opacity(0.06))
            }
            if state.offerSuccessor {
                SuccessorBanner(state: state)
            }
            Composer(state: state)
        }
        .sheet(isPresented: $state.showingDelegateSheet) {
            DelegateSheet(state: state)
        }
    }
}

struct SessionHeader: View {
    @Bindable var state: AppState

    var body: some View {
        HStack(spacing: 8) {
            if let s = state.selectedSession {
                VStack(alignment: .leading, spacing: 1) {
                    Text(state.chainTitle(of: s)).font(.headline).lineLimit(1)
                    if let root = state.root(of: s) {
                        Text(root.path).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                    }
                }
                Spacer()
                if state.canDelegate {
                    Button {
                        state.showingDelegateSheet = true
                    } label: {
                        Label(state.phase == .generating ? "Delegate (stops the turn)…"
                                                         : "Delegate…",
                              systemImage: "arrow.up.forward.circle")
                    }
                    .help("Hand this problem to a more capable remote model -- the "
                          + "same delegation the local model can start itself: same "
                          + "tools, same project, same budget. If the local model is "
                          + "mid-turn -- stuck in a bad line of reasoning, say -- "
                          + "delegating interrupts it. The result also rides along "
                          + "with your next message.")
                }
                if state.notesInProgress == s.id {
                    HStack(spacing: 4) {
                        ProgressView().controlSize(.mini)
                        Text("taking notes…").font(.caption).foregroundStyle(.secondary)
                    }
                    .help("Writing this session's running notes while you read -- off the "
                          + "record, so they cost the conversation nothing. Sending a message "
                          + "stops it at once.")
                }
                if let notes = s.notes, !notes.isEmpty {
                    NotesButton(notes: notes, at: s.notesAt, tokens: s.notesTokens,
                                inherited: s.ancestorID != nil && s.tokenCount == 0)
                }
                if let status = state.toolsStatus {
                    Label(status, systemImage: status.hasPrefix("on this Mac") ? "laptopcomputer" : "gearshape")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .help(status.hasPrefix("on this Mac")
                              ? "Tools run directly on your Mac, as you, with your login shell's environment."
                              : "Configuration tools only: no folder, no shell.")
                }
            }
        }
        .padding(.horizontal, 20).padding(.vertical, 10)
    }
}

/// An Edit as `git diff` shows one: the file, then its lines removed (red,
/// `-`), added (green, `+`) and unchanged around them.
struct EditDiffView: View {
    let path: String
    let old: String
    let new: String
    let replaceAll: Bool

    var body: some View {
        let lines = LineDiff.diff(old: old, new: new)
        let removed = lines.filter { if case .removed = $0 { return true }; return false }.count
        let added = lines.filter { if case .added = $0 { return true }; return false }.count
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Text(path).font(.system(.caption, design: .monospaced)).bold()
                    .lineLimit(1).truncationMode(.head).textSelection(.enabled)
                Text("−\(removed)").font(.caption.monospacedDigit()).foregroundStyle(.red)
                Text("+\(added)").font(.caption.monospacedDigit()).foregroundStyle(.green)
                if replaceAll {
                    Text("every occurrence").font(.caption2).foregroundStyle(.secondary)
                        .padding(.horizontal, 5).padding(.vertical, 1)
                        .background(Color.secondary.opacity(0.12), in: .capsule)
                }
            }
            VStack(alignment: .leading, spacing: 0) {
                ForEach(Array(lines.enumerated()), id: \.offset) { _, line in
                    let (mark, text, tint): (String, String, Color?) = {
                        switch line {
                        case .same(let t):    return (" ", t, nil)
                        case .removed(let t): return ("-", t, .red)
                        case .added(let t):   return ("+", t, .green)
                        }
                    }()
                    HStack(alignment: .top, spacing: 6) {
                        Text(mark).foregroundStyle(tint ?? .secondary)
                        Text(text.isEmpty ? " " : text)
                            .foregroundStyle(tint == nil ? Color.secondary : Color.primary)
                            .fixedSize(horizontal: false, vertical: true)
                        Spacer(minLength: 0)
                    }
                    .font(.system(.caption, design: .monospaced))
                    .padding(.horizontal, 6).padding(.vertical, 1)
                    .background(tint.map { $0.opacity(0.12) } ?? Color.clear)
                }
            }
            .textSelection(.enabled)
            .clipShape(.rect(cornerRadius: 4))
            .overlay(RoundedRectangle(cornerRadius: 4).stroke(Color.secondary.opacity(0.15)))
        }
    }
}

/// The model's questions, answerable in place: Claude Code's question card.
/// Each question has its header chip, its options -- radio buttons, or
/// checkboxes when several may apply -- each with what it means, and an
/// "Other" field for an answer of the user's own.  Skip lets the model go
/// on with its own judgment.
struct QuestionCard: View {
    let questions: [UserQuestion]
    let answer: ([String: [String]]?) -> Void

    @State private var chosen: [String: Set<String>] = [:]
    @State private var other: [String: String] = [:]

    private func answered(_ q: UserQuestion) -> Bool {
        !(chosen[q.question] ?? []).isEmpty
            || !(other[q.question] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Label(questions.count == 1 ? "The model has a question" : "The model has \(questions.count) questions",
                  systemImage: "questionmark.bubble")
                .font(.headline)
            ForEach(questions) { q in
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        if !q.header.isEmpty {
                            Text(q.header).font(.caption.weight(.semibold))
                                .padding(.horizontal, 7).padding(.vertical, 2)
                                .background(Color.accentColor.opacity(0.15), in: .capsule)
                        }
                        Text(q.question).font(.callout.weight(.medium))
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    ForEach(q.options, id: \.label) { o in
                        let on = chosen[q.question]?.contains(o.label) == true
                        Button {
                            var set = chosen[q.question] ?? []
                            if q.multiSelect {
                                if on { set.remove(o.label) } else { set.insert(o.label) }
                            } else {
                                set = [o.label]
                                other[q.question] = ""
                            }
                            chosen[q.question] = set
                        } label: {
                            HStack(alignment: .firstTextBaseline, spacing: 8) {
                                Image(systemName: q.multiSelect ? (on ? "checkmark.square.fill" : "square")
                                                                : (on ? "largecircle.fill.circle" : "circle"))
                                    .foregroundStyle(on ? Color.accentColor : .secondary)
                                VStack(alignment: .leading, spacing: 1) {
                                    Text(o.label).font(.callout)
                                    if !o.description.isEmpty {
                                        Text(o.description).font(.caption).foregroundStyle(.secondary)
                                            .fixedSize(horizontal: false, vertical: true)
                                    }
                                }
                                Spacer(minLength: 0)
                            }
                            .padding(.vertical, 5).padding(.horizontal, 8)
                            .background(on ? Color.accentColor.opacity(0.08) : Color.clear, in: .rect(cornerRadius: 6))
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                    HStack(spacing: 8) {
                        Image(systemName: "pencil").foregroundStyle(.secondary)
                        TextField("Other…", text: Binding(
                            get: { other[q.question] ?? "" },
                            set: { v in
                                other[q.question] = v
                                if !q.multiSelect, !v.isEmpty { chosen[q.question] = [] }
                            }))
                            .textFieldStyle(.roundedBorder)
                    }
                    .padding(.horizontal, 8)
                }
            }
            HStack {
                Spacer()
                Button("Skip") { answer(nil) }
                    .help("Let the model go on with its own judgment; it states its assumptions.")
                Button("Answer") {
                    var out: [String: [String]] = [:]
                    for q in questions {
                        var a = q.options.map(\.label).filter { chosen[q.question]?.contains($0) == true }
                        let o = (other[q.question] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                        if !o.isEmpty { a.append(o) }
                        out[q.question] = a
                    }
                    answer(out)
                }
                .keyboardShortcut(.defaultAction)
                .disabled(!questions.allSatisfy(answered))
            }
        }
        .padding(14)
        .background(Color.accentColor.opacity(0.05), in: .rect(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.accentColor.opacity(0.35)))
    }
}

/// A tool call the policy flagged, waiting on the user (spec §16.6): what it
/// would do, exactly, and why it asks.  Nothing approves on Return -- an
/// approval is a click -- and Escape denies.
struct ApprovalCard: View {
    let request: ApprovalRequest
    let answer: (ApprovalAnswer) -> Void

    @State private var reason = ""

    private var call: ToolCall { request.call }
    private var tint: Color { request.high ? .orange : .accentColor }

    private var title: String {
        switch call.name {
        case "Bash": return "Run this command?"
        case "Write": return "Write this file?"
        case "Edit": return "Edit this file?"
        default: return "Allow \(call.name)?"
        }
    }

    /// The exact text that would act: the whole command, or the path.
    private var subject: String {
        call.argument("command") ?? call.argument("file_path") ?? call.argument("path") ?? call.name
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label(title, systemImage: request.high ? "exclamationmark.triangle.fill" : "hand.raised")
                .font(.headline)
                .foregroundStyle(request.high ? Color.orange : Color.primary)
            if let d = call.argument("description"), !d.isEmpty {
                Text(d).font(.callout).foregroundStyle(.secondary)
            }
            // All of it, never clipped or scrolled: what would run is the
            // one thing this card must not hide.
            Text(subject)
                .font(.system(.callout, design: .monospaced))
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
                .background(Color.primary.opacity(0.05), in: .rect(cornerRadius: 6))
            // A write's risk is its content as much as its place: a hook, a
            // shell rc file.
            if call.name == "Write", let c = call.argument("content") {
                excerpt("Content", c)
            } else if call.name == "Edit" {
                if let o = call.argument("old_string") { excerpt("Replacing", o) }
                if let n = call.argument("new_string") { excerpt("With", n) }
            }
            VStack(alignment: .leading, spacing: 3) {
                Text(request.reasons.count == 1 ? "Why it asks" : "Why it asks (\(request.reasons.count))")
                    .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                ForEach(request.reasons, id: \.self) { r in
                    Label(r, systemImage: "smallcircle.filled.circle")
                        .font(.caption)
                        .labelStyle(.titleAndIcon)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            HStack(spacing: 8) {
                TextField("Reason for denying (optional; the model is told)", text: $reason)
                    .textFieldStyle(.roundedBorder)
                Button("Deny") {
                    let r = reason.trimmingCharacters(in: .whitespacesAndNewlines)
                    answer(.decline(reason: r.isEmpty ? nil : r))
                }
                .keyboardShortcut(.cancelAction)
                .help("The call does not run; the model is told, with your reason if you gave one.")
            }
            HStack {
                Spacer()
                Button("Allow for This Session") { answer(.allowForSession) }
                    .help("Runs it, and from now on runs calls flagged only for "
                          + (request.reasons.count == 1 ? "this reason" : "these reasons")
                          + " in this session without asking.")
                Button("Allow Once") { answer(.allow) }
                    .help("Runs this call; the next one like it asks again.")
            }
        }
        .padding(14)
        .background(tint.opacity(0.06), in: .rect(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(tint.opacity(0.45)))
    }

    private static let excerptLines = 60

    /// Up to `excerptLines` lines, and how many more there are -- said,
    /// never silently dropped.
    @ViewBuilder private func excerpt(_ label: String, _ text: String) -> some View {
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        VStack(alignment: .leading, spacing: 3) {
            Text(label).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            Text(lines.prefix(Self.excerptLines).joined(separator: "\n"))
                .font(.system(.caption, design: .monospaced))
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
                .background(Color.primary.opacity(0.04), in: .rect(cornerRadius: 6))
            if lines.count > Self.excerptLines {
                Text("… and \(lines.count - Self.excerptLines) more lines")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

/// Offered at 85% of the window, and when it is full (and done on its own
/// there unless auto_compact is off): continue the work in a
/// new session, seeded with this one's notes (spec 2.4).
struct SuccessorBanner: View {
    @Bindable var state: AppState

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: "arrow.triangle.branch")
            Text(message)
                .font(.caption)
            Spacer()
            Button("Continue with a Fresh Context") {
                if let id = state.selectedSessionID { state.continueInNewSession(id) }
            }
            .disabled(state.phase == .generating || state.notesInProgress != nil)
            .help("Brings this session's notes up to date and continues the conversation "
                  + "in a fresh context that starts from the notes. The text so far stays "
                  + "above a divider, read-only.")
        }
        .padding(.horizontal, 20).padding(.vertical, 6)
        .foregroundStyle(.orange)
        .background(Color.orange.opacity(0.07))
    }

    /// What happens next, so that the user knows whether to act.
    private var message: String {
        let full = state.contextFill >= 1
            || state.transcript.contains { if case .contextFull = $0.kind { return true }; return false }
        let percent = Int(state.contextFill * 100)
        let mark = state.continueMark
        if mark > 0 {
            if full {
                return "The context is full. Your next message continues this work below, "
                     + "in a fresh context that starts from the notes."
            }
            if state.contextFill >= mark {
                return "The context is \(percent)% used. Your next message continues this work below, "
                     + "in a fresh context that starts from the notes. No action is needed."
            }
            return "The context is \(percent)% used."
        }
        if full {
            return "The context is full, and it cannot take another message. "
                 + "Continue with a Fresh Context carries the notes."
        }
        return "The context is \(percent)% used. The context stops at 100%. "
             + "Continue with a Fresh Context carries the notes."
    }
}

/// The session's running notes, in a popover: what a successor would start
/// from, as of when they were last written.
struct NotesButton: View {
    let notes: String
    let at: Date?
    let tokens: Int?
    let inherited: Bool
    @State private var showing = false

    var body: some View {
        Button { showing.toggle() } label: {
            Label("Notes", systemImage: "note.text")
        }
        .help(inherited ? "The notes this session was started from."
                        : "This session's running notes -- what a fresh context would start from.")
        .popover(isPresented: $showing, arrowEdge: .bottom) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(inherited ? "Carried over from the earlier session" : "Running notes")
                        .font(.headline)
                    Spacer()
                    Button {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(notes, forType: .string)
                    } label: { Image(systemName: "doc.on.doc") }
                    .buttonStyle(.borderless).help("Copy")
                }
                if let at, !inherited {
                    Text("written \(at.formatted(.relative(presentation: .named)))"
                         + (tokens.map { ", covering \($0) tokens" } ?? ""))
                        .font(.caption).foregroundStyle(.secondary)
                }
                ScrollView {
                    MarkdownView(source: notes)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(width: 520, height: 420)
            }
            .padding(14)
        }
    }
}

/// A full context is the end of a session (PLAN.md 2.4), so how close it is
/// belongs on screen rather than in a log.
/// Decode rate while a turn is in flight.
///
/// Present only while something is generating. A rate that lingers after a turn
/// is a number about the past pretending to be about the present.
struct RateReadout: View {
    /// The turn's average.
    let rate: Double
    /// Over roughly the last second. Shown first because it is the number
    /// that answers "what is it doing NOW" -- the two diverge whenever the
    /// decode regime changes, sampled reasoning versus speculative answer.
    let instantaneous: Double
    let generated: Int
    /// What speed to expect from the model that is running -- ~6 tok/s and
    /// ~68 tok/s are both healthy, for different models.
    let speedNote: String
    /// When the turn was sent.
    var startedAt: Date? = nil

    // The readout shows the time since the turn was sent, in steps of 10
    // seconds.  A count that changes several times a second shows activity
    // and not progress.  The rates and the token count are in the tooltip.
    var body: some View {
        TimelineView(.periodic(from: startedAt ?? .now, by: 10)) { context in
            HStack(spacing: 4) {
                Image(systemName: "clock").font(.caption2)
                // No time is shown for the first 10 seconds.
                if let elapsed = Elapsed.text(from: startedAt ?? context.date, to: context.date) {
                    Text(elapsed).font(.caption).monospacedDigit()
                }
            }
        }
        .foregroundStyle(.secondary)
        .help(String(format: "%.1f tokens/s now, %.1f tokens/s over the turn, ", instantaneous, rate)
              + "\(generated) tokens generated this turn. " + speedNote)
    }
}

/// Elapsed time in words, in steps of 10 seconds.
enum Elapsed {
    /// Nil for the first 10 seconds: there is nothing to report yet.
    static func text(from start: Date, to now: Date) -> String? {
        let seconds = max(0, Int(now.timeIntervalSince(start))) / 10 * 10
        if seconds < 10 { return nil }
        if seconds < 60 { return "\(seconds) s" }
        let s = seconds % 60
        return s == 0 ? "\(seconds / 60) min" : "\(seconds / 60) min \(s) s"
    }
}

/// The reasoning effort this session is running at, and where it can be changed.
///
/// Changing it is free before the first message and impossible after, because
/// effort rewrites the system turn and the system turn is the prefix of
/// everything (PLAN.md 2.2). Rather than offer a control that silently costs a
/// full re-prefill, the menu is disabled once the session has evaluated
/// anything -- and says why -- while still setting the project's default so the
/// next session starts where you left it.
struct EffortControl: View {
    @Bindable var state: AppState

    private var current: ReasoningEffort { state.selectedSession?.effort ?? .medium }

    /// What a NEW session in this project would start at.
    ///
    /// Shown because choosing an effort sets it, and until this existed that
    /// was invisible: the checkmark tracks the session, so a change made on a
    /// session that had already started altered the project and displayed
    /// nothing at all. One pick, and every later session in the project
    /// silently started somewhere else.
    private var projectDefault: ReasoningEffort? {
        guard let rec = state.selectedSession else { return nil }
        return state.projects.first { $0.id == rec.projectID }.map(state.defaultEffort(for:))
    }

    var body: some View {
        if state.selectedSession != nil {
            Menu {
                ForEach(ReasoningEffort.allCases, id: \.self) { e in
                    Button {
                        state.setEffort(e)
                    } label: {
                        // Two different facts, so two different marks: the tick
                        // is what THIS session is running at and cannot change
                        // once it has started; the note is what the next one
                        // will start at.
                        if e == projectDefault, e != current {
                            Text("\(e.label) — default for new sessions")
                        } else if e == projectDefault {
                            Label("\(e.label) — default for new sessions",
                                  systemImage: "checkmark")
                        } else if e == current {
                            Label(e.label, systemImage: "checkmark")
                        } else {
                            Text(e.label)
                        }
                    }
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "brain").font(.caption2)
                    Text("effort \(current.label)").font(.caption)
                }
                .foregroundStyle(.secondary)
            }
            .menuStyle(.borderlessButton)
            .fixedSize()
            // Both branches say that the choice is sticky, because it is in
            // both. The changeable branch used to say only "changing it now is
            // free", which is true of the SESSION and quietly untrue of the
            // project -- one pick on a fresh session set every later session's
            // starting effort, with nothing on screen to say so.
            .help(state.canChangeEffort
                  ? "How long this model reasons before answering. Free to change now, "
                    + "because this session has not evaluated anything yet — and it also "
                    + "becomes the default for new sessions in this project."
                  : "This session is running at \(current.label). Effort rewrites the system "
                    + "prompt, which every later turn is built on, so it is fixed once a "
                    + "session starts. Choosing another sets the default for the next one, "
                    + "and leaves this session where it is.")
        }
    }
}

/// The boundary between two segments of a chain: where one context ended
/// and the next context began.  The text above the divider is on screen
/// only; the model has the notes.
struct SegmentDivider: View {
    let segment: SessionRecord
    let shown: Bool
    let show: (Bool) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Image(systemName: "arrow.triangle.branch")
                Text("Context continued here")
                    .font(.caption.weight(.semibold))
                Text("\(segment.tokenCount) tokens above")
                    .font(.caption.monospacedDigit()).foregroundStyle(.tertiary)
                Spacer()
                if let notes = segment.notes, !notes.isEmpty {
                    NotesButton(notes: notes, at: segment.notesAt, tokens: segment.notesTokens,
                                inherited: true)
                        .controlSize(.small)
                }
                Button(shown ? "Hide Earlier Text" : "Show Earlier Text") { show(!shown) }
                    .controlSize(.small)
            }
            Text("The model continued with its notes. It does not have the text above this line.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .frame(maxWidth: .infinity, alignment: .leading)
        .foregroundStyle(.secondary)
        .background(Color.secondary.opacity(0.07), in: .rect(cornerRadius: 6))
    }
}

struct ContextMeter: View {
    let used: Int
    let limit: Int
    /// The fill at which the session continues in a new session without
    /// the user acting (auto_compact).  0: the session never does.
    var mark: Double = 0

    private var fraction: Double { limit > 0 ? Double(used) / Double(limit) : 0 }

    /// The fill from which the meter is amber and the caption is shown: the
    /// mark, or 85% when there is no mark.
    private var warnAt: Double { mark > 0 ? mark : 0.85 }

    // Amber past the mark: a full window is the END of a session (PLAN.md
    // 2.4), not a degradation, so the warning has to arrive while there is
    // still room to act on it.
    private var tint: Color {
        if fraction < warnAt { return .accentColor }
        return fraction < max(0.95, warnAt) ? .orange : .red
    }

    /// What the fill leads to, shown from 15 points below `warnAt`.
    private var caption: String? {
        guard fraction >= warnAt - 0.15 else { return nil }
        let percent = Int((mark * 100).rounded())
        if mark > 0 {
            return fraction >= mark ? "continues below in a fresh context"
                                    : "continues in a fresh context at \(percent)%"
        }
        return "full at 100%: use Continue with a Fresh Context"
    }

    private var explanation: String {
        let percent = Int((mark * 100).rounded())
        return mark > 0
            ? "\(used) of \(limit) tokens used. At \(percent)% (the mark on the bar) the conversation "
              + "continues in a fresh context that starts from the notes. No action is needed. "
              + "The config session's auto_compact setting moves the mark."
            : "\(used) of \(limit) tokens used. A full context takes no more messages. "
              + "Continue with a Fresh Context carries the notes to a fresh context."
    }

    var body: some View {
        HStack(spacing: 6) {
            Text("context")
                .font(.caption).foregroundStyle(.secondary)
            ProgressView(value: min(fraction, 1))
                .frame(width: 90)
                .tint(tint)
                .overlay(alignment: .leading) {
                    // The mark: where the session continues in a new one.
                    if mark > 0, mark < 1 {
                        Rectangle().fill(Color.secondary)
                            .frame(width: 1.5, height: 9)
                            .offset(x: 90 * mark - 0.75)
                    }
                }
            Text("\(Int((fraction * 100).rounded()))%")
                .font(.caption).monospacedDigit().foregroundStyle(.secondary)
                .frame(minWidth: 30, alignment: .trailing)
            Text("\(used) / \(limit)")
                .font(.caption).monospacedDigit().foregroundStyle(.tertiary)
            if let caption {
                Text(caption)
                    .font(.caption).foregroundStyle(fraction >= warnAt ? .orange : .secondary)
                    .lineLimit(1)
            }
        }
        .help(explanation)
    }
}

/// PLAN.md 5.4: a determinate bar with real numbers and an ETA, not a spinner.
///
/// It lives in the window's footer rather than in the transcript. Prefill is a
/// property of what the engine is doing, not an event in the conversation:
/// putting it inline meant it scrolled with the text, appeared between a tool
/// call and its result, and left a permanent artefact in the log of a finished
/// turn. A footer is where a status that comes and goes belongs.
struct PrefillBar: View {
    let done: Int
    let total: Int
    /// What this prefill is for. A turn is reading the prompt; reopening a
    /// session is replaying one. Same work, same bar, and the wait is worth
    /// naming differently because the reasons a person waits are different.
    var label: String = "reading the prompt"
    /// Measured (AppState.prefillRate): this prefill's own pace once it has
    /// reported twice, else the last turn's.  Zero: no estimate shown.  A
    /// fixed rate was the 27B's on one machine, and wrong by 10x elsewhere.
    var tokensPerSecond: Double = 0

    private var remaining: Int { max(0, total - done) }

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "text.book.closed")
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(label)
                .font(.caption)
                .foregroundStyle(.secondary)
            ProgressView(value: Double(done), total: Double(max(total, 1)))
                .frame(maxWidth: 220)
            Text("\(done) / \(total)\(eta)")
                .font(.caption).monospacedDigit()
                .foregroundStyle(.secondary)
        }
    }

    private var eta: String {
        guard remaining > 60, tokensPerSecond > 0 else { return "" }
        let s = Double(remaining) / tokensPerSecond
        if s < 3 { return "" }
        return s < 90 ? String(format: " · about %.0fs left", s)
                      : String(format: " · about %.0f min left", s / 60)
    }
}

/// The window's footer: what the engine is doing, when it is doing something.
///
/// Deliberately absent when there is nothing to say. A status bar that is always
/// there is a status bar nobody reads, and the two things worth interrupting a
/// reader for -- a long prompt being read, and a session being rebuilt -- are
/// both transient.
struct StatusFooter: View {
    @Bindable var state: AppState

    /// Absent when there is nothing to say. A status bar that is always there
    /// is a status bar nobody reads, and the two things worth interrupting a
    /// reader for -- a long prompt being read, and a session being rebuilt --
    /// are both transient.
    private var isPrefilling: Bool {
        state.isTurnSelected && state.prefillTotal > 0 && state.prefillDone < state.prefillTotal
    }

    private var hasContext: Bool { state.contextLimit > 0 && state.contextUsed > 0 }

    private var isVisible: Bool {
        switch state.phase {
        case .opening, .loading: return true
        default: return isPrefilling || hasContext
        }
    }

    var body: some View {
        if isVisible {
            VStack(spacing: 0) {
                Divider()
                HStack(spacing: 16) {
                    content
                    Spacer(minLength: 12)
                    if state.isTurnSelected, state.tokensPerSecond > 0 {
                        RateReadout(rate: state.tokensPerSecond,
                                    instantaneous: state.instantaneousTokensPerSecond,
                                    generated: state.generatedThisTurn,
                                    speedNote: state.speedNote,
                                    startedAt: state.turnStartedAt)
                    }
                    EffortControl(state: state)
                    // Right-aligned and persistent, because it is state rather
                    // than an event: the transient messages come and go on the
                    // left, and this stays put so the eye knows where to find it.
                    if hasContext {
                        ContextMeter(used: state.contextUsed, limit: state.contextLimit,
                                     mark: state.continueMark)
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 6)
            }
            .background(.bar)
            .transition(.move(edge: .bottom).combined(with: .opacity))
        }
    }

    @ViewBuilder private var content: some View {
        switch state.phase {
        case .opening:
            // A rebuild IS a prefill -- `restore` reads whatever the checkpoint
            // covers and then evaluates the remainder, which is the same work,
            // reported through the same events. So once it starts reporting,
            // show the bar rather than a spinner that says nothing about how
            // long this will take.
            //
            // The spinner still has a job: it covers the part before the first
            // report -- the checkpoint read, which has no
            // denominator -- and the case where the checkpoint
            // covered everything and there is nothing left to prefill.
            if isPrefilling {
                PrefillBar(done: state.prefillDone, total: state.prefillTotal,
                           label: "rebuilding this session", tokensPerSecond: state.prefillRate)
            } else {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text("rebuilding this session — restoring what it already evaluated")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }

        case .loading(let what):
            HStack(spacing: 10) {
                ProgressView().controlSize(.small)
                Text(what)
                    .font(.caption).foregroundStyle(.secondary)
            }

        default:
            if isPrefilling {
                PrefillBar(done: state.prefillDone, total: state.prefillTotal,
                           tokensPerSecond: state.prefillRate)
            } else {
                EmptyView()
            }
        }
    }
}

// MARK: - Rows

/// The body of an opened row -- a call's arguments and result, a reasoning
/// block's text -- set in from the line that opened it, under a hairline that
/// says what it belongs to.
private struct Unfolded<Content: View>: View {
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 6) { content }
            .padding(.leading, 12)
            .overlay(alignment: .leading) {
                Rectangle().fill(Color.secondary.opacity(0.25)).frame(width: 1)
            }
            .padding(.leading, 3)     // under the middle of the line's marker
    }
}

/// Long plain text, drawn as one `Text` per 30 lines.
///
/// One `Text` that holds a whole reasoning block or a whole command output
/// is laid out and drawn as a unit: scrolling past it draws all of it, and
/// each streamed token lays out all of it again.  With one `Text` per 30
/// lines, a streamed token changes only the last piece, and the pieces that
/// did not change are not laid out again.
///
/// The stack is not lazy.  A lazy stack estimates the heights of the pieces
/// it has not built, and the transcript must not change height while it
/// scrolls (see the transcript's own stack).
///
/// A selection cannot span two pieces.
private struct ChunkedText: View {
    let text: String
    let font: Font

    static let linesPerChunk = 30

    /// The text in pieces of `linesPerChunk` lines.  Appending to the text
    /// changes only the last piece.
    static func chunks(of text: String) -> [String] {
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        return stride(from: 0, to: lines.count, by: linesPerChunk).map {
            lines[$0..<min($0 + linesPerChunk, lines.count)].joined(separator: "\n")
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(Array(Self.chunks(of: text).enumerated()), id: \.offset) { _, piece in
                Chunk(text: piece, font: font).equatable()
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// One piece.  Equatable, so a piece whose text did not change is not
    /// evaluated again.
    private struct Chunk: View, Equatable {
        let text: String
        let font: Font

        var body: some View {
            Text(text)
                .font(font)
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

/// Reasoning, collapsed by default.
///
/// Hand-rolled rather than a `DisclosureGroup`, which on macOS reserves
/// vertical padding under its label whether or not it is open. Stacked on the
/// transcript's own 16pt row spacing that left a caption-height row sitting in
/// roughly twice its own height of blank space, every turn -- and reasoning
/// appears before nearly every assistant message, so it read as a gap rather
/// than as a heading.
///
/// Collapsed, this is one dim line -- "Thought", and what it cost -- with no
/// icon and no chevron: it precedes nearly every reply, and anything louder
/// competes with the reply. The pointer over it is the affordance. Open, the
/// text is 6pt under it.
private struct ReasoningBlock: View {
    let text: String
    let tokens: Int?
    var isStreaming = false
    /// When the block began, for the elapsed time while it streams.
    var startedAt: Date? = nil
    @State private var expanded = false
    @State private var hovering = false

    /// While the block streams: the time since it began, in steps of 10
    /// seconds, and no token count.  Afterwards: the token count.
    @ViewBuilder private var title: some View {
        if isStreaming, let startedAt {
            TimelineView(.periodic(from: startedAt, by: 10)) { context in
                Text(Elapsed.text(from: startedAt, to: context.date).map { "Thinking · " + $0 } ?? "Thinking")
            }
        } else {
            Text([isStreaming ? "Thinking…" : "Thought",
                  tokens.map { "\($0) tokens" }].compactMap { $0 }.joined(separator: " · "))
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: expanded ? 6 : 0) {
            Button {
                withAnimation(.easeInOut(duration: 0.15)) { expanded.toggle() }
            } label: {
                HStack(spacing: 6) {
                    Text("∴").foregroundStyle(.tertiary)
                    // Tokens, not characters: tokens are what this cost, in
                    // time and in context. Characters are an artefact of the
                    // encoding. Older transcripts have no count and say so by
                    // omission.
                    title
                        .italic()
                        .monospacedDigit()
                    Image(systemName: "chevron.right")
                        .font(.caption2)
                        .rotationEffect(.degrees(expanded ? 90 : 0))
                        .opacity(hovering || expanded ? 1 : 0)
                    Spacer(minLength: 0)
                }
                .font(.caption)
                .foregroundStyle(hovering ? .primary : .secondary)
                .contentShape(.rect)     // the whole strip is the hit target
            }
            .buttonStyle(.plain)
            .onHover { hovering = $0 }

            if expanded {
                Unfolded {
                    ChunkedText(text: text, font: .system(.callout, design: .monospaced))
                }
            }
        }
    }
}

struct TranscriptRow: View {
    let item: TranscriptItem
    /// True only for the item currently being generated. Code blocks use it to
    /// decide whether an unhinted fence can be language-detected yet.
    var isStreaming: Bool = false
    /// Where a tool call without a result stands.
    var callState: ToolCard.CallState = .notRun

    var body: some View {
        switch item.kind {
        case .user(let t):
            HStack {
                Spacer(minLength: 60)
                Text(t)
                    .textSelection(.enabled)
                    .padding(.horizontal, 12).padding(.vertical, 8)
                    .background(Color.accentColor.opacity(0.14), in: .rect(cornerRadius: 10))
            }

        case .assistant(let t):
            // Markdown, because the model writes markdown (PLAN.md 5.6). User
            // turns, reasoning and tool results deliberately do not get this:
            // each would be claiming a formatting intent that is not in the
            // source.
            MarkdownView(source: t, isStreaming: isStreaming)

        case .reasoning(let t):
            // The model always reasons, so this is a first-class item with its
            // own affordance rather than an oddity to hide (PLAN.md 5.2).
            ReasoningBlock(text: t, tokens: item.tokens, isStreaming: isStreaming, startedAt: item.at)

        case .tool(let name, let args, let result):
            ToolCard(name: name, arguments: args, result: result, callState: callState)

        case .note(let n):
            Label(n, systemImage: "info.circle")
                .font(.caption).foregroundStyle(.secondary)

        case .contextFull(let used, let limit):
            Label("The context is full (\(used)/\(limit)). The work continues in a fresh context "
                  + "that starts from the notes.",
                  systemImage: "exclamationmark.octagon")
                .font(.callout).foregroundStyle(.orange)

        case .footer(let s):
            Text(footerText(s))
                .font(.caption).monospacedDigit().foregroundStyle(.tertiary)

        case .delegation(let model, let task, let log, let cost, let ended):
            DelegationCard(model: model, task: task, log: log,
                           costUSD: cost, ended: ended, state: nil)
        }
    }

    private func footerText(_ s: TurnStats) -> String {
        var parts: [String] = [
            "\(s.generatedTokens) tokens",
            "\(s.reasoningTokens) reasoning",
            String(format: "%.1f tok/s", s.tokensPerSecond),
            String(format: "prefill %d tok in %.1fs (%.0f tok/s)",
                   s.promptTokens, s.prefillSeconds, s.prefillTokensPerSecond),
        ]
        // Only when a head is loaded and it actually ran: "1.0 tok/round" on a
        // serial turn would be noise, not information.
        if s.specRounds > 0 {
            parts.append(String(format: "spec %.2f tok/round over %d",
                                s.tokensPerRound, s.specRounds))
        }
        if s.toolCalls > 0 { parts.append("\(s.toolCalls) tool calls") }
        if s.interrupted { parts.append("interrupted") }
        if s.hitBudget { parts.append("budget reached") }
        if s.hitStepCap { parts.append("step cap") }
        parts.append("ctx \(s.contextUsed)/\(s.contextLimit)")
        return parts.joined(separator: " · ")
    }
}

/// A call the model is still writing.
///
/// The markup of a call is never echoed -- it would bury whatever narration came
/// before it -- and a `Write` runs to hundreds of tokens, which at
/// ~6 tok/s is minutes. Without this the transcript shows nothing at all for the
/// longest stretch of many turns, and a person cannot tell a working model from
/// a wedged one.
///
/// It says only what can be known early and honestly: the function name and the
/// parameter keys, which arrive in the first few tokens, and a count that keeps
/// moving. The values are not shown, because the finished ToolCard shows them
/// and showing them twice would be worse than showing them once.
struct PendingCallRow: View {
    let name: String?
    let keys: [String]
    let tokens: Int

    var body: some View {
        // The line the finished ToolCard will be, so nothing jumps when the
        // call lands: its marker still turning, its summary not yet known.
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            ProgressView().controlSize(.mini).frame(width: 8)
            Text(name ?? "tool call")
                .font(.system(.caption, design: .monospaced).weight(.semibold))
                .foregroundStyle(name == nil ? .secondary : .primary)
            if !keys.isEmpty {
                Text(keys.joined(separator: " · "))
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            Spacer(minLength: 8)
            Text("writing")
                .font(.caption).foregroundStyle(.tertiary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        // The count changes several times a second, so it is in the tooltip.
        .help("\(tokens) tokens of the call written so far.")
    }
}

/// A tool call: one line until it is opened.
///
/// It was a card -- a filled box, the arguments on a second line, the first
/// three lines of the result under that -- and a turn that reads six files was
/// six of them, burying the two sentences the model wrote in between. The
/// transcript is the conversation; a call is a footnote to it until someone
/// wants to see it.
///
/// So, collapsed: a marker, the tool, and what the call was for -- the model's
/// own words when it gave some (Bash's `description`), else its arguments
/// elided to the line -- and at the far end how much came back. Nothing of the
/// result itself. Clicking anywhere on the line opens the whole call: every
/// argument in full (an Edit as its diff), then the result, cut at
/// `resultCut` lines with the rest one more click away.
struct ToolCard: View {
    let name: String
    let arguments: [String: String]
    let result: String?
    /// Where a call without a result stands.
    enum CallState { case running, queued, notRun }
    var callState: CallState = .notRun

    /// The call opened: its arguments and its result.
    @State private var expanded = false
    /// The result past its first `resultCut` lines.
    @State private var showAll = false
    @State private var hovering = false

    private static let resultCut = 12

    private var resultLines: [Substring] { (result ?? "").split(separator: "\n", omittingEmptySubsequences: false) }

    var body: some View {
        VStack(alignment: .leading, spacing: expanded ? 6 : 0) {
            Button {
                withAnimation(.easeInOut(duration: 0.15)) { expanded.toggle() }
            } label: {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    marker
                    Text(name)
                        .font(.system(.caption, design: .monospaced).weight(.semibold))
                    Text(purpose ?? argumentSummary)
                        .font(purpose == nil ? .system(.caption, design: .monospaced) : .caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                    Image(systemName: "chevron.right")
                        .font(.caption2).foregroundStyle(.secondary)
                        .rotationEffect(.degrees(expanded ? 90 : 0))
                        .opacity(hovering || expanded ? 1 : 0)
                    Spacer(minLength: 8)
                    if let outcome {
                        Text(outcome)
                            .font(.caption.monospacedDigit()).foregroundStyle(.tertiary)
                            .lineLimit(1).layoutPriority(1)
                    }
                }
                .contentShape(.rect)     // the whole line is the hit target
            }
            .buttonStyle(.plain)
            .onHover { hovering = $0 }
            .help(expanded ? "Hide the call" : "Show the whole call and its result")

            if expanded {
                Unfolded {
                    call
                    if let result, !result.isEmpty {
                        ChunkedText(text: showAll ? result
                                              : resultLines.prefix(Self.resultCut).joined(separator: "\n"),
                                    font: .system(.caption, design: .monospaced))
                        if resultLines.count > Self.resultCut {
                            Button(showAll ? "show less"
                                           : "\(resultLines.count - Self.resultCut) more lines") {
                                showAll.toggle()
                            }
                            .font(.caption).buttonStyle(.plain).foregroundStyle(.tint)
                        }
                    }
                }
            }
        }
    }

    /// Running, or done: the one thing about a call worth seeing from across
    /// the room.
    @ViewBuilder private var marker: some View {
        if result == nil, callState == .running {
            ProgressView().controlSize(.mini).frame(width: 8)
        } else if result == nil {
            // Queued behind the running call, or never run: an open ring.
            Circle().strokeBorder(Color.secondary.opacity(0.55), lineWidth: 1)
                .frame(width: 6, height: 6)
                .frame(width: 8)
                .alignmentGuide(.firstTextBaseline) { $0[.bottom] + 2.5 }
        } else {
            Circle().fill(Color.secondary.opacity(0.55)).frame(width: 6, height: 6)
                .frame(width: 8)
                .alignmentGuide(.firstTextBaseline) { $0[.bottom] + 2.5 }
        }
    }

    /// The call in full: every argument, whole, selectable.
    @ViewBuilder private var call: some View {
        if name == "Edit", let old = arguments["old_string"] ?? arguments["old"],
           let new = arguments["new_string"] ?? arguments["new"] {
            EditDiffView(path: arguments["file_path"] ?? arguments["path"] ?? "",
                         old: old, new: new,
                         replaceAll: arguments["replace_all"] == "true")
        } else {
            ForEach(shownArguments, id: \.key) { k, v in
                VStack(alignment: .leading, spacing: 2) {
                    if shownArguments.count > 1 || k != "command" {
                        Text(k).font(.caption2).foregroundStyle(.tertiary)
                    }
                    Text(v)
                        .font(.system(.caption, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(6)
                        .background(Color.secondary.opacity(0.08), in: .rect(cornerRadius: 4))
                }
            }
        }
    }

    /// What the call is for, in the model's words, if it said.
    private var purpose: String? {
        if name == UserQuestions.toolName {
            let n = UserQuestions.parse(ToolCall(name: name, arguments: arguments)).map(\.count)
            if case .success(let k) = n { return k == 1 ? "asked a question" : "asked \(k) questions" }
        }
        guard let d = arguments["description"]?.trimmingCharacters(in: .whitespacesAndNewlines),
              !d.isEmpty else { return nil }
        return d
    }

    /// Every argument but the description, which has its own place.
    private var shownArguments: [(key: String, value: String)] {
        arguments.filter { $0.key != "description" }.sorted { $0.key < $1.key }
    }

    /// The arguments on one line. A call with a single argument -- a path, a
    /// pattern, a command -- is that value; naming it would be noise.
    private var argumentSummary: String {
        let a = shownArguments
        if a.count == 1 { return oneLine(a[0].value) }
        return a.map { "\($0.key)=\(oneLine($0.value))" }.joined(separator: "  ")
    }

    /// How much came back, for the end of the line. Nothing while the call
    /// runs: the marker says that.
    private var outcome: String? {
        guard let result else {
            switch callState {
            case .running: return nil
            case .queued: return "queued"
            case .notRun: return "not run"
            }
        }
        if result.isEmpty { return "no output" }
        let n = resultLines.count - (result.hasSuffix("\n") ? 1 : 0)
        return n == 1 ? "1 line" : "\(n) lines"
    }

    private func oneLine(_ v: String) -> String {
        let first = v.split(separator: "\n", maxSplits: 1).first.map(String.init) ?? v
        return first.count > 72 ? String(first.prefix(72)) + "…" : first
    }
}

// MARK: - Composer

/// Shift-Return in the composer is a new line, where Return sends.
///
/// The field's own newline is Option-Return; Shift-Return is what chat boxes
/// have taught everyone.  SwiftUI's onKeyPress does not reliably see Return
/// while a TextField's field editor has it, so this watches the window's key
/// events instead -- only while the composer has focus -- and hands the field
/// editor the same action Option-Return would, which inserts at the cursor.
@MainActor
final class ShiftReturnNewline {
    var active = false
    private var monitor: Any?

    func install() {
        guard monitor == nil else { return }
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] e in
            guard let self, self.active,
                  e.keyCode == 36 || e.keyCode == 76,               // Return, keypad Enter
                  e.modifierFlags.intersection(.deviceIndependentFlagsMask) == .shift,
                  let editor = e.window?.firstResponder as? NSTextView, editor.isFieldEditor
            else { return e }
            editor.insertNewlineIgnoringFieldEditor(nil)
            return nil
        }
    }

    func remove() {
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
    }
}

struct Composer: View {
    @Bindable var state: AppState
    @FocusState private var focused: Bool
    @State private var shiftReturn = ShiftReturnNewline()

    var body: some View {
        HStack(alignment: .bottom, spacing: 8) {
            TextField("Ask about this project…", text: $state.draft, axis: .vertical)
                .lineLimit(1...6)
                .textFieldStyle(.plain)
                .padding(8)
                .background(Color.secondary.opacity(0.08), in: .rect(cornerRadius: 8))
                .onSubmit { state.send() }
                .focused($focused)
                .onChange(of: focused) { _, f in shiftReturn.active = f }
                .onAppear { shiftReturn.install() }
                .onDisappear { shiftReturn.remove() }
                .disabled(state.phase == .generating)

            if state.phase == .generating, !state.isTurnSelected {
                // One engine, one turn: this session waits for the other.
                Text("busy with “\(state.turnSessionTitle ?? "another session")”")
                    .font(.caption).foregroundStyle(.secondary)
                    .help("The model is working in another session. Select it to watch "
                          + "or stop the turn; this one can send when it finishes.")
            } else if state.phase == .generating {
                Button(role: .destructive) {
                    state.interrupt()
                } label: {
                    Label("Stop", systemImage: "stop.fill")
                }
                .keyboardShortcut(".", modifiers: .command)
            } else {
                Button {
                    state.send()
                } label: {
                    Label("Send", systemImage: "arrow.up.circle.fill")
                }
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(state.phase != .ready || state.draft.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(12)
    }
}


// MARK: - Delegation (spec §15.2)

/// The embedded sub-session: a transcript item with an inside. Live (state
/// non-nil) it streams, meters cost, and takes input -- the paid model is
/// steerable by the person paying. Completed, it renders the same card from
/// the transcript record, read-only.
struct DelegationCard: View {
    let model: String
    let task: String
    let log: String
    let costUSD: Double
    let ended: String?
    var waiting = false
    let state: AppState?

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: "arrow.up.forward.circle")
                    .foregroundStyle(ended == nil ? Color.accentColor : Color.secondary)
                Text(model).font(.caption.bold())
                if ended == nil { ProgressView().controlSize(.mini) }
                Spacer()
                Text(String(format: "$%.4f", costUSD))
                    .font(.caption).monospacedDigit()
                    .foregroundStyle(.secondary)
                    .help("What this delegation has cost so far. The budget "
                          + "stops the next request, never the one in flight.")
                if ended == nil, let state {
                    Button("Finish") { state.stopDelegation() }
                        .controlSize(.small)
                        .help("End the delegation now. Without a handoff from the "
                              + "delegate, its last message stands in for one.")
                }
            }
            Text(task).font(.caption).foregroundStyle(.secondary).lineLimit(3)
            Divider()
            if log.isEmpty && ended == nil {
                Text("waiting for the remote model…")
                    .font(.caption).foregroundStyle(.tertiary)
            } else {
                MarkdownView(source: log, isStreaming: ended == nil)
            }
            if let ended {
                Label(ended, systemImage: "flag.checkered")
                    .font(.caption2).foregroundStyle(.tertiary)
            } else if let state {
                if waiting {
                    Label("the delegate is waiting on you — reply below, or Finish to "
                          + "end the delegation",
                          systemImage: "hourglass")
                        .font(.caption2).foregroundStyle(.orange)
                }
                // The input INTO the delegation. Bound to its own draft, so
                // the composer below stays the local model's.
                HStack(spacing: 6) {
                    TextField("steer the remote model…",
                              text: Binding(get: { state.delegationDraft },
                                            set: { state.delegationDraft = $0
                                                   state.delegationTyping() }))
                        .textFieldStyle(.roundedBorder)
                        .font(.caption)
                        .onSubmit { state.sendToDelegation() }
                    Button("Send") { state.sendToDelegation() }
                        .controlSize(.small)
                        .disabled(state.delegationDraft.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            }
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.accentColor.opacity(0.06)))
        .overlay(RoundedRectangle(cornerRadius: 8)
            .stroke(ended == nil ? Color.accentColor.opacity(0.4) : Color.secondary.opacity(0.2)))
    }
}


// MARK: - Delegate (spec §15)

/// The user delegates without waiting for the local model to decide --
/// IDENTICAL to the model's own delegate tool: same remote agent, same
/// tools, same project, same budget. The answer additionally rides
/// along with the user's next message so the local model sees it.
struct DelegateSheet: View {
    @Bindable var state: AppState
    /// Prefilled so the common case is two clicks: with the conversation
    /// tail included by default, "continue" plus the context IS the brief --
    /// the remote model picks up exactly where the local one is stuck.
    @State private var task = "Continue with the task at hand."
    @State private var model: String = ""
    @State private var includeContext = true

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Delegate to a remote model").font(.headline)
            if state.phase == .generating {
                Label("the local model is mid-turn; delegating interrupts it",
                      systemImage: "exclamationmark.triangle")
                    .font(.caption).foregroundStyle(.orange)
            }
            TextEditor(text: $task)
                .font(.body)
                .frame(minHeight: 90)
                .overlay(RoundedRectangle(cornerRadius: 4).stroke(.quaternary))
                .overlay(alignment: .topLeading) {
                    if task.isEmpty {
                        Text("What should the remote model figure out?")
                            .foregroundStyle(.tertiary).padding(6)
                            .allowsHitTesting(false)
                    }
                }
            Text("Replace the default with specifics when you have them; with "
                 + "the conversation included below, \"continue\" is often enough.")
                .font(.caption2).foregroundStyle(.tertiary)
            Toggle("Include the recent conversation — the last message and "
                   + "everything the local model produced since, reasoning included",
                   isOn: $includeContext)
                .font(.caption)
            Picker("Model", selection: $model) {
                ForEach(state.delegationModels, id: \.self) { Text($0).tag($0) }
            }
            .pickerStyle(.menu)
            Text("The remote model works with the session's own tools on the "
                 + "same /work — watch and steer it as it goes. Its answer is "
                 + "also attached to your next message so the local model sees it.")
                .font(.caption2).foregroundStyle(.tertiary)
            HStack {
                Spacer()
                Button("Cancel") { state.showingDelegateSheet = false }
                Button("Delegate") {
                    state.startDelegation(task: task, model: model.isEmpty ? nil : model,
                                          includeContext: includeContext)
                    state.showingDelegateSheet = false
                }
                .keyboardShortcut(.defaultAction)
                .disabled(task.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(16)
        .frame(width: 480)
        .onAppear { model = state.delegationModels.first ?? "" }
    }
}
