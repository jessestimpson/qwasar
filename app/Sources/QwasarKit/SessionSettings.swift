// SessionSettings.swift -- session configuration, in three layers.
//
// PLAN.md 8.5. One overlay shape at every layer -- global, project, session --
// with every field optional, and one resolution rule: **field-wise, most
// specific non-nil wins** (session, then project, then global, then the
// built-in default). Nothing merges: a session that sets `agentModels`
// REPLACES the project's list rather than adding to it, because "replace" is
// a rule a person can predict from the value they typed, and "merge" is a
// rule they have to go and check.
//
// These were the sandbox's settings, when sessions could run their tools in a
// VM; the guest's own keys (memory, CPUs, network, fetch) went with it.  Old
// overlay JSON still decodes: the keys it no longer has are ignored.

import Foundation

/// One layer of configuration. All fields optional; nil means "this layer
/// has no opinion" and resolution falls through to the next.
public struct SettingsOverlay: Codable, Sendable, Equatable, Hashable {
    /// Bash's default timeout, seconds.
    public var toolTimeoutSeconds: Int?
    /// Delegation (spec §15): remote model ids `delegate` may use. Empty is
    /// an OPINION -- delegation explicitly off -- where nil is silence.
    /// (Swift property names keep the older `agent` prefix so stored overlay
    /// JSON continues to decode; the user-facing key is `delegate_models`.)
    public var agentModels: [String]?
    /// Ceiling per session, summed across its delegations, USD.
    public var agentBudgetUSD: Double?
    /// Ceiling per single delegation, USD.
    public var agentTurnBudgetUSD: Double?
    /// Top-n-sigma sampling (API.md §4.4): keep the tokens whose logit is
    /// within this many standard deviations of the largest.  0 is off -- an
    /// opinion, where nil is silence.
    public var topNSigma: Double?
    /// Reads and searches without an edit before the turn is reminded
    /// (ExplorationNudge); 0 is off.
    public var exploreNudgeAfter: Int?
    /// Reasoning tokens a step may spend before the server closes its
    /// thinking (API.md §4.4, sampling.thinking_budget); 0 is no cap.
    public var thinkingBudget: Int?
    /// Spec §16.6: whether calls the policy flags ask first.
    public var toolApproval: ToolApprovalMode?
    /// Spec §16.5: Bash under Seatbelt.  false is a person's choice for a
    /// project that cannot live with it.
    public var toolContainment: Bool?

    public init(toolTimeoutSeconds: Int? = nil, agentModels: [String]? = nil,
                agentBudgetUSD: Double? = nil, agentTurnBudgetUSD: Double? = nil,
                topNSigma: Double? = nil, exploreNudgeAfter: Int? = nil,
                thinkingBudget: Int? = nil, toolApproval: ToolApprovalMode? = nil,
                toolContainment: Bool? = nil) {
        self.toolTimeoutSeconds = toolTimeoutSeconds
        self.agentModels = agentModels
        self.agentBudgetUSD = agentBudgetUSD
        self.agentTurnBudgetUSD = agentTurnBudgetUSD
        self.topNSigma = topNSigma
        self.exploreNudgeAfter = exploreNudgeAfter
        self.thinkingBudget = thinkingBudget
        self.toolApproval = toolApproval
        self.toolContainment = toolContainment
    }

    public var isEmpty: Bool {
        toolTimeoutSeconds == nil && agentModels == nil && agentBudgetUSD == nil
            && agentTurnBudgetUSD == nil && topNSigma == nil && exploreNudgeAfter == nil
            && thinkingBudget == nil && toolApproval == nil && toolContainment == nil
    }
}

/// The keys a config session can address, with their parsing -- one place, so
/// the tool, the renderer and the tests agree on what exists.
public enum SettingsKey: String, CaseIterable, Sendable {
    case toolTimeoutSeconds = "tool_timeout_seconds"
    case agentModels = "delegate_models"
    case agentBudgetUSD = "delegate_budget_usd"
    case agentTurnBudgetUSD = "delegate_turn_budget_usd"
    case topNSigma = "top_n_sigma"
    case exploreNudgeAfter = "explore_nudge_after"
    case thinkingBudget = "thinking_budget"
    case toolApproval = "tool_approval"
    case toolContainment = "tool_containment"

    public var doc: String {
        switch self {
        case .toolTimeoutSeconds: return "Bash's default timeout, seconds (default 180)"
        case .agentModels:
            return "remote model ids `delegate` may use (spec §15); comma-separated, empty string for explicitly OFF"
        case .agentBudgetUSD: return "delegation ceiling per session, USD (default 5.00)"
        case .agentTurnBudgetUSD: return "delegation ceiling per single delegation, USD (default 1.00)"
        case .topNSigma:
            return "top-n-sigma sampling: keep only tokens whose logit is within n standard deviations of the top one, "
                + "the same tokens at any temperature; 0 is off (default), 1 is the paper's suggestion"
        case .exploreNudgeAfter:
            return "reads and searches (Read, Grep, Glob) without an edit before a turn is reminded to act, "
                + "and between reminders; 0 is off (default 10)"
        case .thinkingBudget:
            return "reasoning tokens a step may spend before the server closes its thinking and the model "
                + "acts on what it has; 0 is no cap (default), 2048-4096 is a reasonable start"
        case .toolApproval:
            return "ask (default): calls that read or write outside the project, and commands that delete, use the network, rewrite "
                + "git history, install software, or are unrecognised show the user a card first; trusted: they run "
                + "without asking. Catastrophic commands are refused either way"
        case .toolContainment:
            return "off (default): commands run unconfined, as the user, with the network -- and then any "
                + "allowed command, a build included, can reach the network unseen, so the secrets tripwire "
                + "does not cover what leaves; on: Bash runs in a sandbox that can write only the project, temp "
                + "directories and toolchain caches, with no network unless an approved command needs it"
        }
    }

    /// Applies a textual value to `overlay`, or says why it cannot.
    public func set(_ value: String, on overlay: inout SettingsOverlay) -> String? {
        switch self {
        case .toolTimeoutSeconds:
            guard let n = Int(value.trimmingCharacters(in: .whitespaces)), (10...3600).contains(n) else {
                return "tool_timeout_seconds needs an integer in 10...3600"
            }
            overlay.toolTimeoutSeconds = n
        case .agentModels:
            let ids = value.split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
            overlay.agentModels = ids                // [] = explicitly off
        case .agentBudgetUSD:
            guard let d = Double(value.trimmingCharacters(in: .whitespaces)),
                  (0...1000).contains(d) else { return "delegate_budget_usd needs a number in 0...1000" }
            overlay.agentBudgetUSD = d
        case .agentTurnBudgetUSD:
            guard let d = Double(value.trimmingCharacters(in: .whitespaces)),
                  (0...1000).contains(d) else { return "delegate_turn_budget_usd needs a number in 0...1000" }
            overlay.agentTurnBudgetUSD = d
        case .topNSigma:
            guard let d = Double(value.trimmingCharacters(in: .whitespaces)),
                  (0...10).contains(d) else { return "top_n_sigma needs a number in 0...10 (0 is off)" }
            overlay.topNSigma = d
        case .exploreNudgeAfter:
            guard let n = Int(value.trimmingCharacters(in: .whitespaces)), (0...200).contains(n) else {
                return "explore_nudge_after needs an integer in 0...200 (0 is off)"
            }
            overlay.exploreNudgeAfter = n
        case .thinkingBudget:
            guard let n = Int(value.trimmingCharacters(in: .whitespaces)),
                  n == 0 || (256...65536).contains(n) else {
                return "thinking_budget needs 0 (no cap) or an integer in 256...65536"
            }
            overlay.thinkingBudget = n
        case .toolApproval:
            guard let m = ToolApprovalMode(rawValue: value.trimmingCharacters(in: .whitespaces).lowercased()) else {
                return "tool_approval is ask or trusted"
            }
            overlay.toolApproval = m
        case .toolContainment:
            switch value.trimmingCharacters(in: .whitespaces).lowercased() {
            case "on", "true", "yes": overlay.toolContainment = true
            case "off", "false", "no": overlay.toolContainment = false
            default: return "tool_containment is on or off"
            }
        }
        return nil
    }

    public func clear(on overlay: inout SettingsOverlay) {
        switch self {
        case .toolTimeoutSeconds: overlay.toolTimeoutSeconds = nil
        case .agentModels: overlay.agentModels = nil
        case .agentBudgetUSD: overlay.agentBudgetUSD = nil
        case .agentTurnBudgetUSD: overlay.agentTurnBudgetUSD = nil
        case .topNSigma: overlay.topNSigma = nil
        case .exploreNudgeAfter: overlay.exploreNudgeAfter = nil
        case .thinkingBudget: overlay.thinkingBudget = nil
        case .toolApproval: overlay.toolApproval = nil
        case .toolContainment: overlay.toolContainment = nil
        }
    }

    public func value(in overlay: SettingsOverlay) -> String? {
        switch self {
        case .toolTimeoutSeconds: return overlay.toolTimeoutSeconds.map(String.init)
        case .agentModels: return overlay.agentModels.map { $0.isEmpty ? "(explicitly off)" : $0.joined(separator: ", ") }
        case .agentBudgetUSD: return overlay.agentBudgetUSD.map { String(format: "%.2f", $0) }
        case .agentTurnBudgetUSD: return overlay.agentTurnBudgetUSD.map { String(format: "%.2f", $0) }
        case .topNSigma: return overlay.topNSigma.map { String(format: "%g", $0) }
        case .exploreNudgeAfter: return overlay.exploreNudgeAfter.map(String.init)
        case .thinkingBudget: return overlay.thinkingBudget.map(String.init)
        case .toolApproval: return overlay.toolApproval?.rawValue
        case .toolContainment: return overlay.toolContainment.map { $0 ? "on" : "off" }
        }
    }
}

/// The resolved settings a session actually runs with, and where each field
/// came from -- provenance is what makes the overlay model inspectable rather
/// than something the user reverse-engineers from behaviour.
public struct SessionSettings: Sendable, Equatable {
    public var toolTimeoutSeconds: Int
    public var agentModels: [String]
    public var agentBudgetUSD: Double
    public var agentTurnBudgetUSD: Double
    /// 0 = off: the model's own sampling, as before this setting existed.
    public var topNSigma: Double
    public var exploreNudgeAfter: Int
    public var thinkingBudget: Int
    public var toolApproval: ToolApprovalMode
    public var toolContainment: Bool

    public static let defaults = SessionSettings(toolTimeoutSeconds: 180,
                                                 agentModels: [],
                                                 agentBudgetUSD: 5.0,
                                                 agentTurnBudgetUSD: 1.0,
                                                 topNSigma: 0,
                                                 exploreNudgeAfter: 10,
                                                 thinkingBudget: 0,
                                                 toolApproval: .ask,
                                                 toolContainment: false)

    public enum Layer: String, Sendable { case session, project, global, builtin = "built-in" }

    /// Field-wise: session, then project, then global, then the default.
    public static func resolve(global: SettingsOverlay?, project: SettingsOverlay?,
                               session: SettingsOverlay?) -> SessionSettings {
        func pick<T>(_ path: (SettingsOverlay) -> T?, _ fallback: T) -> T {
            session.flatMap(path) ?? project.flatMap(path) ?? global.flatMap(path) ?? fallback
        }
        return SessionSettings(
            toolTimeoutSeconds: pick({ $0.toolTimeoutSeconds }, defaults.toolTimeoutSeconds),
            agentModels: pick({ $0.agentModels }, defaults.agentModels),
            agentBudgetUSD: pick({ $0.agentBudgetUSD }, defaults.agentBudgetUSD),
            agentTurnBudgetUSD: pick({ $0.agentTurnBudgetUSD }, defaults.agentTurnBudgetUSD),
            topNSigma: pick({ $0.topNSigma }, defaults.topNSigma),
            exploreNudgeAfter: pick({ $0.exploreNudgeAfter }, defaults.exploreNudgeAfter),
            thinkingBudget: pick({ $0.thinkingBudget }, defaults.thinkingBudget),
            toolApproval: pick({ $0.toolApproval }, defaults.toolApproval),
            toolContainment: pick({ $0.toolContainment }, defaults.toolContainment))
    }

    /// Which layer decided `key`, for display.
    public static func provenance(of key: SettingsKey, global: SettingsOverlay?,
                                  project: SettingsOverlay?,
                                  session: SettingsOverlay?) -> Layer {
        if let s = session, key.value(in: s) != nil { return .session }
        if let p = project, key.value(in: p) != nil { return .project }
        if let g = global, key.value(in: g) != nil { return .global }
        return .builtin
    }
}
