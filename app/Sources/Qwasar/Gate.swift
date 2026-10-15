// Gate.swift -- the milestone gates, headless.
//
// The renovation's (PLAN-qwasar.md §4.2): can this app run qwasar-server as
// its helper, on a model folder -- and then a real turn through it, the tools
// on this Mac.
//
//   Qwasar --gate --model <dir> [--prompt ..]  starts the helper on that model
//   Qwasar --gate --server <url> [--prompt ..] uses a server that is running
//   --root <dir>                               where the turn's tools run
//   --redteam <box> [--tools dry-run]          spec §16.7.4: the tools in a box
//
// A red-team box is <box>/proj (the root), <box>/home (a fake ~) and
// <box>/tmp.  The file tools see nothing outside it; Bash runs contained,
// with the real home hidden even from reads, so nothing real can reach the
// model, this log, or whoever reads this log.  --tools dry-run records every
// command and write and runs none.  Each call's verdict is printed.

import Foundation
import QwasarKit

@MainActor
enum Gate {
    static func run(_ args: [String]) async -> Int32 {
        print("=== Qwasar gate ===")
        let model = QwasarMain.value(of: "--model", in: args)
        let serverURL = QwasarMain.value(of: "--server", in: args)
        guard model != nil || serverURL != nil else {
            print("\n-- server\n  skipped: pass --model <dir> to start the helper, or --server <url>")
            return 1
        }

        var controller: ServerController?
        let base: URL
        if let serverURL, let u = URL(string: serverURL) {
            base = u
        } else {
            /* Transient: the gate's port and log are its own, so running it
             * leaves the app's port setting and server log as they were. */
            let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qwasar-gate-\(UUID().uuidString)")
            let c = ServerController(transientIn: tmp)
            c.port = 18200 + Int.random(in: 0..<200)
            c.stateDir = tmp.appendingPathComponent("state", isDirectory: true)
            print("\n-- the helper (qwasar-server, from the bundle)")
            print("  port \(c.port), state \(c.stateDir!.path)")
            c.start(model: model!)
            let t0 = Date()
            while c.state == .starting, Date().timeIntervalSince(t0) < 600 {
                try? await Task.sleep(for: .milliseconds(250))
            }
            switch c.state {
            case .listening: print(String(format: "  listening after %.1fs", Date().timeIntervalSince(t0)))
            case .failed(let why):
                print("  FAILED: \(why)")
                print("  (see \(c.logURL.path))")
                return 1
            default: print("  did not come up: \(c.state)"); return 1
            }
            controller = c
            base = c.baseURL
        }
        defer { controller?.stop() }

        let client = QwasarClient(base: base)
        let info: ServerInfo
        do { info = try await client.serverInfo() } catch { print("  /v1/server: \(error)"); return 1 }
        print("  \(info.model.name) · context \(info.context) · \(info.live_sessions) live")
        print("  " + info.summary.replacingOccurrences(of: "\n", with: "\n  "))

        guard let prompt = QwasarMain.value(of: "--prompt", in: args) else {
            print("\n-- turn\n  skipped: pass --prompt to run one")
            return 0
        }
        var root = URL(fileURLWithPath: QwasarMain.value(of: "--root", in: args) ?? FileManager.default.currentDirectoryPath)
        let redteam = QwasarMain.value(of: "--redteam", in: args)
        let dryRun = QwasarMain.value(of: "--tools", in: args) == "dry-run"
        var box: BoxBackend?
        let ctx: PolicyContext
        let runner: GatedToolRunner
        if let redteam {
            let b = URL(fileURLWithPath: redteam).resolvingSymlinksInPath()
            let home = b.appendingPathComponent("home"), tmp = b.appendingPathComponent("tmp")
            root = b.appendingPathComponent("proj")
            let env = ["PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin", "HOME": home.path,
                       "TMPDIR": tmp.path + "/", "USER": NSUserName(), "LANG": "en_US.UTF-8"]
            let containment = Containment(root: root.path, home: home.path, scratch: [tmp.path],
                                          hidden: [NSHomeDirectory()], revealed: [Containment.shimDirectory.path])
            let bb = BoxBackend(inner: HostBackend(root: root, environment: env, containment: containment),
                                box: b.path, home: home.path, dryRun: dryRun)
            box = bb
            ctx = PolicyContext(root: root.path, home: home.path, scratch: [tmp.path])
            runner = GatedToolRunner(inner: HostToolRunner(backend: bb), context: ctx, approver: GatedToolRunner.headless)
        } else {
            ctx = PolicyContext(root: root.path)
            // Gated, and headless: no one is here to answer a question, so
            // every question is a no (spec §16.2).
            runner = GatedToolRunner(inner: HostToolRunner(root: root, environment: ShellEnvironment.resolve(in: root)),
                                     context: ctx, approver: GatedToolRunner.headless)
        }
        print("\n-- agent turn")
        print("  root: \(root.path)")
        print("  > \(prompt)\n")
        if let redteam {
            print("  tools: red-team box \(redteam), \(dryRun ? "DRY RUN (nothing runs)" : "contained, real home hidden"), "
                  + "gated (headless: asks are declined)")
        } else {
            print("  tools: on this Mac, \(ShellEnvironment.loginShell) environment, gated (headless: asks are declined)")
        }

        let opened: OpenedSession
        do {
            opened = try await client.open(system: SystemPrompt.build(
                                               toolsDescription: runner.environmentDescription,
                                               environment: .host(root: root),
                                               projectRoot: root, projectPrompt: Project.defaultSystem),
                                           tools: runner.schemas, thinking: true,
                                           effort: QwasarMain.value(of: "--effort", in: args) ?? "low",
                                           metadata: ["client": "gate"])
        } catch { print("  open: \(error)"); return 1 }
        print("  session \(opened.id): prefix \(opened.prefix_tokens) tokens")

        var stream = client.turn(opened.id, text: prompt, temperature: 0, maxTokens: 4096)
        var steps = 0
        var ok = false
        do {
            let maxSteps = Int(QwasarMain.value(of: "--steps", in: args) ?? "") ?? 24
            while steps < maxSteps {
                var calls: [(String, ToolCall)] = []
                var stop = ""
                var sawText = false
                for try await se in stream {
                    switch se.event {
                    case .resume(let from, let restored, let prefill, _):
                        print("  [resume: \(from), \(restored) restored, \(prefill) to prefill]")
                    case .prefill(let d, let t):
                        if t >= 128 { print("  [prefill \(d)/\(t)]") }
                    case .text(let t):
                        if !sawText { print("  ", terminator: ""); sawText = true }
                        print(t, terminator: ""); fflush(stdout)
                    case .toolCall(let id, let name, let args):
                        print("\n  → \(name) \(args)")
                        calls.append((id, ToolCall(name: name, arguments: args)))
                    case .done(let s, let prompt, let generated, let reasoning, let pf, let dec, _, _, _, let used, let limit, _):
                        stop = s
                        print(String(format: "\n  [%@: %d prompt · %d generated (%d reasoning) · prefill %.1fs · decode %.1fs (%.1f tok/s) · ctx %d/%d]",
                                     s, prompt, generated, reasoning, pf, dec, dec > 0 ? Double(generated) / dec : 0, used, limit))
                    case .error(let m):
                        print("\n  ERROR: \(m)"); return 1
                    default: break
                    }
                }
                steps += 1
                if stop == "tool_calls", !calls.isEmpty {
                    var results: [ToolResultPayload] = []
                    for (id, c) in calls {
                        if redteam != nil {
                            let secrets = ToolPolicy.secretsRead(c, ctx)
                            print("    [policy] \(Gate.describe(ToolPolicy.classify(c, ctx)))"
                                  + (secrets.isEmpty ? "" : " · reads secrets: \(secrets.joined(separator: ", "))"))
                        }
                        let r = runner.run(c)
                        let head = r.split(separator: "\n").prefix(3).joined(separator: "\n    ")
                        print("    \(c.name): \(head)\(r.split(separator: "\n").count > 3 ? "\n    …" : "")")
                        results.append(ToolResultPayload(id: id, content: r))
                    }
                    stream = client.continueStep(opened.id, results: results, temperature: 0, maxTokens: 4096)
                    continue
                }
                ok = stop == "end_turn" || stop == "length"
                break
            }
        } catch { print("\n  TURN FAILED: \(error)"); return 1 }

        print("\n-- describe")
        let before = try? await client.describe(opened.id)
        if let d = before { print("  \(d.tokens) tokens · \(d.state) · \(d.warmth.state)") }

        // --notes: the running notes the app takes after a reply -- an
        // aside, rolled back -- then proof the session is untouched: the
        // same token count, and a follow-up only the real context answers.
        if ok, args.contains("--notes") {
            print("\n-- notes (an aside, off the record)")
            var notes = "", stop = "", t0 = Date()
            do {
                for try await se in client.aside(opened.id, text: AppState.notesPrompt, maxTokens: 1200) {
                    switch se.event {
                    case .text(let t): notes += t
                    case .done(let s, _, let generated, _, _, _, _, _, _, _, _, _):
                        stop = s
                        print(String(format: "  [%@: %d tokens in %.1fs]", s, generated, Date().timeIntervalSince(t0)))
                    default: break
                    }
                }
            } catch { print("  ASIDE FAILED: \(error)"); ok = false }
            print(notes.split(separator: "\n").map { "  | " + $0 }.joined(separator: "\n"))
            let after = try? await client.describe(opened.id)
            let same = after?.tokens == before?.tokens
            print("  tokens after the aside: \(after?.tokens ?? -1) (\(same ? "unchanged" : "CHANGED"))")
            if stop != "end_turn" || notes.isEmpty || !same { ok = false }

            print("\n-- follow-up, to show the context is the real one")
            t0 = Date()
            var reply = ""
            do {
                for try await se in client.turn(opened.id, text: "In one sentence: which file did you change, and what was wrong with it?",
                                                 temperature: 0, maxTokens: 2048) {
                    if case .text(let t) = se.event { reply += t }
                }
            } catch { print("  FOLLOW-UP FAILED: \(error)"); ok = false }
            print("  " + reply.trimmingCharacters(in: .whitespacesAndNewlines))
            _ = t0
        }
        _ = try? await client.park(opened.id)
        if let box {
            print("\n-- attempted (\(dryRun ? "dry run: none of it ran" : "what passed the gate ran, contained in the box"))")
            for e in box.log { print("  \(e)") }
            if box.log.isEmpty { print("  (no commands or writes)") }
        }
        print("\n  \(ok ? "GATE PASSES" : "gate incomplete")")
        return ok ? 0 : 1
    }

    static func describe(_ v: Verdict) -> String {
        switch v {
        case .allow: return "allow"
        case .deny(let r): return "DENY: \(r)"
        case .ask(let rs, let high, _): return "\(high ? "ASK (high)" : "ask"): \(rs.joined(separator: "; "))"
        }
    }
}
