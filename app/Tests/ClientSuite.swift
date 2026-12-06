// ClientSuite.swift -- the Session API's stream, decoded without a socket.
//
// SSEParser and APIEvent.decode are what stand between the server's bytes and
// the window's events; both are pure, so they are pinned here with the
// framing the server actually writes (API.md §5), including the two things a
// naive parser gets wrong: data split across lines, and events it does not
// know, which must be ignored rather than end the stream.

import Foundation
import QwasarKit

enum ClientSuite {
    static func run() -> Int {
        var f = 0
        var p = SSEParser()
        let lines = [
            "id: 1.1", "event: resume",
            "data: {\"from\": \"checkpoint\", \"restored\": 2214, \"prefill\": 9, \"prefix_cached\": true}",
            "",
            "id: 1.2", "event: text", "data: {\"text\":", "data: \"two lines\"}", "",
            ": a comment line", "",
            "id: 1.3", "event: brand_new_thing", "data: {\"x\": 1}", "",
            "id: 1.4", "event: tool_call",
            "data: {\"id\": \"c_1_1\", \"name\": \"write\", \"arguments\": {\"path\": \"a.c\", \"count\": 3, \"flag\": true}}",
            "",
            "id: 1.5", "event: done",
            "data: {\"stop\": \"tool_calls\", \"usage\": {\"prompt\": 9, \"generated\": 19, \"reasoning\": 5}, "
            + "\"timing\": {\"prefill_seconds\": 0.9, \"decode_seconds\": 0.3, \"first_token_seconds\": 1.0}, "
            + "\"speculation\": {\"rounds\": 0, \"committed\": 0}, \"context\": {\"used\": 2242, \"limit\": 262144}, "
            + "\"warmth\": {\"state\": \"live\", \"covered\": 2242}}",
            "",
        ]
        var events: [(String, APIEvent)] = []
        for l in lines {
            if let (id, name, data) = p.feed(line: l) { events.append((id, APIEvent.decode(name: name, data: data))) }
        }
        f += TestMain.check(events.count == 5, "five events out of the framing (\(events.count))")
        f += TestMain.check(events.map(\.0) == ["1.1", "1.2", "1.3", "1.4", "1.5"], "ids carried through")
        f += TestMain.check(events[0].1 == .resume(from: "checkpoint", restored: 2214, prefill: 9, prefixCached: true),
                            "resume decodes, prefix_cached included")
        f += TestMain.check(events[1].1 == .text("two lines"), "data lines join (with a newline, between JSON tokens)")
        f += TestMain.check(events[2].1 == .other("brand_new_thing"), "an unknown event is passed as other, not dropped")
        if case .toolCall(let id, let name, let args) = events[3].1 {
            f += TestMain.check(id == "c_1_1" && name == "write", "tool_call id and name")
            f += TestMain.check(args["path"] == "a.c", "a string argument is itself")
            f += TestMain.check(args["count"] == "3" && args["flag"] == "true", "JSON-typed arguments become their text")
        } else {
            f += TestMain.check(false, "tool_call decodes")
        }
        if case .done(let stop, let prompt, let gen, let reas, let pf, let dec, _, _, _, let used, let limit, let warmth) = events[4].1 {
            f += TestMain.check(stop == "tool_calls" && prompt == 9 && gen == 19 && reas == 5, "done usage")
            f += TestMain.check(pf == 0.9 && dec == 0.3 && used == 2242 && limit == 262144 && warmth == "live", "done timing, context, warmth")
        } else {
            f += TestMain.check(false, "done decodes")
        }
        f += TestMain.check(APIEvent.decode(name: "steered",
                                            data: #"{"thinking_capped": false, "thinking_looped": true, "locked_tokens": 212}"#)
                            == .steered(thinkingCapped: false, thinkingLooped: true, lockedTokens: 212),
                            "steered decodes")
        // M4's fields decode, and their absence (an older server) does too.
        let withDisk = #"{"id": "s_1", "tokens": 18335, "context": 262144, "prefix_tokens": 2214, "steps": 3, "state": "idle", "warmth": {"state": "warm", "covered": 18335, "estimate_seconds": 2.1}, "model": "qwen3.8-flash-next", "checkpoint_bytes": 719000000}"#
        let without = #"{"id": "s_2", "tokens": 10, "context": 4096, "prefix_tokens": 5, "steps": 0, "state": "idle", "warmth": {"state": "cold", "covered": 0}, "model": "qwen3.8-27b"}"#
        let a = try? JSONDecoder().decode(SessionInfo.self, from: Data(withDisk.utf8))
        let b = try? JSONDecoder().decode(SessionInfo.self, from: Data(without.utf8))
        f += TestMain.check(a?.checkpoint_bytes == 719_000_000 && a?.warmth.estimate_seconds == 2.1,
                            "a session's checkpoint size decodes")
        f += TestMain.check(b != nil && b?.checkpoint_bytes == nil, "a session without one decodes too")

        // A blank line with nothing pending is not an event.
        var q = SSEParser()
        f += TestMain.check(q.feed(line: "") == nil && q.feed(line: "event: x") == nil && q.feed(line: "") == nil,
                            "no data, no event")
        // The open body carries each tool schema byte for byte: the order
        // the model reads its tools in is the order they are declared in.
        if let body = try? QwasarClient.openBody(system: "s", tools: ToolSurface.coreSchemas, thinking: true,
                                                 effort: "xhigh", metadata: ["k": "v"]) {
            let text = String(decoding: body, as: UTF8.self)
            f += TestMain.check(ToolSurface.coreSchemas.allSatisfy { text.contains($0.trimmingCharacters(in: .whitespacesAndNewlines)) },
                                "tool schemas reach the server verbatim, in their declared key order")
            let o = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any]
            f += TestMain.check((o?["tools"] as? [Any])?.count == ToolSurface.coreSchemas.count && o?["effort"] as? String == "xhigh",
                                "and the body is JSON with every field")
        } else {
            f += TestMain.check(false, "the open body builds")
        }
        f += modelCatalog()
        return f
    }

    /// Which family a folder holds, from config.json as the engine reads it:
    /// the 9B and the 27B share a model_type and differ in width.
    static func modelCatalog() -> Int {
        var f = 0
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwasar-catalog-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        func folder(_ name: String, _ config: [String: Any]) -> String {
            let dir = root.appendingPathComponent(name)
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let data = try! JSONSerialization.data(withJSONObject: config)
            try? data.write(to: dir.appendingPathComponent("config.json"))
            return dir.path
        }
        let q4 = ["bits": 4, "group_size": 64, "mode": "affine"] as [String: Any]
        func qwen35(_ hidden: Int, _ q: [String: Any] = q4) -> [String: Any] {
            ["model_type": "qwen3_5", "quantization": q, "text_config": ["hidden_size": hidden]]
        }
        f += TestMain.check(ModelCatalog.family(of: folder("9b", qwen35(4096))) == .nineB,
                            "a qwen3_5 at width 4096 is the 9B")
        f += TestMain.check(ModelCatalog.family(of: folder("27b", qwen35(5120))) == .dense,
                            "a qwen3_5 at width 5120 is the 27B")
        f += TestMain.check(ModelCatalog.family(of: folder("4b", qwen35(2560))) == nil,
                            "an untested width is not offered")
        f += TestMain.check(ModelCatalog.family(of: folder("9b-8bit", qwen35(4096, ["bits": 8, "group_size": 64]))) == nil,
                            "an 8-bit 9B is refused, as the engine refuses it")
        f += TestMain.check(ModelCatalog.family(of: folder("flash", ["model_type": "qwen4_exp",
                                                                    "quantization": ["bits": 4, "group_size": 32]])) == .flashNext,
                            "qwen4_exp is Flash-Next")
        let q64 = ["bits": 4, "group_size": 64]
        f += TestMain.check(ModelCatalog.family(of: folder("qwen4", ["model_type": "qwen4_moe", "quantization": q64,
                                                                    "text_config": ["hidden_size": 2048]])) == .qwen4A3B,
                            "qwen4_moe at width 2048 is Qwen4 35B-A3B")
        f += TestMain.check(ModelCatalog.family(of: folder("qwen4-text", ["model_type": "qwen4_moe_text", "quantization": q64,
                                                                         "hidden_size": 2048])) == .qwen4A3B,
                            "a text-only qwen4_moe config keeps the width at the root")
        f += TestMain.check(ModelCatalog.family(of: folder("qwen4-other", ["model_type": "qwen4_moe", "quantization": q64,
                                                                          "text_config": ["hidden_size": 4096]])) == nil,
                            "a qwen4_moe at an untested width is not offered")
        f += TestMain.check(ModelFamily(modelID: "qwen4-35b-a3b") == .qwen4A3B,
                            "the server's id for Qwen4 35B-A3B maps back to it")
        f += TestMain.check(ModelFamily(modelID: "qwen3.5-9b") == .nineB,
                            "the server's id for the 9B maps back to it")
        f += TestMain.check(ModelFamily.allCases.first == .nineB, "the Model menu lists smallest first")
        // The gate's controller is transient: its port stays in memory and its
        // log in its own directory, so a gate run leaves the app's port setting
        // and server log alone.  The app's controller still keeps its port.
        // (This binary's defaults domain is its own, not the app's.)
        f += MainActor.assumeIsolated { () -> Int in
            var f = 0
            let d = UserDefaults.standard
            let saved = d.object(forKey: "port")
            d.set(4321, forKey: "port")
            let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qwasar-test-\(UUID().uuidString)")
            let gate = ServerController(transientIn: tmp)
            gate.port = 18301
            f += TestMain.check(gate.port == 18301, "a transient controller keeps the port it is given")
            f += TestMain.check(d.integer(forKey: "port") == 4321, "a transient controller's port leaves the setting alone")
            f += TestMain.check(gate.logURL.path.hasPrefix(tmp.path), "a transient controller logs where it was told")
            let app = ServerController()
            f += TestMain.check(app.port == 4321, "the app's controller reads the port setting")
            app.port = 23456
            f += TestMain.check(d.integer(forKey: "port") == 23456, "the app's controller keeps a port it is given")
            f += TestMain.check(app.logURL.path.hasSuffix("Library/Logs/Qwasar Server/server.log"),
                                "the app's controller logs where the app keeps its log")
            if let saved { d.set(saved, forKey: "port") } else { d.removeObject(forKey: "port") }
            return f
        }
        return f
    }
}
