// Notifier.swift -- system notifications for the moments a turn needs the
// user or has ended, so that the user does not have to watch a turn.
//
// A notification is posted only while the app is not the active app.  The
// first post asks for permission; a refusal makes every post a no-op.

import AppKit
import UserNotifications

@MainActor
enum Notifier {
    private static var asked = false

    /// Posts a notification with `title` and `body`.  A later post with the
    /// same `id` replaces the earlier one.
    static func post(_ title: String, _ body: String, id: String) {
        // UNUserNotificationCenter needs a bundle; the tests have none.
        guard Bundle.main.bundleIdentifier != nil, !NSApp.isActive else { return }
        if asked { deliver(title, body, id); return }
        asked = true
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { granted, _ in
            if granted { deliver(title, body, id) }
        }
    }

    nonisolated private static func deliver(_ title: String, _ body: String, _ id: String) {
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = body
        UNUserNotificationCenter.current()
            .add(UNNotificationRequest(identifier: id, content: content, trigger: nil))
    }
}
