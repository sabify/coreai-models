#if canImport(CoreAI)
// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Synchronization
import Tokenizers

/// Single-owner handle wrapping a `ConstrainedGenerationSession`.
///
/// Not thread-safe — ownership transfers between the engine cache and the
/// active generation task via the checkout/checkin pattern. Only one task
/// holds the handle at a time; concurrent access is a programming error.
package final class ConstrainedSessionHandle: @unchecked Sendable {
    /// What the session was built for, read from the session itself. A cached handle is reused only
    /// for a request with an equal key.
    let key: ConstrainedSessionKey

    /// Tokenizer used for jump-forward string encoding.
    private let tokenizer: any Tokenizer

    private var _session: ConstrainedGenerationSession

    init(session: consuming ConstrainedGenerationSession, tokenizer: any Tokenizer) {
        self.key = ConstrainedSessionKey(
            schema: session.schema, maxWhitespaceCount: session.maxWhitespaceCount,
            stopTokenIds: session.stopTokenIds, vocabularySize: session.vocabularySize)
        self.tokenizer = tokenizer
        self._session = session
    }

    var isTerminated: Bool { _session.isTerminated }

    var vocabularySize: Int { _session.vocabularySize }

    /// The next position's bitmask, or nil once the grammar is done (see
    /// ``ConstrainedGenerationSession/nextTokenBitmask()``).
    func nextTokenBitmask() -> [Int32]? { _session.nextTokenBitmask() }

    func acceptToken(_ token: Int32) -> Bool {
        _session.acceptToken(token)
    }

    func fillBitmask(into ptr: UnsafeMutablePointer<Int32>) -> ConstrainedGenerationSession.BitmaskResult {
        _session.fillBitmask(into: ptr)
    }

    func reset() { _session.reset() }

    @discardableResult
    func rollback(_ numTokens: Int = 1) -> Bool { _session.rollback(numTokens) }

    func findJumpForwardString() -> String? {
        _session.findJumpForwardString()
    }

    /// Decode a sequence of token IDs back into a string using the stored tokenizer.
    func decodeTokens(_ tokens: [Int32]) -> String {
        tokenizer.decode(tokens: tokens.map(Int.init))
    }

    /// Tokenize a string for jump-forward injection. Uses the stored tokenizer
    /// without adding special tokens.
    func tokenizeForJumpForward(_ string: String) -> [Int32] {
        tokenizer.encode(text: string).map(Int32.init)
    }
}

/// Everything a grammar session is built from. Sessions with equal keys accept the same tokens, so one
/// can be reset and reused for the other's request.
///
/// Stop tokens count: a request's single-token `stop` strings are among them, and they decide where
/// the grammar may end. They compare as a set.
package struct ConstrainedSessionKey: Hashable, Sendable {
    let schema: String
    let maxWhitespaceCount: Int?
    /// Sorted, without repeats; nil for xgrammar's defaults.
    let stopTokenIds: [Int32]?
    let vocabularySize: Int

    package init(schema: String, maxWhitespaceCount: Int?, stopTokenIds: [Int32]?, vocabularySize: Int) {
        self.schema = schema
        self.maxWhitespaceCount = maxWhitespaceCount
        self.stopTokenIds = stopTokenIds.map { Array(Set($0)).sorted() }
        self.vocabularySize = vocabularySize
    }
}

/// Grammar sessions an engine keeps between requests, so a schema is compiled
/// once per loaded model rather than once per request. Building one rebuilds
/// the tokenizer's grammar view of the whole vocabulary and compiles the schema
/// against it, which took longer than reading the prompt.
package final class ConstrainedSessionCache: Sendable {
    /// Requests alternate between a few schemas (a reader's extraction and
    /// judgment), not dozens.
    static let capacity = 4

    private let entries = Mutex<[ConstrainedSessionHandle]>([])

    package init() {}

    /// A session built for `key`, reset to its start, or nil.
    package func take(_ key: ConstrainedSessionKey) -> ConstrainedSessionHandle? {
        let handle = entries.withLock { entries -> ConstrainedSessionHandle? in
            guard let index = entries.firstIndex(where: { $0.key == key }) else { return nil }
            return entries.remove(at: index)
        }
        handle?.reset()
        return handle
    }

    /// Keeps `handle` for the next request, dropping the least recently stored.
    package func store(_ handle: ConstrainedSessionHandle) {
        entries.withLock { entries in
            entries.removeAll { $0 === handle }
            entries.append(handle)
            if entries.count > Self.capacity { entries.removeFirst(entries.count - Self.capacity) }
        }
    }

    /// Moves every session `other` holds into this cache, oldest first, leaving `other` empty.
    package func adopt(_ other: ConstrainedSessionCache) {
        let moved = other.entries.withLock { entries in
            defer { entries = [] }
            return entries
        }
        for handle in moved { store(handle) }
    }
}

/// An engine that keeps grammar sessions between requests.
package protocol ConstrainedSessionCaching: AnyObject {
    var constrainedSessions: ConstrainedSessionCache { get }
}

/// An engine that returns the logits after each of several new tokens from one
/// step, so a draft of the tokens the grammar forces is checked in one read.
package protocol LogitRowReading: AnyObject, Sendable {
    /// How many new tokens after `processed` one step reads on the rung a single
    /// new token is read with.
    func tokensPerStep(after processed: Int) -> Int

    /// Reads `input` from the prefix it shares with the engine's history and
    /// returns the logits after each of its last `rowCount` tokens, in order.
    func readLogitRows(_ input: [Int32], rowCount: Int) async throws -> [[LogitsScalarType]]
}
#endif
