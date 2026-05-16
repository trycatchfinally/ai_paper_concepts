"""
Packer et al. (2023) — "MemGPT: Towards LLMs as Operating Systems"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from collections import deque
from typing import NamedTuple


# ── Memory Hierarchy ───────────────────────────────────────────────────────────

class MemoryTier:
    """OS-inspired two-tier memory hierarchy (§3, §1).

    Analogy: LLM context window ≈ physical RAM; external storage ≈ disk.
    The OS provides 'virtual memory' by paging between tiers; MemGPT provides
    'virtual context' by moving data between in-context and out-of-context stores.
    """
    MAIN_CONTEXT    = "main_context"     # paper: "in-context" — the LLM's prompt tokens (§3)
    EXTERNAL_CONTEXT = "external_context" # paper: "out-of-context" — must be explicitly paged in (§3)


# ── Main Context (in-context / prompt tokens) ─────────────────────────────────

@dataclass
class SystemInstructions:
    """Read-only static block at the front of main context (§3.1).

    Contains: MemGPT control-flow description, memory hierarchy usage guide,
    function schema with natural language descriptions.  Never modified at runtime.
    """
    text: str   # static prompt prefix


@dataclass
class WorkingContext:
    """Fixed-size read/write scratchpad inside main context (§3.1).

    Intended to store key facts about the user and the agent's persona.
    Only writable via explicit MemGPT function calls — not by raw generation.
    Maximum size is bounded (e.g. 2k tokens) to preserve space for FIFO queue.
    """
    max_tokens: int
    content:    str = ""

    def write(self, text: str) -> bool:
        """Returns False if the update would exceed the size limit."""
        if len(text.split()) > self.max_tokens:
            return False
        self.content = text
        return True


@dataclass
class FIFOQueue:
    """Rolling history of messages stored in main context (§3.1).

    Contains: user↔agent turns, system messages (memory pressure warnings),
    function call inputs/outputs.  Index 0 holds a recursive summary of evicted messages.
    When context approaches the warning threshold (e.g. 70%), the queue manager
    inserts a memory-pressure warning so the LLM can save important facts before flush.
    """
    max_messages:  int
    messages:      deque[str] = field(default_factory=deque)
    recursive_summary: str    = ""   # cumulative summary of all evicted messages

    def append(self, message: str) -> None:
        self.messages.append(message)

    def flush(self, evict_count: int) -> list[str]:
        """Evict oldest messages; update recursive_summary; return evicted list."""
        evicted: list[str] = []
        for _ in range(min(evict_count, len(self.messages))):
            evicted.append(self.messages.popleft())
        # In real MemGPT, an LLM call generates a new recursive summary here
        self.recursive_summary = f"<summary of {len(evicted)} evicted messages>"
        return evicted


# ── External Context (out-of-context / disk analogues) ────────────────────────

@dataclass
class RecallStorage:
    """Searchable database of all past conversation messages (§3.2).

    Every message appended to the FIFO queue is also written here.
    The LLM can retrieve messages from recall storage into the FIFO queue
    via the recall_memory_search function call — analogous to a page fault.
    """
    messages: list[tuple[int, str]] = field(default_factory=list)  # (timestamp, text)

    def append_message(self, timestamp: int, text: str) -> None:
        self.messages.append((timestamp, text))

    def search(self, query: str, page: int = 0, page_size: int = 5) -> list[str]:
        # stub: real implementation uses BM25 or embedding similarity
        return [text for _, text in self.messages[page * page_size:(page + 1) * page_size]]


@dataclass
class ArchivalStorage:
    """Arbitrary-length write/read database for unstructured text objects (§3.2).

    Used for persistent notes, document fragments, and information that
    does not fit in working context.  Analogous to disk storage in OS paging.
    """
    objects: list[str] = field(default_factory=list)

    def insert(self, text: str) -> int:
        self.objects.append(text)
        return len(self.objects) - 1

    def search(self, query: str, page: int = 0, page_size: int = 5) -> list[str]:
        # stub: real implementation uses BM25 or embedding search
        return self.objects[page * page_size:(page + 1) * page_size]


# ── Queue Manager ─────────────────────────────────────────────────────────────

@dataclass
class QueueManager:
    """Controls the FIFO queue, triggers LLM inference, and handles overflow (§3.2).

    Context overflow policy:
    - warning_threshold (e.g. 70%): insert memory-pressure system message
    - flush_threshold (e.g. 100%): evict ~50% of messages, generate new recursive summary
    """
    fifo:              FIFOQueue
    recall:            RecallStorage
    context_window:    int   # maximum token capacity of the underlying LLM
    warning_threshold: float = 0.70
    flush_threshold:   float = 1.00

    def receive_message(self, timestamp: int, text: str) -> None:
        self.fifo.append(text)
        self.recall.append_message(timestamp, text)
        tokens_used = sum(len(m.split()) for m in self.fifo.messages)
        capacity = tokens_used / self.context_window
        if capacity >= self.flush_threshold:
            evict_count = len(self.fifo.messages) // 2
            self.fifo.flush(evict_count)
        elif capacity >= self.warning_threshold:
            self.fifo.append("<system: memory pressure — approaching context limit>")


# ── Function Executor (completion tokens → side effects) ─────────────────────

class MemGPTFunction(NamedTuple):
    """A function that the LLM can invoke via structured output (§3.3).

    The LLM generates a JSON-like function call; the executor validates,
    runs it, appends the result back to the FIFO queue.
    Functions may include request_heartbeat=True to chain another inference
    cycle immediately (multi-step retrieval without a user turn).
    """
    name:       str    # e.g. "archival_memory_insert", "recall_memory_search"
    description: str   # natural language description in the system instructions
    schema:     str    # JSON schema for arguments


MEMGPT_FUNCTIONS: list[MemGPTFunction] = [
    MemGPTFunction(
        "archival_memory_insert",
        "Write a string to archival storage for long-term retention.",
        '{"text": "string"}',
    ),
    MemGPTFunction(
        "archival_memory_search",
        "Search archival storage by query string; returns paginated results.",
        '{"query": "string", "page": "int"}',
    ),
    MemGPTFunction(
        "recall_memory_search",
        "Search past conversation history; pages results into the FIFO queue.",
        '{"query": "string", "page": "int"}',
    ),
    MemGPTFunction(
        "core_memory_append",
        "Append text to the working context scratchpad.",
        '{"section": "string", "content": "string"}',
    ),
    MemGPTFunction(
        "core_memory_replace",
        "Replace a substring in working context with new text.",
        '{"section": "string", "old": "string", "new": "string"}',
    ),
]


# ── Control Flow: Heartbeat and Yield ─────────────────────────────────────────

@dataclass
class InferenceCycle:
    """One LLM forward pass and its result (§3.3, §1).

    After a function call, MemGPT can immediately trigger another inference
    cycle ('heartbeat') without waiting for the user.  This enables multi-hop
    retrieval: search → inspect result → search again → compose answer.
    To yield back to the user, the LLM generates 'send_message' without
    request_heartbeat.
    """
    input_tokens:       int
    output_text:        str
    function_call:      str | None  # parsed function name + args, or None
    request_heartbeat:  bool = False  # paper: "request_heartbeat=true" (§3.3, Fig.3)


# ── Evaluation Domains ────────────────────────────────────────────────────────

class EvalDomain:
    """Two domains where fixed-context LLMs severely underperform (§1, §4)."""
    DOCUMENT_QA   = "document_qa"      # documents exceed context; MemGPT can page in relevant chunks
    MULTI_SESSION = "multi_session_chat"  # long-term persona + user-fact retention across sessions


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_memory_hierarchy() -> None:
    # illustrates the two-tier structure: main context vs external context (§3)
    sys_instr   = SystemInstructions("You are MemGPT. Manage your own memory via function calls.")
    working     = WorkingContext(max_tokens=512)
    fifo        = FIFOQueue(max_messages=100)
    recall      = RecallStorage()
    archival    = ArchivalStorage()
    # user message enters fifo AND recall
    fifo.append("User: What is my favorite color?")
    recall.append_message(1, "User: What is my favorite color?")
    assert len(recall.messages) == 1
    assert sys_instr.text.startswith("You are")
    _ = working  # suppress unused warning


def test_example_queue_overflow_and_flush() -> None:
    # illustrates the flush policy when context fills up (§3.2)
    fifo = FIFOQueue(max_messages=200)
    for i in range(10):
        fifo.append(f"message {i}")
    evicted = fifo.flush(evict_count=5)
    assert len(evicted) == 5
    assert len(fifo.messages) == 5
    assert "<summary" in fifo.recursive_summary


def test_example_heartbeat_chain() -> None:
    # illustrates multi-step retrieval via request_heartbeat (§3.3, Fig.3)
    step1 = InferenceCycle(
        input_tokens=1024,
        output_text='archival_memory_search(query="user birthday")',
        function_call='archival_memory_search',
        request_heartbeat=True,   # triggers another LLM call immediately
    )
    step2 = InferenceCycle(
        input_tokens=1100,
        output_text='send_message(message="Your birthday is March 5th.")',
        function_call='send_message',
        request_heartbeat=False,  # yield back to user
    )
    assert step1.request_heartbeat
    assert not step2.request_heartbeat


def test_example_function_schema() -> None:
    # illustrates the set of memory-management functions available to the LLM (§3.3)
    names = {f.name for f in MEMGPT_FUNCTIONS}
    assert "archival_memory_insert" in names
    assert "recall_memory_search" in names
    assert "core_memory_append" in names
    assert len(MEMGPT_FUNCTIONS) == 5


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: document QA eval setup (§4.1) — benchmark-specific wrapper, not architecture
# uncovered: multi-session chat eval / human eval protocol (§4.2) — survey methodology
# uncovered: comparison to naive truncation / summarization baselines (§4, Table 2) — result tables
# uncovered: recursive summarization prompt details (§3.2) — illustrative text, not structure
# uncovered: pagination math for retrieval calls — implementation detail, not architectural concept
