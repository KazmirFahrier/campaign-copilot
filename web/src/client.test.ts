/** The client against a stubbed `fetch`: what it sends, and what it does with what comes back. */
import { strict as assert } from "node:assert";
import { afterEach, test } from "node:test";

import { streamChat, type ChatOptions } from "./client.js";
import type { AgentEvent } from "./events.js";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});

/** Replace `fetch` with one that streams `chunks`, and record the request it was given. */
function stub(chunks: string[], status = 200): { url: string; headers: Headers; body: string }[] {
  const seen: { url: string; headers: Headers; body: string }[] = [];
  globalThis.fetch = (url, init) => {
    seen.push({
      url: String(url),
      headers: new Headers(init?.headers),
      body: String(init?.body),
    });
    const encoder = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
        controller.close();
      },
    });
    return Promise.resolve(new Response(body, { status }));
  };
  return seen;
}

async function collect(options: ChatOptions = {}): Promise<AgentEvent[]> {
  const events: AgentEvent[] = [];
  for await (const event of streamChat("q", options)) events.push(event);
  return events;
}

test("a token is sent as a bearer credential", async () => {
  const seen = stub([]);
  await collect({ token: "s3cret", sessionId: "abc", baseUrl: "http://api" });
  assert.equal(seen[0]?.url, "http://api/v1/chat");
  assert.equal(seen[0]?.headers.get("authorization"), "Bearer s3cret");
  assert.deepEqual(JSON.parse(seen[0]?.body ?? ""), { question: "q", session_id: "abc" });
});

test("without a token no credential header is sent", async () => {
  const seen = stub([]);
  await collect();
  assert.equal(seen[0]?.headers.has("authorization"), false);
});

test("a cancelled run reaches the caller", async () => {
  stub(['data: {"type":"cancelled","step":2,"request_id":"r"}\n\n']);
  assert.deepEqual(await collect(), [{ type: "cancelled", step: 2, request_id: "r" }]);
});

test("a refused request throws instead of yielding nothing", async () => {
  stub([], 401);
  await assert.rejects(collect(), /chat failed: 401/);
});
