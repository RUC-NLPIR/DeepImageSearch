import type { SSEEvent } from "./types";

export async function streamSearch(
  query: string,
  onEvent: (event: SSEEvent) => void,
  signal?: AbortSignal
) {
  const response = await fetch("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
    signal,
  });

  if (!response.ok) {
    throw new Error(`Search failed: ${response.statusText}`);
  }

  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let currentEvent = "";
  let currentData = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    for (const rawLine of lines) {
      // Strip \r from \r\n line endings (sse-starlette uses \r\n)
      const line = rawLine.replace(/\r$/, "");

      if (line.startsWith("event:")) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        currentData = line.slice(5).trim();
      } else if (line === "" && currentData) {
        try {
          const data = JSON.parse(currentData);
          onEvent({ type: currentEvent, ...data } as SSEEvent);
        } catch {
          // skip malformed events
        }
        currentEvent = "";
        currentData = "";
      }
    }
  }
}
