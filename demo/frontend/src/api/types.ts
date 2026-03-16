export type SSEEvent =
  | { type: "search_start"; query: string; totalPhotos: number }
  | { type: "reasoning"; text: string; turnNumber: number }
  | { type: "reasoning_delta"; text: string; turnNumber: number }
  | { type: "tool_call"; tool: string; args: Record<string, unknown>; label: string }
  | { type: "tool_result"; tool: string; summary: string; isError?: boolean }
  | { type: "photos"; photoIds: string[]; scores?: [string, number][] | null; context: "search" | "view" | "filter" }
  | { type: "result"; photoIds: string[]; explanation: string }
  | { type: "error"; message: string }
  | { type: "done" };

export interface Step {
  id: string;
  label: string;
  tool?: string;
  summary: string;
  reasoning: string;
  toolArgs?: Record<string, unknown>;
  photoIds: string[];
  scores?: [string, number][] | null;
  context?: "search" | "view" | "filter";
  status: "active" | "complete";
  isError?: boolean;
}

export interface AppInfo {
  photoCount: number;
  mockMode: boolean;
  agent: string;
  photoIds: string[];
}

export type SearchStatus = "idle" | "searching" | "done" | "error";

export interface LibraryPhoto {
  id: string;
  time: string;
  address: string;
}

export interface DateGroup {
  date: string;
  location: string;
  photos: LibraryPhoto[];
}

export interface LibraryResponse {
  groups: DateGroup[];
  nextCursor: string | null;
  totalPhotos: number;
}
