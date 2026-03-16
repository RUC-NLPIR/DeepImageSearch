import { create } from "zustand";
import type { Step, SearchStatus, AppInfo, SSEEvent } from "../api/types";
import { streamSearch } from "../api/sse";

interface SearchState {
  status: SearchStatus;
  query: string;
  steps: Step[];
  /** All photo IDs currently visible in the grid */
  visiblePhotoIds: string[];
  /** Final result photo IDs */
  resultPhotoIds: string[];
  resultExplanation: string;
  errorMessage: string;
  lightboxPhotoId: string | null;
  darkMode: boolean;
  appInfo: AppInfo | null;
  searchStartTime: number | null;
  searchDuration: number | null;

  fetchInfo: () => Promise<void>;
  search: (query: string) => Promise<void>;
  abort: () => void;
  reset: () => void;
  setLightbox: (id: string | null) => void;
  toggleDarkMode: () => void;
  handleEvent: (event: SSEEvent) => void;
}

let stepCounter = 0;
let abortController: AbortController | null = null;

export const useSearchStore = create<SearchState>((set, get) => ({
  status: "idle",
  query: "",
  steps: [],
  visiblePhotoIds: [],
  resultPhotoIds: [],
  resultExplanation: "",
  errorMessage: "",
  lightboxPhotoId: null,
  darkMode: window.matchMedia("(prefers-color-scheme: dark)").matches,
  appInfo: null,
  searchStartTime: null,
  searchDuration: null,

  fetchInfo: async () => {
    try {
      const res = await fetch("/api/info");
      const data = await res.json();
      set({ appInfo: data });
    } catch {
      // ignore
    }
  },

  search: async (query: string) => {
    // Abort any in-flight search
    if (abortController) abortController.abort();
    abortController = new AbortController();

    stepCounter = 0;
    set({
      status: "searching",
      query,
      steps: [],
      visiblePhotoIds: [],
      resultPhotoIds: [],
      resultExplanation: "",
      errorMessage: "",
      searchStartTime: Date.now(),
      searchDuration: null,
    });

    try {
      await streamSearch(query, get().handleEvent, abortController.signal);
    } catch (err) {
      if (err instanceof Error && err.name !== "AbortError") {
        set({ status: "error", errorMessage: err.message });
      }
    } finally {
      abortController = null;
    }
  },

  abort: () => {
    if (abortController) {
      abortController.abort();
      abortController = null;
    }
  },

  reset: () => {
    // Abort in-flight search when resetting
    if (abortController) {
      abortController.abort();
      abortController = null;
    }
    stepCounter = 0;
    set({
      status: "idle",
      query: "",
      steps: [],
      visiblePhotoIds: [],
      resultPhotoIds: [],
      resultExplanation: "",
      errorMessage: "",
      lightboxPhotoId: null,
      searchStartTime: null,
      searchDuration: null,
    });
  },

  setLightbox: (id) => set({ lightboxPhotoId: id }),

  toggleDarkMode: () => {
    set((s) => {
      const next = !s.darkMode;
      document.documentElement.classList.toggle("dark", next);
      return { darkMode: next };
    });
  },

  handleEvent: (event: SSEEvent) => {
    const state = get();

    switch (event.type) {
      case "search_start": {
        // Create an initial "thinking" step immediately so users see activity right away
        stepCounter++;
        set({
          query: event.query,
          steps: [{
            id: `step-${stepCounter}`,
            label: "Thinking...",
            summary: "",
            reasoning: "",
            photoIds: [],
            status: "active",
          }],
        });
        break;
      }

      case "reasoning": {
        // Mark previous steps complete
        const updatedSteps = state.steps.map((s) => ({
          ...s,
          status: "complete" as const,
        }));
        stepCounter++;
        const newStep: Step = {
          id: `step-${stepCounter}`,
          label: "Thinking...",
          summary: "",
          reasoning: event.text,
          photoIds: [],
          status: "active",
        };
        set({ steps: [...updatedSteps, newStep] });
        break;
      }

      case "reasoning_delta": {
        const steps = [...state.steps];
        const last = steps[steps.length - 1];
        const lastTurn = (last as Step & { _turnNumber?: number })?._turnNumber;
        // Reuse existing active step if: it's the placeholder (no _turnNumber, empty reasoning) OR same turn
        if (last && last.status === "active" && (lastTurn === event.turnNumber || (lastTurn === undefined && last.reasoning === ""))) {
          steps[steps.length - 1] = { ...last, reasoning: last.reasoning + event.text, _turnNumber: event.turnNumber } as Step & { _turnNumber?: number };
          set({ steps });
        } else {
          // New turn: mark previous steps complete, create a fresh step
          const updatedSteps = steps.map((s) => ({ ...s, status: "complete" as const }));
          stepCounter++;
          const newStep: Step & { _turnNumber?: number } = {
            id: `step-${stepCounter}`,
            label: "Thinking...",
            summary: "",
            reasoning: event.text,
            photoIds: [],
            status: "active",
            _turnNumber: event.turnNumber,
          };
          set({ steps: [...updatedSteps, newStep] });
        }
        break;
      }

      case "tool_call": {
        // Update the latest active step with the tool label and args
        const steps = [...state.steps];
        const last = steps[steps.length - 1];
        if (last && last.status === "active") {
          steps[steps.length - 1] = { ...last, label: event.label, tool: event.tool, toolArgs: event.args };
          set({ steps });
        }
        break;
      }

      case "tool_result": {
        const steps = [...state.steps];
        const last = steps[steps.length - 1];
        if (last) {
          steps[steps.length - 1] = { ...last, summary: event.summary, isError: event.isError };
          set({ steps });
        }
        break;
      }

      case "photos": {
        const steps = [...state.steps];
        const last = steps[steps.length - 1];
        if (last) {
          steps[steps.length - 1] = {
            ...last,
            photoIds: event.photoIds,
            scores: event.scores,
            context: event.context,
          };
        }

        if (event.context === "filter") {
          // Keep only the filtered photos
          set({
            steps,
            visiblePhotoIds: event.photoIds,
          });
        } else {
          // Add new photos (deduplicate)
          const existing = new Set(state.visiblePhotoIds);
          const newIds = event.photoIds.filter((id) => !existing.has(id));
          set({
            steps,
            visiblePhotoIds: [...state.visiblePhotoIds, ...newIds],
          });
        }
        break;
      }

      case "result": {
        // Mark all steps complete
        const doneSteps = state.steps.map((s) => ({
          ...s,
          status: "complete" as const,
        }));
        const elapsed = state.searchStartTime ? (Date.now() - state.searchStartTime) / 1000 : null;
        set({
          status: "done",
          steps: doneSteps,
          resultPhotoIds: event.photoIds,
          resultExplanation: event.explanation,
          searchDuration: elapsed,
        });
        break;
      }

      case "error":
        set({ status: "error", errorMessage: event.message });
        break;

      case "done":
        if (state.status === "searching") {
          set({ status: "done" });
        }
        break;
    }
  },
}));
