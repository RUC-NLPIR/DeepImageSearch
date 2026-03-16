import { useState, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { useGalleryStore } from "../stores/galleryStore";
import { useSearchStore } from "../stores/searchStore";
import { SearchView } from "./SearchView";
import { SuggestionPills } from "./SuggestionPills";
import { PulseChain } from "./StepItem";
import { overlayFade } from "../lib/animations";

export function SearchOverlay() {
  const open = useGalleryStore((s) => s.searchOverlayOpen);
  const closeSearch = useGalleryStore((s) => s.closeSearch);
  const status = useSearchStore((s) => s.status);
  const search = useSearchStore((s) => s.search);
  const query = useSearchStore((s) => s.query);
  const [input, setInput] = useState("");

  // Sync input with store query (e.g. when suggestion pill is clicked)
  useEffect(() => {
    if (query) setInput(query);
  }, [query]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (input.trim()) search(input.trim());
  };

  const handleClose = () => {
    setInput("");
    closeSearch();
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          variants={overlayFade}
          initial="hidden"
          animate="visible"
          exit="exit"
          className="fixed inset-0 z-50 flex flex-col bg-[var(--color-surface)] overflow-hidden"
        >
          {/* Top bar */}
          <div className="flex items-center gap-3 px-4 lg:px-8 py-3 border-b border-[var(--color-border)] bg-[var(--color-glass-bg-heavy)] backdrop-blur-xl shrink-0">
            {/* Back button */}
            <button
              onClick={handleClose}
              className="shrink-0 w-9 h-9 rounded-full flex items-center justify-center hover:bg-[var(--color-surface-secondary)] transition-colors text-[var(--color-text-secondary)]"
              aria-label="Back"
            >
              <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
                <path d="M11 4L6 9l5 5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </button>

            {/* Search input */}
            <form onSubmit={handleSubmit} className="flex-1 max-w-2xl mx-auto">
              <div className="relative flex items-center h-10 rounded-full border border-[var(--color-border)] bg-[var(--color-surface-secondary)] focus-within:border-[var(--color-accent)] focus-within:shadow-[0_0_20px_var(--color-accent-glow-subtle)] transition-all">
                <svg
                  className="absolute left-3.5 text-[var(--color-accent)]"
                  width="15" height="15" viewBox="0 0 20 20" fill="none"
                >
                  <circle cx="8.5" cy="8.5" r="5.5" stroke="currentColor" strokeWidth="1.8"/>
                  <path d="M13 13l3.5 3.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"/>
                </svg>
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="Ask AI to find your photos..."
                  className="w-full bg-transparent pl-10 pr-20 outline-none text-sm text-[var(--color-text-primary)] placeholder:text-[var(--color-text-tertiary)]"
                  autoFocus
                />
                {status === "searching" ? (
                  <div className="absolute right-3.5">
                    <PulseChain color="purple" />
                  </div>
                ) : (
                  <button
                    type="submit"
                    disabled={!input.trim()}
                    className="absolute right-1.5 px-3 py-1 rounded-full bg-accent-gradient text-white text-xs font-medium disabled:opacity-40 hover:opacity-90 transition-all"
                  >
                    Search
                  </button>
                )}
              </div>
            </form>

            {/* Done button */}
            <button
              onClick={handleClose}
              className="shrink-0 text-sm font-medium text-[var(--color-accent)] hover:text-[var(--color-accent-hover)] transition-colors"
            >
              Done
            </button>
          </div>

          {/* Content */}
          <div className="flex-1 overflow-hidden">
            {status === "idle" ? (
              <div className="flex items-center justify-center h-full">
                <div className="px-4 w-full max-w-2xl">
                  <SuggestionPills />
                </div>
              </div>
            ) : (
              <SearchView />
            )}
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
