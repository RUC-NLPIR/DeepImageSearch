import { useState } from "react";
import { motion } from "framer-motion";
import ReactMarkdown from "react-markdown";
import { useSearchStore } from "../stores/searchStore";
import { PhotoCard } from "./PhotoCard";
import { cinematicCard, staggerContainer } from "../lib/animations";

const resultsHeroReveal = {
  hidden: { opacity: 0, y: 30, filter: "blur(8px)" },
  visible: {
    opacity: 1,
    y: 0,
    filter: "blur(0px)",
    transition: { type: "spring", stiffness: 260, damping: 26, delay: 0.1 },
  },
};

interface ResultsHeroProps {
  photoIds: string[];
  explanation: string;
}

export function ResultsHero({ photoIds, explanation }: ResultsHeroProps) {
  const query = useSearchStore((s) => s.query);
  const searchDuration = useSearchStore((s) => s.searchDuration);
  const [expanded, setExpanded] = useState(false);

  const gridClass =
    photoIds.length === 1
      ? "grid grid-cols-1 max-w-sm"
      : photoIds.length <= 3
        ? "grid grid-cols-2 lg:grid-cols-3 gap-2"
        : "grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2";

  return (
    <motion.div
      variants={resultsHeroReveal}
      initial="hidden"
      animate="visible"
    >
      {/* Header row: query + result count */}
      {query && (
        <div className="flex items-baseline justify-between gap-3 mb-2">
          <div>
            <span className="text-[11px] uppercase tracking-widest font-medium text-[var(--color-text-tertiary)] mb-0.5 block">
              Search results
            </span>
            <h2 className="text-lg font-medium text-[var(--color-text-primary)] tracking-tight leading-snug">
              {query}
            </h2>
          </div>
          <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[var(--color-text-tertiary)] bg-[var(--color-surface-tertiary)] px-2.5 py-1 rounded-full shrink-0">
            <svg width="10" height="10" viewBox="0 0 10 10" fill="none" className="text-emerald-500 dark:text-emerald-400">
              <path d="M2.5 5.5L4.5 7L7.5 3.5" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            {photoIds.length} result{photoIds.length !== 1 ? "s" : ""}
            {searchDuration !== null && <span className="text-[var(--color-text-tertiary)]"> · {searchDuration.toFixed(1)}s</span>}
          </span>
        </div>
      )}

      {/* Explanation — collapsed by default */}
      {explanation && (
        <div className="mb-3 max-w-2xl">
          <div
            className={`text-[var(--color-text-tertiary)] text-sm leading-relaxed
              prose prose-sm dark:prose-invert
              [&_p]:my-1 [&_ul]:my-1 [&_ol]:my-1 [&_li]:my-0.5
              [&_strong]:text-[var(--color-text-secondary)] [&_strong]:font-medium
              ${!expanded ? "line-clamp-2" : ""}`}
          >
            <ReactMarkdown>{explanation}</ReactMarkdown>
          </div>
          {explanation.length > 150 && (
            <button
              onClick={() => setExpanded(!expanded)}
              className="text-xs font-medium text-[var(--color-accent)] hover:text-[var(--color-accent-hover)] transition-colors mt-1"
            >
              {expanded ? "Show less" : "Show more"}
            </button>
          )}
        </div>
      )}

      {/* Photo grid */}
      <motion.div
        variants={staggerContainer}
        initial="hidden"
        animate="visible"
        className={gridClass}
        style={{ perspective: "800px" }}
      >
        {photoIds.map((id) => (
          <motion.div
            key={id}
            variants={cinematicCard}
            initial="hidden"
            animate="visible"
          >
            <PhotoCard
              photoId={id}
              large={photoIds.length === 1}
            />
          </motion.div>
        ))}
      </motion.div>
    </motion.div>
  );
}
