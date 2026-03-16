import { motion } from "framer-motion";
import { useSearchStore } from "../stores/searchStore";

const suggestions = [
  "Sunsets near the ocean",
  "Photos taken in Tokyo",
  "Pictures of dogs playing",
  "Mountain landscapes",
  "Street photography at night",
  "Food and restaurant scenes",
  "People laughing together",
  "Rainy day vibes",
];

export function SuggestionPills() {
  const search = useSearchStore((s) => s.search);

  return (
    <div className="flex flex-col items-center">
      <motion.h1
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.1, type: "spring", stiffness: 260, damping: 24 }}
        className="text-2xl lg:text-3xl font-bold text-center mb-2 leading-tight text-[var(--color-text-primary)]"
      >
        What would you like to{" "}
        <span className="text-gradient">find</span>?
      </motion.h1>

      <motion.p
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.2, type: "spring", stiffness: 300, damping: 26 }}
        className="text-sm text-[var(--color-text-tertiary)] text-center mb-10"
      >
        Describe any photo, moment, or detail
      </motion.p>

      {/* Suggestion pills */}
      <div className="grid grid-cols-2 sm:flex sm:flex-wrap justify-center gap-2.5 w-full max-w-lg">
        {suggestions.map((s, i) => (
          <motion.button
            key={s}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.25 + i * 0.04, type: "spring", stiffness: 300, damping: 24 }}
            whileHover={{ scale: 1.03, y: -1 }}
            whileTap={{ scale: 0.97 }}
            onClick={() => search(s)}
            className="group flex items-center gap-2 px-4 py-2.5 rounded-full text-[13px] font-medium bg-[var(--color-surface)] text-[var(--color-text-secondary)] border border-[var(--color-border)] shadow-[0_1px_2px_rgba(0,0,0,0.04)] hover:border-indigo-300 hover:text-[var(--color-accent)] hover:shadow-[0_2px_12px_rgba(67,56,202,0.08)] dark:shadow-[0_1px_3px_rgba(0,0,0,0.2)] dark:hover:border-indigo-400/40 dark:hover:shadow-[0_2px_12px_rgba(129,140,248,0.1)] transition-all duration-200"
          >
            <span className="truncate">{s}</span>
            <svg
              width="10"
              height="10"
              viewBox="0 0 12 12"
              fill="none"
              className="shrink-0 text-[var(--color-accent)] opacity-0 group-hover:opacity-50 transition-opacity duration-200"
            >
              <path d="M4.5 2.5L8 6L4.5 9.5" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </motion.button>
        ))}
      </div>
    </div>
  );
}
