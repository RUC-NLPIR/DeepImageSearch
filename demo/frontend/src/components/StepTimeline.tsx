import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { useSearchStore } from "../stores/searchStore";
import { flyToSidebar, expandSection } from "../lib/animations";
import type { Step } from "../api/types";
import { StepItem, PulseChain } from "./StepItem";

/* ── Compact icons for sidebar step badges ─────────────────────────────── */

function StepIcon({ tool, className = "" }: { tool: string; className?: string }) {
  // Search
  if (tool === "ImageSearchTool" || tool.startsWith("Search"))
    return (
      <svg width="11" height="11" viewBox="0 0 16 16" fill="none" className={className}>
        <circle cx="7" cy="7" r="4.5" stroke="currentColor" strokeWidth="1.5" />
        <path d="M10.5 10.5L13.5 13.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
      </svg>
    );
  // Metadata
  if (tool === "GetMetadataTool" || tool.startsWith("Metadata"))
    return (
      <svg width="11" height="11" viewBox="0 0 16 16" fill="none" className={className}>
        <rect x="2.5" y="2.5" width="11" height="11" rx="2" stroke="currentColor" strokeWidth="1.3" />
        <path d="M5 6h6M5 8.5h4M5 11h2" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" />
      </svg>
    );
  // Filter
  if (tool === "FilterMetadataTool" || tool.startsWith("Filter"))
    return (
      <svg width="11" height="11" viewBox="0 0 16 16" fill="none" className={className}>
        <path d="M2.5 4h11M4.5 8h7M6.5 12h3" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
      </svg>
    );
  // View
  if (tool === "ViewPhotosTool" || tool.startsWith("View"))
    return (
      <svg width="11" height="11" viewBox="0 0 16 16" fill="none" className={className}>
        <path d="M1.5 8C1.5 8 4 3.5 8 3.5C12 3.5 14.5 8 14.5 8C14.5 8 12 12.5 8 12.5C4 12.5 1.5 8 1.5 8Z" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round" />
        <circle cx="8" cy="8" r="2" stroke="currentColor" strokeWidth="1.3" />
      </svg>
    );
  // Default
  return (
    <svg width="11" height="11" viewBox="0 0 16 16" fill="none" className={className}>
      <circle cx="8" cy="8" r="5.5" stroke="currentColor" strokeWidth="1.3" />
      <path d="M8 5.5v3" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
      <circle cx="8" cy="11" r="0.7" fill="currentColor" />
    </svg>
  );
}

/** Show the real tool name for transparent display */
function humanLabel(step: Step): string {
  return step.tool ?? step.label;
}

/** Get accent color class for step badge based on tool type */
function badgeColor(step: Step): { bg: string; text: string; border: string } {
  const tool = step.tool ?? step.label;
  if (tool === "ImageSearchTool" || tool.startsWith("Search"))
    return { bg: "bg-blue-50 dark:bg-blue-500/15", text: "text-blue-600 dark:text-blue-400", border: "ring-blue-200/50 dark:ring-blue-400/20" };
  if (tool === "GetMetadataTool" || tool.startsWith("Metadata"))
    return { bg: "bg-amber-50 dark:bg-amber-500/15", text: "text-amber-600 dark:text-amber-400", border: "ring-amber-200/50 dark:ring-amber-400/20" };
  if (tool === "FilterMetadataTool" || tool.startsWith("Filter"))
    return { bg: "bg-violet-50 dark:bg-violet-500/15", text: "text-violet-600 dark:text-violet-400", border: "ring-violet-200/50 dark:ring-violet-400/20" };
  if (tool === "ViewPhotosTool" || tool.startsWith("View"))
    return { bg: "bg-emerald-50 dark:bg-emerald-500/15", text: "text-emerald-600 dark:text-emerald-400", border: "ring-emerald-200/50 dark:ring-emerald-400/20" };
  return { bg: "bg-indigo-50 dark:bg-indigo-500/15", text: "text-indigo-600 dark:text-indigo-400", border: "ring-indigo-200/50 dark:ring-indigo-400/20" };
}

function CompactStepCard({ step, stepIndex }: { step: Step; stepIndex: number }) {
  const setLightbox = useSearchStore((s) => s.setLightbox);
  const [expandLevel, setExpandLevel] = useState<0 | 1 | 2>(0);
  const isError = step.isError || step.summary?.startsWith("Error:");
  const colors = isError
    ? { bg: "bg-red-50 dark:bg-red-500/10", text: "text-red-600 dark:text-red-400", border: "ring-red-200/50 dark:ring-red-400/20" }
    : badgeColor(step);

  return (
    <div className={`card-elevated rounded-xl border overflow-hidden ${
      isError
        ? "bg-red-50/50 dark:bg-red-500/5 border-red-200 dark:border-red-500/30"
        : "bg-[var(--color-surface)] border-[var(--color-border)] dark:bg-[var(--color-surface-tertiary)]"
    }`}>
      {/* Header row */}
      <button
        onClick={() => setExpandLevel(expandLevel === 0 ? 1 : 0)}
        className="w-full flex items-center gap-2.5 px-3 py-2.5 text-left hover:bg-[var(--color-surface-secondary)] transition-colors min-w-0"
      >
        {/* Step icon badge — colored per tool type */}
        <div className={`w-6 h-6 rounded-full flex items-center justify-center shrink-0 ring-1 ${colors.bg} ${colors.text} ${colors.border}`}>
          <StepIcon tool={step.tool ?? step.label} />
        </div>
        <div className="flex-1 min-w-0">
          <span className="text-sm font-medium text-[var(--color-text-primary)] truncate block">
            {humanLabel(step)}
          </span>
        </div>
        {/* Photo count badge */}
        {step.photoIds.length > 0 && (
          <span className={`text-[11px] font-medium shrink-0 px-1.5 py-0.5 rounded-md ${colors.bg} ${colors.text}`}>
            {step.photoIds.length}
          </span>
        )}
        <svg
          width="10" height="10" viewBox="0 0 12 12" fill="none"
          className={`text-[var(--color-text-tertiary)] shrink-0 transition-transform duration-200 ${expandLevel > 0 ? "rotate-180" : ""}`}
        >
          <path d="M3 4.5l3 3 3-3" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>

      {/* Level 0 — Collapsed summary + thumbnails */}
      {expandLevel === 0 && (
        <>
          {step.summary && (
            <p className={`text-xs truncate px-3 pb-2 pl-[46px] ${isError ? "text-red-400" : "text-[var(--color-text-tertiary)]"}`}>
              {step.summary}
            </p>
          )}
          {step.photoIds.length > 0 && (
            <div className="flex items-center gap-1 px-3 pb-2.5 pl-[46px]">
              {step.photoIds.slice(0, 4).map((id) => (
                <button
                  key={id}
                  onClick={(e) => { e.stopPropagation(); setLightbox(id); }}
                  className="shrink-0 rounded-md overflow-hidden hover:ring-2 hover:ring-[var(--color-accent)]/40 transition-all cursor-pointer"
                >
                  <img src={`/api/photos/${id}`} alt="" className="w-7 h-7 object-cover" loading="lazy" />
                </button>
              ))}
              {step.photoIds.length > 4 && (
                <span className="text-[11px] font-medium text-[var(--color-text-tertiary)] pl-0.5">
                  +{step.photoIds.length - 4}
                </span>
              )}
            </div>
          )}
        </>
      )}

      {/* Level 1 — Summary expanded */}
      <AnimatePresence initial={false}>
        {expandLevel >= 1 && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="overflow-hidden border-t border-[var(--color-border)]"
          >
            <div className="px-3 py-2.5 space-y-2">
              {step.reasoning && (
                <p className="text-sm text-[var(--color-text-secondary)] leading-relaxed line-clamp-4">
                  {step.reasoning.slice(0, 200)}
                </p>
              )}
              {step.summary && (
                <p className={`text-sm leading-relaxed ${isError ? "text-red-400" : "text-[var(--color-text-secondary)]"}`}>
                  {step.summary}
                </p>
              )}
              {step.photoIds.length > 0 && (
                <div className="flex items-center gap-1.5">
                  {step.photoIds.slice(0, 6).map((id) => (
                    <button
                      key={id}
                      onClick={(e) => { e.stopPropagation(); setLightbox(id); }}
                      className="shrink-0 rounded-md overflow-hidden hover:ring-2 hover:ring-[var(--color-accent)]/40 transition-all cursor-pointer"
                    >
                      <img src={`/api/photos/${id}`} alt="" className="w-9 h-9 object-cover" loading="lazy" />
                    </button>
                  ))}
                  {step.photoIds.length > 6 && (
                    <span className="text-[11px] font-medium text-[var(--color-text-tertiary)]">
                      +{step.photoIds.length - 6}
                    </span>
                  )}
                </div>
              )}
              {expandLevel === 1 && (
                <button
                  onClick={() => setExpandLevel(2)}
                  className="text-xs font-medium text-[var(--color-accent)] hover:text-[var(--color-accent-hover)] transition-colors"
                >
                  Show full detail →
                </button>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Level 2 — Full StepItem */}
      <AnimatePresence initial={false}>
        {expandLevel === 2 && (
          <motion.div
            variants={expandSection}
            initial="hidden"
            animate="visible"
            exit="hidden"
            className="overflow-hidden border-t border-[var(--color-border)]"
          >
            <StepItem step={step} />
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export function StepTimeline() {
  const steps = useSearchStore((s) => s.steps);
  const status = useSearchStore((s) => s.status);
  const searchDuration = useSearchStore((s) => s.searchDuration);

  const completedSteps = steps.filter((s) => s.status === "complete");

  return (
    <div className="p-4">
      {/* Header */}
      <div className="flex items-center justify-between mb-4 px-1">
        <span className="text-xs font-medium text-[var(--color-text-tertiary)]">
          Agent Process
        </span>
        {completedSteps.length > 0 && (
          <span className="text-[11px] font-medium text-[var(--color-text-tertiary)] bg-[var(--color-surface-tertiary)] px-2 py-0.5 rounded-full">
            {completedSteps.length}
          </span>
        )}
      </div>

      <div className="relative space-y-2">
        {/* Vertical connection line — animated growth */}
        {completedSteps.length > 1 && (
          <motion.div
            className="absolute left-[23px] top-3 bottom-3 w-px bg-gradient-to-b from-indigo-300/25 via-[var(--color-border)] to-transparent dark:from-indigo-500/15 pointer-events-none z-0 origin-top"
            initial={{ scaleY: 0 }}
            animate={{ scaleY: 1 }}
            transition={{ duration: 0.6, ease: "easeOut" }}
          />
        )}

        <AnimatePresence mode="popLayout">
          {completedSteps.map((step, index) => (
            <motion.div
              key={step.id}
              variants={flyToSidebar}
              initial="hidden"
              animate="visible"
              layout
              className="relative z-[1]"
            >
              <CompactStepCard step={step} stepIndex={index} />
            </motion.div>
          ))}
        </AnimatePresence>

        {/* Done indicator */}
        {status === "done" && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.2, duration: 0.4 }}
            className="flex items-center gap-2.5 pt-2 relative z-[1]"
          >
            <div className="h-px flex-1 bg-gradient-to-r from-transparent via-emerald-300/40 to-transparent dark:via-emerald-500/20" />
            <div className="flex items-center gap-1.5 shrink-0">
              <motion.div
                initial={{ scale: 0 }}
                animate={{ scale: 1 }}
                transition={{ type: "spring", stiffness: 400, damping: 15, delay: 0.3 }}
                className="w-4 h-4 rounded-full bg-emerald-100 dark:bg-emerald-500/20 flex items-center justify-center"
              >
                <svg width="10" height="10" viewBox="0 0 12 12" fill="none">
                  <motion.path
                    d="M2.5 6.5L5 9L9.5 3.5"
                    stroke="currentColor"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    className="text-emerald-600 dark:text-emerald-400"
                    initial={{ pathLength: 0 }}
                    animate={{ pathLength: 1 }}
                    transition={{ duration: 0.4, delay: 0.5, ease: "easeOut" }}
                  />
                </svg>
              </motion.div>
              <span className="text-xs font-medium text-emerald-600 dark:text-emerald-400">
                Done{searchDuration !== null && ` · ${searchDuration.toFixed(1)}s`}
              </span>
            </div>
            <div className="h-px flex-1 bg-gradient-to-r from-transparent via-emerald-300/40 to-transparent dark:via-emerald-500/20" />
          </motion.div>
        )}
      </div>
    </div>
  );
}
