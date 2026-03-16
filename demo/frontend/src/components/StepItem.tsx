import { useState, useEffect, useRef } from "react";
import { motion, AnimatePresence } from "framer-motion";
import ReactMarkdown from "react-markdown";
import type { Step } from "../api/types";
import { expandSection, sectionStagger, sectionReveal } from "../lib/animations";
import { useSearchStore } from "../stores/searchStore";

/** Bouncing dot indicator shown while waiting for model output */
export function PulseChain({ color = "purple" }: { color?: "purple" | "cyan" }) {
  const bg = color === "cyan" ? "bg-cyan-500" : "bg-indigo-500";
  return (
    <span className="inline-flex items-center gap-[4px] h-3">
      {[0, 1, 2].map((i) => (
        <motion.span
          key={i}
          className={`w-[5px] h-[5px] rounded-full ${bg}`}
          animate={{ y: [0, -3, 0], scale: [0.8, 1.2, 0.8], opacity: [0.5, 1, 0.5] }}
          transition={{ duration: 0.9, repeat: Infinity, delay: i * 0.15, ease: "easeInOut" }}
        />
      ))}
    </span>
  );
}

/* ── SVG Icons ─────────────────────────────────────────────────────────── */

function IconThinking({ className = "" }: { className?: string }) {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" className={className}>
      <circle cx="8" cy="8" r="6.5" stroke="currentColor" strokeWidth="1.2" />
      <path d="M5.5 8.5C5.5 8.5 6.5 10 8 10C9.5 10 10.5 8.5 10.5 8.5" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" />
      <circle cx="6" cy="6.5" r="0.8" fill="currentColor" />
      <circle cx="10" cy="6.5" r="0.8" fill="currentColor" />
    </svg>
  );
}

function IconSearch({ className = "" }: { className?: string }) {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" className={className}>
      <circle cx="7" cy="7" r="4.5" stroke="currentColor" strokeWidth="1.3" />
      <path d="M10.5 10.5L13.5 13.5" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
    </svg>
  );
}

function IconMetadata({ className = "" }: { className?: string }) {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" className={className}>
      <rect x="2.5" y="2.5" width="11" height="11" rx="2" stroke="currentColor" strokeWidth="1.2" />
      <path d="M5 6h6M5 8.5h4M5 11h2" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" />
    </svg>
  );
}

function IconFilter({ className = "" }: { className?: string }) {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" className={className}>
      <path d="M2.5 4h11M4.5 8h7M6.5 12h3" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
    </svg>
  );
}

function IconPhotos({ className = "" }: { className?: string }) {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" className={className}>
      <rect x="2" y="3" width="12" height="10" rx="2" stroke="currentColor" strokeWidth="1.2" />
      <circle cx="5.5" cy="6.5" r="1.5" stroke="currentColor" strokeWidth="1" />
      <path d="M2 11l3-3 2 2 3-3 4 4" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function IconView({ className = "" }: { className?: string }) {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" className={className}>
      <path d="M1.5 8C1.5 8 4 3.5 8 3.5C12 3.5 14.5 8 14.5 8C14.5 8 12 12.5 8 12.5C4 12.5 1.5 8 1.5 8Z" stroke="currentColor" strokeWidth="1.2" strokeLinejoin="round" />
      <circle cx="8" cy="8" r="2.5" stroke="currentColor" strokeWidth="1.2" />
      <circle cx="8" cy="8" r="1" fill="currentColor" />
    </svg>
  );
}

function IconError({ className = "" }: { className?: string }) {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" className={className}>
      <path d="M8 2L14.5 13H1.5L8 2Z" stroke="currentColor" strokeWidth="1.2" strokeLinejoin="round" />
      <path d="M8 6.5v3" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
      <circle cx="8" cy="11" r="0.7" fill="currentColor" />
    </svg>
  );
}

function IconLoader({ className = "" }: { className?: string }) {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" className={className}>
      <path d="M8 2v2M8 12v2M2 8h2M12 8h2M3.75 3.75l1.42 1.42M10.83 10.83l1.42 1.42M3.75 12.25l1.42-1.42M10.83 5.17l1.42-1.42" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" opacity="0.5" />
      <motion.path
        d="M8 2v2"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        animate={{ rotate: 360 }}
        transition={{ duration: 1, repeat: Infinity, ease: "linear" }}
        style={{ transformOrigin: "8px 8px" }}
      />
    </svg>
  );
}

function IconGear({ className = "" }: { className?: string }) {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" className={className}>
      <circle cx="8" cy="8" r="2.5" stroke="currentColor" strokeWidth="1.2" />
      <path d="M8 1.5v2M8 12.5v2M1.5 8h2M12.5 8h2M3.4 3.4l1.4 1.4M11.2 11.2l1.4 1.4M3.4 12.6l1.4-1.4M11.2 4.8l1.4-1.4" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" />
    </svg>
  );
}

/** Tool type definition — determines the colored card style */
type ToolStyle = {
  label: string;
  icon: React.ReactNode;
  cardClass: string; // CSS class from index.css
  iconClass: string; // tailwind text color for the icon
};

/** Map API tool names to icons + colored card styles. Labels show the real tool name. */
function getToolStyle(tool: string): ToolStyle {
  const map: Record<string, ToolStyle> = {
    ImageSearchTool: {
      label: "ImageSearchTool",
      icon: <IconSearch />,
      cardClass: "section-card-search",
      iconClass: "text-blue-500 dark:text-blue-400",
    },
    GetMetadataTool: {
      label: "GetMetadataTool",
      icon: <IconMetadata />,
      cardClass: "section-card-metadata",
      iconClass: "text-amber-500 dark:text-amber-400",
    },
    FilterMetadataTool: {
      label: "FilterMetadataTool",
      icon: <IconFilter />,
      cardClass: "section-card-filter",
      iconClass: "text-violet-500 dark:text-violet-400",
    },
    ViewPhotosTool: {
      label: "ViewPhotosTool",
      icon: <IconView />,
      cardClass: "section-card-photos",
      iconClass: "text-emerald-500 dark:text-emerald-400",
    },
  };
  return map[tool] ?? {
    label: tool,
    icon: <IconGear />,
    cardClass: "section-card-thinking",
    iconClass: "text-[var(--color-text-tertiary)]",
  };
}

/** Section label with icon */
function SectionLabel({
  children,
  icon,
  iconClass,
}: {
  children: React.ReactNode;
  icon?: React.ReactNode;
  iconClass?: string;
}) {
  return (
    <span className="text-xs font-semibold uppercase tracking-wide text-[var(--color-text-tertiary)] flex items-center gap-1.5">
      {icon && <span className={`flex items-center shrink-0 ${iconClass ?? ""}`}>{icon}</span>}
      {children}
    </span>
  );
}

/** Minimal chevron for collapse/expand */
function Chevron({ open }: { open: boolean }) {
  return (
    <svg
      width="10" height="10" viewBox="0 0 12 12" fill="none"
      className={`text-[var(--color-text-tertiary)] transition-transform duration-200 shrink-0 ${open ? "rotate-180" : ""}`}
    >
      <path d="M3 4.5l3 3 3-3" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

/** Summarise tool args into a short human-readable line */
function toolArgsSummary(tool: string, args: Record<string, unknown>): string | null {
  if (tool === "ImageSearchTool" || tool === "Searching photos") {
    const text = args.text as string | undefined;
    const offset = args.offset as number | undefined;
    if (text) {
      const page = offset && offset > 0 ? ` (page ${Math.floor(offset / 20) + 1})` : "";
      return `"${text}"${page}`;
    }
  }
  if (tool === "GetMetadataTool" || tool === "Checking metadata" || tool === "Checking details") {
    const photos = args.photos as string[] | undefined;
    if (photos) return `${photos.length} photo${photos.length !== 1 ? "s" : ""}`;
  }
  if (tool === "FilterMetadataTool" || tool === "Filtering results") {
    const criteria = args.criteria ?? args.filter ?? args.query;
    if (criteria) return String(criteria).slice(0, 60);
  }
  return null;
}

export function StepItem({ step, mainView = false }: { step: Step; mainView?: boolean }) {
  const [reasoningVisible, setReasoningVisible] = useState(true);
  const [toolExpanded, setToolExpanded] = useState(mainView);
  const [photosExpanded, setPhotosExpanded] = useState(false);
  const setLightbox = useSearchStore((s) => s.setLightbox);
  const reasoningScrollRef = useRef<HTMLDivElement>(null);

  // Auto-scroll reasoning to bottom while streaming
  useEffect(() => {
    if (step.status === "active" && reasoningScrollRef.current) {
      const el = reasoningScrollRef.current;
      el.scrollTop = el.scrollHeight;
    }
  }, [step.reasoning, step.status]);

  const scoreMap = new Map(step.scores ?? []);
  const argsSummary = step.toolArgs ? toolArgsSummary(step.tool ?? step.label, step.toolArgs) : null;

  // Determine tool style for the tool result card
  const toolStyle: ToolStyle = (() => {
    const isError = step.isError || step.summary?.startsWith("Error:");
    if (isError) return {
      label: "Error",
      icon: <IconError />,
      cardClass: "section-card-error",
      iconClass: "text-red-500 dark:text-red-400",
    };
    if (step.tool) return getToolStyle(step.tool);
    const colon = step.label.indexOf(":");
    if (colon > 0) return getToolStyle(step.label.slice(0, colon));
    return getToolStyle(step.label || "Tool");
  })();

  const isError = step.isError || step.summary?.startsWith("Error:");
  const summaryColor = isError
    ? "text-red-500 dark:text-red-400"
    : "text-[var(--color-text-secondary)]";

  const inner = (
    <motion.div
      variants={sectionStagger}
      initial="hidden"
      animate="visible"
      className={`relative py-3 px-2 space-y-3 ${mainView ? "max-w-2xl" : ""}`}
    >
      {/* Step header */}
      <div className="flex items-start justify-between gap-2 pb-0.5">
        <span
          className={`font-semibold text-[var(--color-text-primary)] leading-snug ${
            mainView ? "text-lg" : "text-sm"
          } ${mainView && step.status === "active" ? "label-breathing" : ""}`}
        >
          {step.label}
        </span>
        {step.status === "active" && (
          <div className="relative mt-1 shrink-0">
            <motion.div
              className="w-2 h-2 rounded-full bg-[var(--color-dot-active)]"
              animate={{ opacity: [0.6, 1, 0.6], scale: [0.9, 1, 0.9] }}
              transition={{ duration: 1.6, repeat: Infinity, ease: "easeInOut" }}
            />
            <motion.div
              className="absolute inset-0 rounded-full bg-[var(--color-dot-active)]"
              animate={{ scale: [1, 2.5], opacity: [0.5, 0] }}
              transition={{ duration: 1.6, repeat: Infinity, ease: "easeOut" }}
            />
          </div>
        )}
      </div>

      {/* Reasoning section — indigo card */}
      {(step.reasoning || step.status === "active") && (
        <motion.div
          variants={sectionReveal}
          className="section-card section-card-thinking rounded-xl overflow-hidden"
        >
          <button
            onClick={() => setReasoningVisible(!reasoningVisible)}
            className="flex items-center justify-between w-full text-left"
          >
            <SectionLabel icon={<IconThinking />} iconClass="text-indigo-500 dark:text-indigo-400">Thinking</SectionLabel>
            <Chevron open={reasoningVisible} />
          </button>
          <AnimatePresence initial={false}>
            {reasoningVisible && (
              <motion.div
                variants={expandSection}
                initial="hidden"
                animate="visible"
                exit="hidden"
                className="overflow-hidden"
              >
                <div className="pt-2.5 leading-relaxed text-sm text-[var(--color-text-secondary)]">
                  {step.reasoning ? (
                    <div
                      ref={reasoningScrollRef}
                      className={`overflow-y-auto ${mainView ? "max-h-72" : "max-h-40"} pr-1`}
                    >
                      <div
                        className="prose prose-sm dark:prose-invert max-w-none
                          [&_p]:my-1 [&_ul]:my-1 [&_ol]:my-1 [&_li]:my-0.5
                          [&_strong]:text-[var(--color-text-primary)] [&_strong]:font-semibold
                          [&_em]:italic [&_code]:bg-[var(--color-code-bg)] [&_code]:px-1 [&_code]:rounded
                          [&_h1]:text-sm [&_h2]:text-sm [&_h3]:text-sm"
                      >
                        <ReactMarkdown>{step.reasoning}</ReactMarkdown>
                        {step.status === "active" && (
                          <span className="inline-block w-[2px] h-[1em] bg-indigo-500 dark:bg-indigo-400 animate-pulse ml-0.5 align-text-bottom" />
                        )}
                      </div>
                    </div>
                  ) : (
                    <div className="flex items-center gap-2 py-0.5">
                      <PulseChain color="purple" />
                      <span className="text-xs text-indigo-400/70">thinking…</span>
                    </div>
                  )}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>
      )}

      {/* Tool result section — colored per tool type */}
      {(step.summary || argsSummary || step.toolArgs) && (
        <motion.div
          variants={sectionReveal}
          className={`section-card ${toolStyle.cardClass} rounded-xl overflow-hidden`}
        >
          <button
            onClick={() => setToolExpanded(!toolExpanded)}
            className="flex items-center justify-between w-full text-left gap-2"
          >
            <div className="flex items-center gap-2 min-w-0">
              <SectionLabel icon={toolStyle.icon} iconClass={toolStyle.iconClass}>{toolStyle.label}</SectionLabel>
              {argsSummary && (
                <span className="text-xs text-[var(--color-text-tertiary)] truncate max-w-[200px]">
                  {argsSummary}
                </span>
              )}
            </div>
            <Chevron open={toolExpanded} />
          </button>
          <AnimatePresence initial={false}>
            {toolExpanded && (
              <motion.div
                variants={expandSection}
                initial="hidden"
                animate="visible"
                exit="hidden"
                className="overflow-hidden"
              >
                <div className="pt-2.5 space-y-2">
                  {step.toolArgs && Object.keys(step.toolArgs).length > 0 && (
                    <div className="rounded-lg bg-black/[0.04] dark:bg-white/[0.04] border border-black/[0.06] dark:border-white/[0.06] px-3 py-2 space-y-0.5">
                      {Object.entries(step.toolArgs).map(([k, v]) => {
                        const displayV = Array.isArray(v)
                          ? `[${(v as unknown[]).length} items]`
                          : typeof v === "string"
                          ? `"${v}"`
                          : String(v);
                        return (
                          <p key={k} className="text-xs font-mono leading-relaxed">
                            <span className="text-cyan-600 dark:text-cyan-400">{k}</span>
                            <span className="text-[var(--color-text-tertiary)]">: </span>
                            <span className="text-[var(--color-text-secondary)]">{displayV}</span>
                          </p>
                        );
                      })}
                    </div>
                  )}
                  {step.summary && (
                    <p className={`text-sm leading-relaxed break-words ${summaryColor}`}>
                      {step.summary}
                    </p>
                  )}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
          {/* In-flight: tool called but no result yet */}
          {!step.summary && step.status === "active" && step.toolArgs && (
            <div className="flex items-center gap-2 pt-2.5">
              <PulseChain color="cyan" />
              <SectionLabel icon={<IconLoader />} iconClass="text-cyan-500/70">requesting</SectionLabel>
            </div>
          )}
          {!toolExpanded && step.summary && (
            <p className={`pt-2 text-sm truncate ${summaryColor}`}>
              {step.summary}
            </p>
          )}
        </motion.div>
      )}

      {/* Photos section — emerald card */}
      {step.photoIds.length > 0 && (
        <motion.div
          variants={sectionReveal}
          className="section-card section-card-photos rounded-xl overflow-hidden"
        >
          <button
            onClick={() => setPhotosExpanded(!photosExpanded)}
            className="flex items-center justify-between w-full text-left"
          >
            <SectionLabel icon={<IconPhotos />} iconClass="text-emerald-500 dark:text-emerald-400">{step.photoIds.length} photos</SectionLabel>
            <Chevron open={photosExpanded} />
          </button>

          {!photosExpanded && (
            <div className="flex gap-1.5 pt-3 overflow-hidden">
              {step.photoIds.slice(0, 5).map((id) => (
                <button
                  key={id}
                  onClick={() => setLightbox(id)}
                  className="shrink-0 rounded-lg overflow-hidden hover:ring-2 hover:ring-emerald-400/50 transition-all cursor-pointer"
                >
                  <img
                    src={`/api/photos/${id}`}
                    alt=""
                    className="w-12 h-12 object-cover"
                    loading="lazy"
                  />
                </button>
              ))}
              {step.photoIds.length > 5 && (
                <button
                  onClick={() => setPhotosExpanded(true)}
                  className="w-12 h-12 shrink-0 rounded-lg bg-black/[0.04] dark:bg-white/[0.06] flex items-center justify-center cursor-pointer hover:bg-black/[0.08] dark:hover:bg-white/[0.1] transition-colors"
                >
                  <span className="text-xs font-medium text-[var(--color-text-tertiary)]">
                    +{step.photoIds.length - 5}
                  </span>
                </button>
              )}
            </div>
          )}

          <AnimatePresence initial={false}>
            {photosExpanded && (
              <motion.div
                variants={expandSection}
                initial="hidden"
                animate="visible"
                exit="hidden"
                className="overflow-hidden"
              >
                <div className={`grid gap-2 pt-3 ${mainView ? "grid-cols-5" : "grid-cols-3"}`}>
                  {step.photoIds.map((id) => {
                    const score = scoreMap.get(id);
                    return (
                      <button
                        key={id}
                        onClick={() => setLightbox(id)}
                        className="group/photo relative rounded-lg overflow-hidden cursor-pointer hover:ring-2 hover:ring-emerald-400/50 transition-all"
                      >
                        <img
                          src={`/api/photos/${id}`}
                          alt=""
                          className="w-full aspect-square object-cover group-hover/photo:scale-105 transition-transform duration-200"
                          loading="lazy"
                        />
                        <div className="absolute inset-0 bg-gradient-to-t from-black/70 via-transparent to-transparent opacity-0 group-hover/photo:opacity-100 transition-opacity duration-200 flex items-end p-1.5">
                          <div className="flex flex-col">
                            <span className="text-[9px] font-mono text-white/80 leading-tight">{id}</span>
                            {score != null && (
                              <span className="text-[9px] font-semibold text-emerald-400 leading-tight">
                                {(score * 100).toFixed(1)}%
                              </span>
                            )}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>
      )}

      {/* Waiting-for-model */}
      {step.status === "active" && step.summary && (
        <motion.div
          initial={{ opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ type: "spring", stiffness: 300, damping: 24, delay: 0.3 }}
          className="flex items-center gap-2.5 px-1 py-1"
        >
          <PulseChain color="purple" />
          <span className="text-xs text-[var(--color-text-tertiary)]">Analyzing…</span>
        </motion.div>
      )}
    </motion.div>
  );

  if (mainView && step.status === "active") {
    return (
      <div className="step-active-card p-px">
        {inner}
      </div>
    );
  }
  return inner;
}
