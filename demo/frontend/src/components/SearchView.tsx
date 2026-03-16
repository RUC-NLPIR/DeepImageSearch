import { useState } from "react";
import { LayoutGroup, motion } from "framer-motion";
import { StepTimeline } from "./StepTimeline";
import { PhotoCanvas } from "./PhotoCanvas";
import { useSearchStore } from "../stores/searchStore";
import { cn } from "../lib/cn";

/** Top progress bar — slides back and forth while searching */
function ProgressBar() {
  return (
    <div className="absolute top-0 left-0 right-0 h-0.5 overflow-hidden z-50">
      <motion.div
        className="h-full w-1/3 progress-bar-slide"
        style={{
          background: "linear-gradient(90deg, transparent, #6366f1, #06b6d4, transparent)",
        }}
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        exit={{ opacity: 0 }}
        transition={{ duration: 0.3 }}
      />
    </div>
  );
}

export function SearchView() {
  const status = useSearchStore((s) => s.status);
  const [sidebarOpen, setSidebarOpen] = useState(
    () => window.innerWidth >= 1024
  );

  return (
    <LayoutGroup>
    <div className="relative flex-1 flex overflow-hidden h-full canvas-ambient">
      {/* Top progress bar while searching */}
      {status === "searching" && <ProgressBar />}

      {/* Sidebar toggle for mobile */}
      <button
        onClick={() => setSidebarOpen(!sidebarOpen)}
        className="lg:hidden fixed bottom-4 left-4 z-40 w-10 h-10 rounded-full bg-accent-gradient text-white flex items-center justify-center shadow-lg"
        aria-label="Toggle agent steps"
      >
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
          {sidebarOpen ? (
            <path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          ) : (
            <path d="M2 4h12M2 8h12M2 12h12" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          )}
        </svg>
      </button>

      {/* Backdrop for mobile sidebar */}
      {sidebarOpen && (
        <div
          className="lg:hidden fixed inset-0 bg-black/30 z-20"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <div
        className={cn(
          "shrink-0 bg-[var(--color-surface-secondary)] overflow-y-auto transition-all duration-300",
          sidebarOpen
            ? "w-80 lg:w-[360px] xl:w-[400px] max-lg:fixed max-lg:inset-y-0 max-lg:left-0 max-lg:z-30 max-lg:shadow-2xl"
            : "w-0 overflow-hidden max-lg:hidden"
        )}
      >
        <StepTimeline />
      </div>

      {/* Divider */}
      <div className="hidden lg:block w-px bg-[var(--color-border)]" />

      {/* Main content */}
      <div className="flex-1 overflow-y-auto">
        <div className="max-w-5xl mx-auto">
          <PhotoCanvas />
        </div>
      </div>
    </div>
    </LayoutGroup>
  );
}
