import { useGalleryStore } from "../stores/galleryStore";
import { ThemeToggle } from "./ThemeToggle";

export function NavBar() {
  const openSearch = useGalleryStore((s) => s.openSearch);

  return (
    <nav
      className="sticky top-0 z-40 border-b border-[var(--color-glass-border)] bg-[var(--color-glass-bg-heavy)] backdrop-blur-2xl backdrop-saturate-[1.8]"
      style={{ display: "grid", gridTemplateColumns: "1fr auto 1fr", alignItems: "center", padding: "10px 24px" }}
    >
      {/* Left: Brand */}
      <div className="flex items-center gap-3 min-w-0">
        <img src="/RUC.png" alt="RUC" width="28" height="28" className="shrink-0 rounded-full" />
        <span className="hidden sm:inline text-[13px] font-semibold tracking-wide text-[var(--color-text-primary)]">DeepImageSearch</span>
      </div>

      {/* Center: Search bar — truly centered via grid */}
      <button
        onClick={openSearch}
        className="flex items-center gap-2.5 w-[420px] max-w-[50vw] h-9 rounded-full border border-[var(--color-border)] bg-[var(--color-surface-secondary)] px-4 cursor-pointer hover:border-[var(--color-accent)] hover:shadow-[0_0_18px_var(--color-accent-glow-subtle)] transition-all duration-250 group"
      >
        <svg width="14" height="14" viewBox="0 0 20 20" fill="none" className="shrink-0 text-[var(--color-text-tertiary)] group-hover:text-[var(--color-accent)] transition-colors">
          <circle cx="8.5" cy="8.5" r="5.5" stroke="currentColor" strokeWidth="1.8"/>
          <path d="M13 13l3.5 3.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"/>
        </svg>
        <span className="text-sm text-[var(--color-text-tertiary)] truncate flex-1 text-left group-hover:text-[var(--color-text-secondary)] transition-colors">
          Ask AI to find your photos...
        </span>
        <span className="shrink-0 text-[9px] font-bold tracking-wider text-white bg-accent-gradient px-2 py-0.5 rounded-full opacity-80">
          AI
        </span>
      </button>

      {/* Right: Theme Toggle */}
      <div className="flex justify-end">
        <ThemeToggle />
      </div>
    </nav>
  );
}
