import { useSearchStore } from "../stores/searchStore";

export function ThemeToggle() {
  const darkMode = useSearchStore((s) => s.darkMode);
  const toggle = useSearchStore((s) => s.toggleDarkMode);

  return (
    <button
      onClick={toggle}
      className="relative w-12 h-7 rounded-full bg-[var(--color-surface-tertiary)] transition-colors duration-300 focus:outline-none"
      aria-label="Toggle theme"
    >
      <div
        className={`absolute top-0.5 w-6 h-6 rounded-full bg-[var(--color-surface)] shadow-sm flex items-center justify-center transition-transform duration-300 ${darkMode ? "translate-x-5" : "translate-x-0.5"}`}
      >
        {darkMode ? (
          <svg width="14" height="14" viewBox="0 0 16 16" fill="none" className="text-[var(--color-text-secondary)]">
            <path d="M14 9.27A6 6 0 016.73 2 6 6 0 1014 9.27z" fill="currentColor" />
          </svg>
        ) : (
          <svg width="14" height="14" viewBox="0 0 16 16" fill="none" className="text-amber-500">
            <circle cx="8" cy="8" r="3" fill="currentColor" />
            <path d="M8 2v1.5M8 12.5V14M2 8h1.5M12.5 8H14M3.76 3.76l1.06 1.06M11.18 11.18l1.06 1.06M3.76 12.24l1.06-1.06M11.18 4.82l1.06-1.06" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          </svg>
        )}
      </div>
    </button>
  );
}
