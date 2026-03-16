import { useGalleryStore } from "../stores/galleryStore";
import { useSearchStore } from "../stores/searchStore";
import { cn } from "../lib/cn";

const options = [
  { value: 3 as const, icon: "L" },
  { value: 5 as const, icon: "M" },
  { value: 7 as const, icon: "S" },
];

export function GridDensityControl() {
  const gridColumns = useGalleryStore((s) => s.gridColumns);
  const setGridColumns = useGalleryStore((s) => s.setGridColumns);
  const searchOverlayOpen = useGalleryStore((s) => s.searchOverlayOpen);
  const lightboxOpen = useSearchStore((s) => s.lightboxPhotoId) !== null;

  if (searchOverlayOpen || lightboxOpen) return null;

  return (
    <div className="fixed bottom-6 right-6 z-30 flex items-center gap-0.5 p-1 rounded-full bg-[var(--color-glass-bg)] backdrop-blur-xl backdrop-saturate-150 border border-[var(--color-glass-border)] shadow-lg">
      {options.map(({ value, icon }) => (
        <button
          key={value}
          onClick={() => setGridColumns(value)}
          className={cn(
            "w-8 h-8 rounded-full text-[11px] font-semibold transition-all",
            gridColumns === value
              ? "bg-[var(--color-accent)] text-white shadow-sm"
              : "text-[var(--color-text-secondary)] hover:text-[var(--color-text-primary)]"
          )}
          title={value === 3 ? "Large" : value === 5 ? "Medium" : "Small"}
        >
          {icon}
        </button>
      ))}
    </div>
  );
}
