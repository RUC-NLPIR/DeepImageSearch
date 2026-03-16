import { useEffect, useRef, useCallback } from "react";
import { useGalleryStore } from "../stores/galleryStore";
import { DateSection } from "./DateSection";

export function GalleryView() {
  const groups = useGalleryStore((s) => s.groups);
  const loading = useGalleryStore((s) => s.loading);
  const nextCursor = useGalleryStore((s) => s.nextCursor);
  const fetchLibrary = useGalleryStore((s) => s.fetchLibrary);
  const totalPhotos = useGalleryStore((s) => s.totalPhotos);
  const sentinelRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (groups.length === 0) fetchLibrary();
  }, [groups.length, fetchLibrary]);

  // IntersectionObserver for infinite scroll
  const loadMore = useCallback(() => {
    if (nextCursor && !loading) {
      fetchLibrary(nextCursor);
    }
  }, [nextCursor, loading, fetchLibrary]);

  useEffect(() => {
    const sentinel = sentinelRef.current;
    if (!sentinel) return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries[0].isIntersecting) loadMore();
      },
      { rootMargin: "400px" }
    );
    observer.observe(sentinel);
    return () => observer.disconnect();
  }, [loadMore]);

  return (
    <div className="flex-1 overflow-y-auto pb-20">
      {totalPhotos > 0 && (
        <div className="px-4 lg:px-6 2xl:px-10 pt-3 pb-1">
          <p className="text-xs font-medium text-[var(--color-text-secondary)]">
            {totalPhotos.toLocaleString()} photos
          </p>
        </div>
      )}
      {groups.map((group) => (
        <DateSection key={group.date} group={group} />
      ))}
      {/* Sentinel for infinite scroll */}
      <div ref={sentinelRef} className="h-1" />
      {loading && (
        <div className="flex justify-center py-8">
          <div className="w-5 h-5 border-2 border-[var(--color-accent)] border-t-transparent rounded-full animate-spin" />
        </div>
      )}
    </div>
  );
}
