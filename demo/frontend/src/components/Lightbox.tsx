import { useCallback, useEffect, useMemo } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { useSearchStore } from "../stores/searchStore";
import { useGalleryStore } from "../stores/galleryStore";

export function Lightbox() {
  const lightboxPhotoId = useSearchStore((s) => s.lightboxPhotoId);
  const setLightbox = useSearchStore((s) => s.setLightbox);
  const visiblePhotoIds = useSearchStore((s) => s.visiblePhotoIds);
  const resultPhotoIds = useSearchStore((s) => s.resultPhotoIds);
  const searchStatus = useSearchStore((s) => s.status);
  const searchOverlayOpen = useGalleryStore((s) => s.searchOverlayOpen);
  const allGalleryIds = useGalleryStore((s) => s.allPhotoIds);
  const groups = useGalleryStore((s) => s.groups);

  // Use search photos if search overlay is active, otherwise gallery photos
  const photoList = useMemo(() => {
    if (searchOverlayOpen && (searchStatus !== "idle")) {
      if (resultPhotoIds.length === 0) return visiblePhotoIds;
      const seen = new Set(resultPhotoIds);
      return [...resultPhotoIds, ...visiblePhotoIds.filter((id) => !seen.has(id))];
    }
    return allGalleryIds();
  }, [searchOverlayOpen, searchStatus, resultPhotoIds, visiblePhotoIds, allGalleryIds, groups]);

  // Find metadata for current photo (for gallery mode)
  const photoMeta = useMemo(() => {
    if (!lightboxPhotoId || searchOverlayOpen) return null;
    for (const g of groups) {
      const photo = g.photos.find((p) => p.id === lightboxPhotoId);
      if (photo) return { date: g.date, location: g.location, address: photo.address };
    }
    return null;
  }, [lightboxPhotoId, groups, searchOverlayOpen]);

  const currentIndex = lightboxPhotoId ? photoList.indexOf(lightboxPhotoId) : -1;

  const navigate = useCallback(
    (dir: -1 | 1) => {
      if (currentIndex < 0) return;
      const next = currentIndex + dir;
      if (next >= 0 && next < photoList.length) {
        setLightbox(photoList[next]);
      }
    },
    [currentIndex, photoList, setLightbox]
  );

  useEffect(() => {
    if (lightboxPhotoId) {
      document.body.style.overflow = "hidden";
      return () => { document.body.style.overflow = ""; };
    }
  }, [lightboxPhotoId]);

  useEffect(() => {
    if (!lightboxPhotoId) return;
    const handler = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLightbox(null);
      if (e.key === "ArrowLeft") navigate(-1);
      if (e.key === "ArrowRight") navigate(1);
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [lightboxPhotoId, navigate, setLightbox]);

  const formattedDate = photoMeta
    ? new Date(photoMeta.date + "T00:00:00").toLocaleDateString("en-US", {
        month: "long",
        day: "numeric",
        year: "numeric",
      })
    : null;

  return (
    <AnimatePresence>
      {lightboxPhotoId && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2 }}
          className="fixed inset-0 z-[100] bg-[var(--color-backdrop)] backdrop-blur-md flex items-center justify-center"
          onClick={() => setLightbox(null)}
        >
          {/* Close button */}
          <button
            onClick={() => setLightbox(null)}
            className="absolute top-4 right-4 w-10 h-10 rounded-full bg-white/10 hover:bg-white/20 flex items-center justify-center transition-colors text-white z-10"
          >
            <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
              <path d="M4 4l10 10M14 4L4 14" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
          </button>

          {/* Previous */}
          {currentIndex > 0 && (
            <button
              onClick={(e) => { e.stopPropagation(); navigate(-1); }}
              className="absolute left-4 w-10 h-10 rounded-full bg-white/10 hover:bg-white/20 flex items-center justify-center transition-colors text-white z-10"
            >
              <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
                <path d="M11 4l-5 5 5 5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </button>
          )}

          {/* Next */}
          {currentIndex < photoList.length - 1 && (
            <button
              onClick={(e) => { e.stopPropagation(); navigate(1); }}
              className="absolute right-4 w-10 h-10 rounded-full bg-white/10 hover:bg-white/20 flex items-center justify-center transition-colors text-white z-10"
            >
              <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
                <path d="M7 4l5 5-5 5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </button>
          )}

          {/* Image */}
          <motion.img
            key={lightboxPhotoId}
            src={`/api/photos/${lightboxPhotoId}`}
            alt={lightboxPhotoId}
            initial={{ opacity: 0, scale: 0.92 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.95 }}
            transition={{ type: "spring", stiffness: 300, damping: 28 }}
            className="max-w-[90vw] max-h-[85vh] object-contain rounded-xl shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          />

          {/* Bottom info bar */}
          <div className="absolute bottom-6 text-center text-white/70 text-sm font-medium">
            {photoMeta ? (
              <div className="flex flex-col items-center gap-0.5">
                <span>{formattedDate}</span>
                {photoMeta.location && (
                  <span className="text-white/50 text-xs">{photoMeta.location}</span>
                )}
              </div>
            ) : (
              <span>{lightboxPhotoId}</span>
            )}
            {photoList.length > 1 && (
              <span className="ml-2 text-white/40">
                {currentIndex + 1} / {photoList.length}
              </span>
            )}
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
