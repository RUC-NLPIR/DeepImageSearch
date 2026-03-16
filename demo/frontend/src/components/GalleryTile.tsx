import { useState } from "react";
import { useSearchStore } from "../stores/searchStore";

export function GalleryTile({ photoId }: { photoId: string }) {
  const [loaded, setLoaded] = useState(false);
  const setLightbox = useSearchStore((s) => s.setLightbox);

  return (
    <div
      className="aspect-square relative overflow-hidden rounded-lg cursor-pointer bg-[var(--color-surface-secondary)] group"
      onClick={() => setLightbox(photoId)}
    >
      {!loaded && <div className="absolute inset-0 skeleton" />}
      <img
        src={`/api/photos/${photoId}`}
        alt={photoId}
        loading="lazy"
        onLoad={() => setLoaded(true)}
        className={`w-full h-full object-cover transition-all duration-300 group-hover:scale-[1.03] group-hover:brightness-110 ${loaded ? "opacity-100" : "opacity-0"}`}
      />
    </div>
  );
}
