import { useState } from "react";
import { motion } from "framer-motion";
import { useSearchStore } from "../stores/searchStore";
import { photoCard } from "../lib/animations";
import { cn } from "../lib/cn";

interface PhotoCardProps {
  photoId: string;
  large?: boolean;
}

export function PhotoCard({ photoId, large = false }: PhotoCardProps) {
  const [loaded, setLoaded] = useState(false);
  const setLightbox = useSearchStore((s) => s.setLightbox);

  return (
    <motion.div
      variants={photoCard}
      initial="hidden"
      animate="visible"
      exit="exit"
      className={cn(
        "relative rounded-xl overflow-hidden cursor-pointer group ring-1 ring-black/[0.06] dark:ring-white/[0.06] shadow-[0_1px_4px_rgba(0,0,0,0.08)] hover:shadow-[0_4px_16px_rgba(0,0,0,0.12)] dark:shadow-[0_1px_4px_rgba(0,0,0,0.3)] dark:hover:shadow-[0_4px_16px_rgba(0,0,0,0.5)] transition-shadow duration-200",
        large ? "aspect-[4/3]" : "aspect-square"
      )}
      onClick={() => setLightbox(photoId)}
      whileHover={{ scale: 1.02 }}
      transition={{ type: "spring", stiffness: 400, damping: 24 }}
    >
      {/* Skeleton */}
      {!loaded && <div className="absolute inset-0 skeleton rounded-xl" />}

      <img
        src={`/api/photos/${photoId}`}
        alt={photoId}
        className={cn(
          "w-full h-full object-cover transition-opacity duration-300",
          loaded ? "opacity-100" : "opacity-0"
        )}
        loading="lazy"
        onLoad={() => setLoaded(true)}
      />

      {/* Hover overlay — ID shown only on hover */}
      <div className="absolute inset-0 bg-gradient-to-t from-black/50 via-transparent to-transparent opacity-0 group-hover:opacity-100 transition-opacity duration-200">
        <span className="absolute bottom-2 left-2 text-[10px] font-mono text-white/90 drop-shadow-sm">
          {photoId}
        </span>
      </div>
    </motion.div>
  );
}
