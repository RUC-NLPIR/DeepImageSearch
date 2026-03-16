import { motion, AnimatePresence } from "framer-motion";
import { PhotoCard } from "./PhotoCard";
import { staggerContainer } from "../lib/animations";

interface PhotoGridProps {
  photoIds: string[];
}

export function PhotoGrid({ photoIds }: PhotoGridProps) {
  return (
    <motion.div
      variants={staggerContainer}
      initial="hidden"
      animate="visible"
      className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 2xl:grid-cols-7 gap-2"
    >
      <AnimatePresence mode="popLayout">
        {photoIds.map((id) => (
          <PhotoCard key={id} photoId={id} />
        ))}
      </AnimatePresence>
    </motion.div>
  );
}
