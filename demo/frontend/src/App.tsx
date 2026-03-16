import { useEffect } from "react";
import { useSearchStore } from "./stores/searchStore";
import { useGalleryStore } from "./stores/galleryStore";
import { NavBar } from "./components/NavBar";
import { GalleryView } from "./components/GalleryView";
import { GridDensityControl } from "./components/GridDensityControl";
import { SearchOverlay } from "./components/SearchOverlay";
import { Lightbox } from "./components/Lightbox";

export default function App() {
  const darkMode = useSearchStore((s) => s.darkMode);
  const fetchInfo = useSearchStore((s) => s.fetchInfo);
  const fetchLibrary = useGalleryStore((s) => s.fetchLibrary);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
  }, [darkMode]);

  useEffect(() => {
    fetchInfo();
    fetchLibrary();
  }, [fetchInfo, fetchLibrary]);

  return (
    <div className="h-screen flex flex-col bg-[var(--color-surface)] text-[var(--color-text-primary)] transition-colors duration-300">
      <NavBar />
      <GalleryView />
      <GridDensityControl />
      <SearchOverlay />
      <Lightbox />
    </div>
  );
}
