import { create } from "zustand";
import type { DateGroup, LibraryResponse } from "../api/types";
import { useSearchStore } from "./searchStore";

interface GalleryState {
  groups: DateGroup[];
  nextCursor: string | null;
  totalPhotos: number;
  loading: boolean;
  gridColumns: 3 | 5 | 7;
  searchOverlayOpen: boolean;

  fetchLibrary: (cursor?: string) => Promise<void>;
  setGridColumns: (n: 3 | 5 | 7) => void;
  openSearch: () => void;
  closeSearch: () => void;

  /** Flat list of all photo IDs in gallery order */
  allPhotoIds: () => string[];
}

const savedColumns = localStorage.getItem("galleryGridColumns");
const defaultColumns = savedColumns ? (Number(savedColumns) as 3 | 5 | 7) : 3;

export const useGalleryStore = create<GalleryState>((set, get) => ({
  groups: [],
  nextCursor: null,
  totalPhotos: 0,
  loading: false,
  gridColumns: defaultColumns,
  searchOverlayOpen: false,

  fetchLibrary: async (cursor?: string) => {
    const state = get();
    if (state.loading) return;
    set({ loading: true });

    try {
      const params = new URLSearchParams();
      if (cursor) params.set("cursor", cursor);
      params.set("limit", "200");
      const res = await fetch(`/api/library?${params}`);
      const data: LibraryResponse = await res.json();

      if (cursor) {
        // Append to existing groups
        set((s) => ({
          groups: [...s.groups, ...data.groups],
          nextCursor: data.nextCursor,
          totalPhotos: data.totalPhotos,
          loading: false,
        }));
      } else {
        set({
          groups: data.groups,
          nextCursor: data.nextCursor,
          totalPhotos: data.totalPhotos,
          loading: false,
        });
      }
    } catch {
      set({ loading: false });
    }
  },

  setGridColumns: (n) => {
    localStorage.setItem("galleryGridColumns", String(n));
    set({ gridColumns: n });
  },

  openSearch: () => set({ searchOverlayOpen: true }),

  closeSearch: () => {
    set({ searchOverlayOpen: false });
    useSearchStore.getState().reset();
  },

  allPhotoIds: () => {
    return get().groups.flatMap((g) => g.photos.map((p) => p.id));
  },
}));
