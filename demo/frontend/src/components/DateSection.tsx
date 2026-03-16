import type { DateGroup } from "../api/types";
import { DateHeader } from "./DateHeader";
import { GalleryTile } from "./GalleryTile";
import { useGalleryStore } from "../stores/galleryStore";

const sizeMap = {
  3: { min: 220, max: 340 },
  5: { min: 150, max: 240 },
  7: { min: 100, max: 170 },
} as const;

export function DateSection({ group }: { group: DateGroup }) {
  const gridColumns = useGalleryStore((s) => s.gridColumns);
  const { min, max } = sizeMap[gridColumns];

  return (
    <section className="mb-4" style={{ contentVisibility: "auto", containIntrinsicSize: "auto 300px" }}>
      <DateHeader date={group.date} />
      <div
        className="px-4 lg:px-6 2xl:px-10 pt-1.5 grid gap-1.5"
        style={{ gridTemplateColumns: `repeat(auto-fit, minmax(${min}px, ${max}px))` }}
      >
        {group.photos.map((photo) => (
          <GalleryTile key={photo.id} photoId={photo.id} />
        ))}
      </div>
    </section>
  );
}
