export function DateHeader({ date }: { date: string }) {
  const formatted = new Date(date + "T00:00:00").toLocaleDateString("en-US", {
    weekday: "long",
    month: "long",
    day: "numeric",
    year: "numeric",
  });

  return (
    <div className="sticky top-0 z-10 px-4 lg:px-6 2xl:px-10 py-2.5 bg-[var(--color-glass-bg)] backdrop-blur-xl backdrop-saturate-150">
      <h3 className="text-[13px] font-semibold tracking-tight text-[var(--color-text-primary)]">
        {formatted}
      </h3>
    </div>
  );
}
