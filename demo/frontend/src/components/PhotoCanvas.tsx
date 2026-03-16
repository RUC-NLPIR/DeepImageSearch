import { AnimatePresence, motion } from "framer-motion";
import { useSearchStore } from "../stores/searchStore";
import { ResultsHero } from "./ResultsHero";
import { StepItem } from "./StepItem";
import { stepEnter } from "../lib/animations";

/** 3-dot orbit spinner */
function OrbitSpinner() {
  const dots = [
    { delay: 0, angle: 0 },
    { delay: 0.2, angle: (2 * Math.PI) / 3 },
    { delay: 0.4, angle: (4 * Math.PI) / 3 },
  ];
  return (
    <div className="relative w-8 h-8">
      {dots.map((dot, i) => (
        <motion.div
          key={i}
          className="absolute top-1/2 left-1/2 w-[6px] h-[6px] -ml-[3px] -mt-[3px] rounded-full bg-accent-gradient"
          animate={{
            x: [0, Math.cos(dot.angle) * 12, Math.cos(dot.angle + Math.PI) * 12, 0],
            y: [0, Math.sin(dot.angle) * 12, Math.sin(dot.angle + Math.PI) * 12, 0],
            scale: [0.6, 1.1, 0.8, 0.6],
            opacity: [0.4, 1, 0.6, 0.4],
          }}
          transition={{
            duration: 1.8,
            repeat: Infinity,
            delay: dot.delay,
            ease: "easeInOut",
          }}
        />
      ))}
    </div>
  );
}

export function PhotoCanvas() {
  const status = useSearchStore((s) => s.status);
  const steps = useSearchStore((s) => s.steps);
  const resultPhotoIds = useSearchStore((s) => s.resultPhotoIds);
  const resultExplanation = useSearchStore((s) => s.resultExplanation);
  const errorMessage = useSearchStore((s) => s.errorMessage);

  const activeStep = steps.find((s) => s.status === "active");

  return (
    <div className="min-h-full p-5 md:p-7">
      <AnimatePresence mode="wait">
        {status === "searching" && activeStep && (
          <motion.div
            key={activeStep.id}
            variants={stepEnter}
            initial="hidden"
            animate="visible"
            exit="exit"
          >
            <StepItem step={activeStep} mainView />
          </motion.div>
        )}

        {status === "searching" && !activeStep && (
          <motion.div
            key="initial-spinner"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0, filter: "blur(6px)", scale: 0.9, transition: { duration: 0.3, ease: "easeIn" } }}
            className="flex items-center justify-center h-48"
          >
            <div className="flex flex-col items-center gap-4">
              <OrbitSpinner />
              <motion.p
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                transition={{ delay: 0.3 }}
                className="text-sm text-[var(--color-text-tertiary)]"
              >
                Searching…
              </motion.p>
            </div>
          </motion.div>
        )}

        {status === "done" && (
          <motion.div
            key="results"
            variants={stepEnter}
            initial="hidden"
            animate="visible"
          >
            <ResultsHero photoIds={resultPhotoIds} explanation={resultExplanation} />
          </motion.div>
        )}

        {status === "error" && (
          <motion.div
            key="error"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            className="flex items-center justify-center h-48"
          >
            <p className="text-sm text-red-500">
              {errorMessage || "An error occurred"}
            </p>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
