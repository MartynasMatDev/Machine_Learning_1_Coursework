import type { ComponentType } from "react";
import { ChartNetwork, ImageReference, Tree } from "@carbon/icons-react";

type Icon = ComponentType<{ size?: number; className?: string }>;

/** Carbon piktogramos kiekvienam modeliui. */
export const MODEL_ICON: Record<string, Icon> = {
  nn_main: ChartNetwork,
  nn_be_nuotrauku: ImageReference,
  baseline_rf: Tree,
};
