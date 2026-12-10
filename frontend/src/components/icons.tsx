import type { ComponentType } from "react";
import {
  ChartNetwork, ImageReference, Tree, DataEnrichment, Construction, Analytics,
} from "@carbon/icons-react";

type Icon = ComponentType<{ size?: number; className?: string }>;

/** Carbon piktogramos kiekvienam modeliui. */
export const MODEL_ICON: Record<string, Icon> = {
  nn_main: ChartNetwork,
  nn_be_nuotrauku: ImageReference,
  v3_ensemble: DataEnrichment,
  v2_ensemble: Analytics,
  v1_ensemble: Construction,
  baseline_rf: Tree,
};
