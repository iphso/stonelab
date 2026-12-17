// Exit non-zero unless this Leg1D has every feature a validation row needs.
//   npx tsx scripts/exhaust/validation-gate.ts noNeutralHeatBath,neutralEscape,frontConstraint
import { LEG1D_FEATURES } from "../../src/edge";
const need = (process.argv[2] ?? "").split(",").filter(Boolean) as (keyof typeof LEG1D_FEATURES)[];
const missing = need.filter((k) => !LEG1D_FEATURES[k]);
console.log(JSON.stringify({ features: LEG1D_FEATURES, need, missing }));
process.exit(missing.length ? 3 : 0);
