// Datasets too large or not ours to ship live in one directory outside git:
// $STONELAB_DATA, default <repo>/data/external. `scripts/fetch-data.sh` downloads the public
// ones; tests that need a dataset skip when it is missing.
import { existsSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

export const DATA_DIR = process.env.STONELAB_DATA ?? fileURLToPath(new URL("../../../data/external/", import.meta.url));
export const dataPath = (...p: string[]) => join(DATA_DIR, ...p);
export const haveData = (...p: string[]) => existsSync(dataPath(...p));
