// Fire rendering: blackbody emission + soot scattering ray marched, the fuel and ground it lights,
// sparks and spray; flipbook export.
export { FireRenderer, DEFAULT_LOOK, type Look, type SkyColors, type FireLight } from "./renderer.js";
export { captureFlipbook, type Flipbook, type FlipbookOptions } from "./flipbook.js";
export { encodePng } from "./png.js";
