// Built-in compact 8x8 monochrome bitmap font (ASCII 32..127) for `parts/ui/hud.hull`.
// Zero external font assets; works identically in browsers and headless Dawn VQA.

export const HUD_FONT_FIRST_CHAR = 32;
export const HUD_FONT_GLYPH_COUNT = 96;

// Compact 8-row hex glyph definitions for uppercase/digits/punctuation (lowercase maps cleanly to uppercase
// or distinct glyphs so HUD labels, FPS counters, scores, and damage numbers stay crisp at any scale).
const GLYPH_HEX: Readonly<Record<string, readonly [number, number]>> = {
  " ": [0x00000000, 0x00000000], "!": [0x18181818, 0x00180018], "\"": [0x00006666, 0x00000000],
  "#": [0x7e242400, 0x0024247e], "$": [0x3c403e18, 0x187c023c], "%": [0x08106262, 0x00464620],
  "&": [0x38283800, 0x003a4c44], "'": [0x00001818, 0x00000000], "(": [0x18180c06, 0x00060c18],
  ")": [0x18183060, 0x00603018], "*": [0x3c660000, 0x0000663c], "+": [0x7e181800, 0x00001818],
  ",": [0x00000000, 0x30181800], "-": [0x7e000000, 0x00000000], ".": [0x00000000, 0x00181800],
  "/": [0x08040200, 0x00402010],
  "0": [0x6e66663c, 0x003c6676], "1": [0x18183818, 0x007e1818], "2": [0x0c06663c, 0x007e6030],
  "3": [0x1c06663c, 0x003c6606], "4": [0x66361e0c, 0x0006067f], "5": [0x7c60607e, 0x003c6606],
  "6": [0x7c60663c, 0x003c6666], "7": [0x0c06067e, 0x00181818], "8": [0x3c66663c, 0x003c6666],
  "9": [0x3e66663c, 0x003c6606],
  ":": [0x00181800, 0x00181800], ";": [0x00181800, 0x30181800], "<": [0x30180c06, 0x00060c18],
  "=": [0x007e0000, 0x00007e00], ">": [0x0c183060, 0x00603018], "?": [0x0c06663c, 0x00180018],
  "@": [0x6e66663c, 0x003c606e],
  "A": [0x66663c18, 0x0066667e], "B": [0x7c66667c, 0x007c6666], "C": [0x6060663c, 0x003c6660],
  "D": [0x66666678, 0x00786666], "E": [0x7c60607e, 0x007e6060], "F": [0x7c60607e, 0x00606060],
  "G": [0x6e60663c, 0x003e6666], "H": [0x7e666666, 0x00666666], "I": [0x1818183c, 0x003c1818],
  "J": [0x0606061e, 0x003c6666], "K": [0x786c6666, 0x0066666c], "L": [0x60606060, 0x007e6060],
  "M": [0x6b7f7763, 0x00636363], "N": [0x7e766666, 0x0066666e], "O": [0x6666663c, 0x003c6666],
  "P": [0x7c66667c, 0x00606060], "Q": [0x6666663c, 0x003a6c66], "R": [0x7c66667c, 0x00666c78],
  "S": [0x3c60663c, 0x003c6606], "T": [0x1818187e, 0x00181818], "U": [0x66666666, 0x003c6666],
  "V": [0x66666666, 0x00183c66], "W": [0x6b636363, 0x0036777f], "X": [0x183c6666, 0x0066663c],
  "Y": [0x183c6666, 0x00181818], "Z": [0x180c067e, 0x007e6030],
  "[": [0x3030303c, 0x003c3030], "\\": [0x10204000, 0x00020408], "]": [0x0c0c0c3c, 0x003c0c0c],
  "^": [0x00663c18, 0x00000000], "_": [0x00000000, 0x7e000000], "`": [0x00001830, 0x00000000],
  "{": [0x3018180e, 0x000e1818], "|": [0x18181818, 0x00181818], "}": [0x0c181870, 0x00701818],
  "~": [0x004c3200, 0x00000000],
};

/** Builds the `(lo, hi)` `Uint32Array(256)` tables matching `gpu hull HudFontGlyphs[256]`. */
export function buildHudFontAtlas(): { readonly lo: Uint32Array; readonly hi: Uint32Array } {
  const lo = new Uint32Array(256);
  const hi = new Uint32Array(256);
  for (let code = HUD_FONT_FIRST_CHAR; code < 128; code++) {
    const ch = String.fromCharCode(code);
    const pair = GLYPH_HEX[ch] ?? GLYPH_HEX[ch.toUpperCase()] ?? [0, 0];
    lo[code] = pair[0] >>> 0;
    hi[code] = pair[1] >>> 0;
  }
  return { lo, hi };
}
