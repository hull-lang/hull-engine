// Advisory frame readability telemetry for sRGB RGBA8 framebuffers.
// Pure diagnostic measurement — never enforces art-direction pass/fail clamps.

export interface FrameReadabilityMetrics {
  readonly meanLuma: number;
  readonly p10Luma: number;
  readonly p50Luma: number;
  readonly p90Luma: number;
  readonly contrastRatio: number;
  readonly meanSaturation: number;
  readonly p90Saturation: number;
  readonly edgeDensity: number;
  readonly clippedBlackRatio: number;
  readonly clippedWhiteRatio: number;
  readonly nonBlackRatio: number;
}

const HIST_BINS = 1024;
const HIST_MAX_BIN = HIST_BINS - 1;
const EDGE_GRADIENT_THRESHOLD = 0.1;

/** Precomputed IEC 61966-2-1 sRGB [0..255] -> linear [0..1] LUT for WCAG / Rec. 709 luminance. */
const SRGB_TO_LINEAR = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_TO_LINEAR[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function percentileFromHist(hist: Uint32Array, totalCount: number, q: number): number {
  if (totalCount <= 0) return 0;
  const target = Math.min(totalCount, Math.max(1, Math.ceil(totalCount * q)));
  let acc = 0;
  for (let b = 0; b < HIST_BINS; b++) {
    acc += hist[b] ?? 0;
    if (acc >= target) {
      return b / HIST_MAX_BIN;
    }
  }
  return 1;
}

/**
 * Measures linearized Rec. 709 relative luminance distribution, WCAG contrast ratio
 * `(p90Luma + 0.05) / (p10Luma + 0.05)`, HSV saturation, edge density, and clipping ratios
 * on an sRGB RGBA8 image buffer (`width * height * 4` bytes).
 * Advisory telemetry only: imposes zero art-direction bounds.
 */
export function measureFrameReadability(
  rgba: Uint8Array,
  width: number,
  height: number,
): FrameReadabilityMetrics {
  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    throw new RangeError(`Invalid frame dimensions: ${width}x${height} (expected positive integers)`);
  }
  const pixelCount = width * height;
  const requiredBytes = pixelCount * 4;
  if (rgba.byteLength < requiredBytes) {
    throw new RangeError(
      `RGBA buffer truncated (${rgba.byteLength}B < ${requiredBytes}B for ${width}x${height})`,
    );
  }

  const lumaHist = new Uint32Array(HIST_BINS);
  const satHist = new Uint32Array(HIST_BINS);
  let prevRow = new Float32Array(width);
  let currRow = new Float32Array(width);

  let sumLuma = 0;
  let sumSat = 0;
  let clippedBlackCount = 0;
  let clippedWhiteCount = 0;
  let nonBlackCount = 0;
  let edgeCount = 0;

  for (let y = 0; y < height; y++) {
    const rowOff = y * width * 4;
    for (let x = 0; x < width; x++) {
      const off = rowOff + x * 4;
      const r8 = rgba[off] ?? 0;
      const g8 = rgba[off + 1] ?? 0;
      const b8 = rgba[off + 2] ?? 0;

      if (r8 === 0 && g8 === 0 && b8 === 0) {
        clippedBlackCount++;
      } else {
        nonBlackCount++;
        if (r8 === 255 && g8 === 255 && b8 === 255) {
          clippedWhiteCount++;
        }
      }

      const rLin = SRGB_TO_LINEAR[r8] ?? 0;
      const gLin = SRGB_TO_LINEAR[g8] ?? 0;
      const bLin = SRGB_TO_LINEAR[b8] ?? 0;
      const luma = 0.2126 * rLin + 0.7152 * gLin + 0.0722 * bLin;

      const max8 = r8 > g8 ? (r8 > b8 ? r8 : b8) : (g8 > b8 ? g8 : b8);
      const min8 = r8 < g8 ? (r8 < b8 ? r8 : b8) : (g8 < b8 ? g8 : b8);
      const sat = max8 > 0 ? (max8 - min8) / max8 : 0;

      currRow[x] = luma;
      sumLuma += luma;
      sumSat += sat;

      const lumaBin = Math.min(HIST_MAX_BIN, Math.max(0, Math.round(luma * HIST_MAX_BIN)));
      const satBin = Math.min(HIST_MAX_BIN, Math.max(0, Math.round(sat * HIST_MAX_BIN)));
      lumaHist[lumaBin] = (lumaHist[lumaBin] ?? 0) + 1;
      satHist[satBin] = (satHist[satBin] ?? 0) + 1;
    }

    if (y > 0) {
      for (let x = 0; x < width; x++) {
        const cur = prevRow[x] ?? 0;
        const dx = x + 1 < width ? (prevRow[x + 1] ?? 0) - cur : 0;
        const dy = (currRow[x] ?? 0) - cur;
        if (Math.hypot(dx, dy) >= EDGE_GRADIENT_THRESHOLD) {
          edgeCount++;
        }
      }
    }

    const tmp = prevRow;
    prevRow = currRow;
    currRow = tmp;
  }

  for (let x = 0; x < width; x++) {
    const cur = prevRow[x] ?? 0;
    const dx = x + 1 < width ? (prevRow[x + 1] ?? 0) - cur : 0;
    if (Math.abs(dx) >= EDGE_GRADIENT_THRESHOLD) {
      edgeCount++;
    }
  }

  const p10Luma = percentileFromHist(lumaHist, pixelCount, 0.1);
  const p50Luma = percentileFromHist(lumaHist, pixelCount, 0.5);
  const p90Luma = percentileFromHist(lumaHist, pixelCount, 0.9);
  const p90Saturation = percentileFromHist(satHist, pixelCount, 0.9);
  const contrastRatio = (p90Luma + 0.05) / (p10Luma + 0.05);

  return {
    meanLuma: sumLuma / pixelCount,
    p10Luma,
    p50Luma,
    p90Luma,
    contrastRatio,
    meanSaturation: sumSat / pixelCount,
    p90Saturation,
    edgeDensity: edgeCount / pixelCount,
    clippedBlackRatio: clippedBlackCount / pixelCount,
    clippedWhiteRatio: clippedWhiteCount / pixelCount,
    nonBlackRatio: nonBlackCount / pixelCount,
  };
}
