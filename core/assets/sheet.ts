// Pure TypeScript RGBA8 contact sheet packer, alpha-mask coverage analyzer, and frame differ.
// Zero external dependencies, browser/Bun/Node safe.

export interface ContactSheetTileInput {
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
}

export interface PackContactSheetOptions {
  readonly columns?: number;
  readonly padding?: number;
  readonly backgroundRgba?: readonly [number, number, number, number];
}

export interface PackedContactSheet {
  readonly width: number;
  readonly height: number;
  readonly columns: number;
  readonly rows: number;
  readonly padding: number;
  readonly tileWidth: number;
  readonly tileHeight: number;
  readonly rgba: Uint8Array;
}

export interface TileCoverageMetrics {
  readonly foregroundPixels: number;
  readonly totalPixels: number;
  readonly coverageRatio: number;
  readonly bboxMinX: number;
  readonly bboxMinY: number;
  readonly bboxMaxX: number;
  readonly bboxMaxY: number;
  readonly bboxWidthRatio: number;
  readonly bboxHeightRatio: number;
  readonly touchesBorder: boolean;
}

export interface RgbaDiffSummary {
  readonly diffPixels: number;
  readonly totalPixels: number;
  readonly diffRatio: number;
  readonly maxChannelDelta: number;
}

const DEFAULT_SHEET_BG: readonly [number, number, number, number] = [18, 22, 28, 255];

/**
 * Packs uniform-size RGBA8 tiles into a single inspectable RGBA8 contact sheet grid.
 * Fails closed on empty tile lists, non-uniform tile dimensions, or invalid buffer lengths.
 */
export function packContactSheetRgba(
  tiles: readonly ContactSheetTileInput[],
  opts: PackContactSheetOptions = {},
): PackedContactSheet {
  if (tiles.length === 0) {
    throw new RangeError("packContactSheetRgba: requires at least 1 tile");
  }
  const first = tiles[0];
  if (!first) {
    throw new RangeError("packContactSheetRgba: first tile is missing");
  }
  const tileWidth = first.width;
  const tileHeight = first.height;
  if (!Number.isInteger(tileWidth) || tileWidth < 1 || !Number.isInteger(tileHeight) || tileHeight < 1) {
    throw new RangeError(`packContactSheetRgba: invalid tile size ${tileWidth}x${tileHeight}`);
  }
  const expectedTileBytes = tileWidth * tileHeight * 4;
  for (let i = 0; i < tiles.length; i++) {
    const t = tiles[i];
    if (!t || t.width !== tileWidth || t.height !== tileHeight) {
      throw new RangeError(
        `packContactSheetRgba: tile[${i}] size mismatch (expected ${tileWidth}x${tileHeight})`,
      );
    }
    if (t.rgba.byteLength !== expectedTileBytes) {
      throw new RangeError(
        `packContactSheetRgba: tile[${i}] expected ${expectedTileBytes} bytes, got ${t.rgba.byteLength}`,
      );
    }
  }

  const defaultCols =
    tiles.length <= 2 ? tiles.length : tiles.length === 4 ? 2 : Math.min(tiles.length, 4);
  const columns = opts.columns ?? defaultCols;
  if (!Number.isInteger(columns) || columns < 1) {
    throw new RangeError(`packContactSheetRgba: columns must be integer >= 1 (got ${columns})`);
  }
  const padding = opts.padding ?? 4;
  if (!Number.isInteger(padding) || padding < 0) {
    throw new RangeError(`packContactSheetRgba: padding must be integer >= 0 (got ${padding})`);
  }

  const rows = Math.ceil(tiles.length / columns);
  const width = columns * tileWidth + (columns + 1) * padding;
  const height = rows * tileHeight + (rows + 1) * padding;
  const rgba = new Uint8Array(width * height * 4);

  const bg = opts.backgroundRgba ?? DEFAULT_SHEET_BG;
  const bgR = bg[0] & 0xff, bgG = bg[1] & 0xff, bgB = bg[2] & 0xff, bgA = bg[3] & 0xff;
  for (let i = 0; i < rgba.byteLength; i += 4) {
    rgba[i] = bgR; rgba[i + 1] = bgG; rgba[i + 2] = bgB; rgba[i + 3] = bgA;
  }

  const tileRowBytes = tileWidth * 4;
  const sheetRowBytes = width * 4;
  for (let idx = 0; idx < tiles.length; idx++) {
    const tile = tiles[idx];
    if (!tile) continue;
    const col = idx % columns;
    const row = Math.floor(idx / columns);
    const dstX = padding + col * (tileWidth + padding);
    const dstY = padding + row * (tileHeight + padding);
    for (let y = 0; y < tileHeight; y++) {
      const srcStart = y * tileRowBytes;
      const dstStart = (dstY + y) * sheetRowBytes + dstX * 4;
      rgba.set(tile.rgba.subarray(srcStart, srcStart + tileRowBytes), dstStart);
    }
  }

  return { width, height, columns, rows, padding, tileWidth, tileHeight, rgba };
}

/** Computes asset-only coverage and pixel bounding box from an RGBA8 alpha mask (`a >= threshold`). */
export function computeAlphaMaskCoverage(
  rgba: Uint8Array,
  width: number,
  height: number,
  alphaThreshold = 1,
): TileCoverageMetrics {
  const expected = width * height * 4;
  if (width < 1 || height < 1 || rgba.byteLength !== expected) {
    throw new RangeError(`computeAlphaMaskCoverage: invalid buffer for ${width}x${height}`);
  }
  let foregroundPixels = 0;
  let minX = width, minY = height, maxX = -1, maxY = -1;
  for (let y = 0; y < height; y++) {
    const rowOff = y * width * 4;
    for (let x = 0; x < width; x++) {
      if ((rgba[rowOff + x * 4 + 3] ?? 0) >= alphaThreshold) {
        foregroundPixels += 1;
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
    }
  }
  const totalPixels = width * height;
  if (foregroundPixels === 0) {
    return {
      foregroundPixels: 0, totalPixels, coverageRatio: 0,
      bboxMinX: 0, bboxMinY: 0, bboxMaxX: 0, bboxMaxY: 0,
      bboxWidthRatio: 0, bboxHeightRatio: 0, touchesBorder: false,
    };
  }
  return {
    foregroundPixels,
    totalPixels,
    coverageRatio: foregroundPixels / totalPixels,
    bboxMinX: minX,
    bboxMinY: minY,
    bboxMaxX: maxX,
    bboxMaxY: maxY,
    bboxWidthRatio: (maxX - minX + 1) / width,
    bboxHeightRatio: (maxY - minY + 1) / height,
    touchesBorder: minX === 0 || minY === 0 || maxX === width - 1 || maxY === height - 1,
  };
}

/** Compares two equal-length RGBA8 buffers and counts pixels exceeding `channelTolerance`. */
export function diffRgbaFrames(
  a: Uint8Array,
  b: Uint8Array,
  channelTolerance = 2,
): RgbaDiffSummary {
  if (a.byteLength !== b.byteLength || a.byteLength % 4 !== 0) {
    throw new RangeError(
      `diffRgbaFrames: buffers must have equal RGBA8 lengths (got ${a.byteLength} vs ${b.byteLength})`,
    );
  }
  const totalPixels = a.byteLength / 4;
  let diffPixels = 0;
  let maxChannelDelta = 0;
  for (let i = 0; i < a.byteLength; i += 4) {
    const dr = Math.abs((a[i] ?? 0) - (b[i] ?? 0));
    const dg = Math.abs((a[i + 1] ?? 0) - (b[i + 1] ?? 0));
    const db = Math.abs((a[i + 2] ?? 0) - (b[i + 2] ?? 0));
    const da = Math.abs((a[i + 3] ?? 0) - (b[i + 3] ?? 0));
    const d = Math.max(dr, dg, db, da);
    if (d > maxChannelDelta) maxChannelDelta = d;
    if (d > channelTolerance) diffPixels += 1;
  }
  return {
    diffPixels,
    totalPixels,
    diffRatio: totalPixels > 0 ? diffPixels / totalPixels : 0,
    maxChannelDelta,
  };
}
