/**
 * Synchronously snapshot a canvas as a PNG blob.
 *
 * Uses toDataURL rather than toBlob: on a busy GPU canvas toBlob's callback can be
 * delayed indefinitely (observed on software-rendered WebGL2 in CI), while toDataURL
 * reads the pixels back in the same task.
 */
export function canvasToPngBlob(canvas: HTMLCanvasElement): Blob | null {
  try {
    const dataUrl = canvas.toDataURL('image/png');
    const comma = dataUrl.indexOf(',');
    if (comma < 0) return null;
    const bin = atob(dataUrl.slice(comma + 1));
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Blob([bytes], { type: 'image/png' });
  } catch {
    return null;
  }
}
