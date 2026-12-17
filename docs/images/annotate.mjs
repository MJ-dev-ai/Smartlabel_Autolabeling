// Rebuild documentation callouts without changing the captured UI pixels.
// Usage: node docs/images/annotate.mjs
import { readFile, writeFile } from 'node:fs/promises';

const root = new URL('./', import.meta.url);
const colors = ['#ffca55', '#63d8ff', '#c79bff', '#65edb0', '#ff8f9d', '#ffca55'];
const image = async name => `data:image/png;base64,${(await readFile(new URL(name, root))).toString('base64')}`;
const box = (x, y, width, height, number, badgeX = x - 29, badgeY = y + 4) => {
  const color = colors[(number - 1) % colors.length];
  return `<rect x="${x}" y="${y}" width="${width}" height="${height}" rx="4" fill="none" stroke="${color}" stroke-width="3"/>
    <rect x="${badgeX}" y="${badgeY}" width="25" height="25" rx="4" fill="${color}"/>
    <text x="${badgeX + 12.5}" y="${badgeY + 18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="18" font-weight="700" fill="#14202b">${number}</text>`;
};
async function figure(name, source, view, boxes, title) {
  const [x, y, width, height] = view;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="${x} ${y} ${width} ${height}" role="img">
    <title>${title}</title>
    <image width="1502" height="932" href="${await image(source)}"/>
    ${boxes.map(args => box(...args)).join('\n')}
  </svg>`;
  await writeFile(new URL(name, root), svg);
}
await figure('overview.svg', 'review.png', [0, 0, 1502, 932], [
  [9, 76, 1482, 40, 1, 12, 43], [9, 132, 280, 573, 2, 265, 135], [303, 132, 768, 635, 3, 310, 140],
  [1085, 132, 405, 751, 4, 1458, 135], [555, 780, 266, 102, 5], [9, 709, 280, 179, 6, 305, 712],
], 'Actual RT-DETRv4 review screen: toolbar, controls, canvas, explorer, review actions and results');
await figure('canvas-controls.svg', 'canvas-menu.png', [760, 620, 290, 265], [
  [883, 652, 68, 210, 1, 850, 652], [895, 734, 125, 87, 2, 1025, 734],
], 'Selected Scratch box with resize handles and the actual class-change and delete context menu');
await figure('explorer-controls.svg', 'workspace.png', [1058, 130, 439, 756], [
  [1091, 167, 395, 71, 1], [1091, 287, 395, 81, 2],
  [1091, 374, 395, 79, 3], [1091, 456, 395, 383, 4], [1091, 842, 395, 38, 5],
], 'Labeling and File Explorer: class, folders, search and filter, counts and rescan');

await figure('ratio-setting.svg', 'ratio-dialog.png', [595, 365, 295, 185], [
  [617, 455, 248, 35, 1, 596, 455],
], 'Actual 3.0 percent image ratio setting');
await figure('progress-detail.svg', 'autolabel-progress.png', [4, 704, 292, 188], [
  [10, 710, 279, 137, 1, 269, 854],
], 'Actual in-progress result: 10 of 87 images and 14 candidates');
await figure('result-detail.svg', 'autolabel-result.png', [4, 704, 292, 188], [
  [10, 710, 279, 137, 1, 269, 854],
], 'Actual completed result: 87 of 87 images and 134 candidates');
