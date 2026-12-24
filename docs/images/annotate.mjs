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
    <image width="1536" height="960" href="${await image(source)}"/>
${boxes.map(args => box(...args)).join('\n')}
  </svg>`;
  await writeFile(new URL(name, root), svg);
}
await figure('overview.svg', 'review.png', [0, 0, 1536, 960], [
  [10, 48, 1516, 32, 1, 12, 19], [10, 101, 300, 631, 2, 278, 75],
  [314, 163, 888, 636, 3, 319, 169], [1206, 101, 320, 815, 4, 1495, 75],
  [314, 805, 888, 111, 5, 319, 811], [7, 732, 298, 187, 6, 308, 738],
], '후보 검수 화면과 주요 조작 영역');
await figure('canvas-controls.svg', 'canvas-menu.png', [671, 435, 328, 521], [
  [703, 516, 110, 91, 1, 674, 516], [811, 471, 160, 465, 2, 812, 443],
], '선택한 박스의 크기 조절 핸들과 클래스 변경·삭제 메뉴');
await figure('explorer-controls.svg', 'workspace.png', [1192, 101, 340, 815], [
  [1222, 143, 296, 32, 1, 1194, 146], [1222, 544, 296, 32, 2, 1194, 547],
  [1222, 584, 296, 32, 3, 1194, 587], [1222, 624, 296, 217, 4, 1194, 626],
  [1222, 874, 296, 32, 5, 1194, 877],
], '클래스 선택, 이미지 효과, 파일 탐색과 내보내기');
await figure('ratio-setting.svg', 'ratio-dialog.png', [619, 406, 298, 148], [],
  '오토라벨링 비율 설정 대화상자의 기본값 3.0%');
await figure('progress-detail.svg', 'autolabel-progress.png', [7, 732, 298, 187], [],
  '후보 생성 진행 예시 · 7장 중 3장 처리');
await figure('result-detail.svg', 'autolabel-result.png', [7, 732, 298, 187], [],
  '후보 생성 완료 예시 · 7장 처리, 검수 대기 라벨 7개');
