// Page styles take corners and spacing from the tokens in theme.css (see shared/DESIGN.md).
const fs = require('fs'), path = require('path'), assert = require('assert');
const root = path.join(__dirname, '..', '..');
const sources = [path.join(root, 'shared/theme.css'), path.join(root, 'index.html')];
for (const d of fs.readdirSync(root)) {
  for (const f of ['template.html', 'src/template.html']) if (fs.existsSync(path.join(root, d, f))) sources.push(path.join(root, d, f));
}
sources.push(path.join(root, 'flashattention-tiling/index.html'));   // written by hand, no template

const bad = [];
for (const file of sources) {
  const text = fs.readFileSync(file, 'utf8');
  const css = file.endsWith('.css') ? text : (text.match(/<style>[\s\S]*?<\/style>/g) || []).join('\n');
  // a raw corner radius is always drift; 1px and 2px are hairline nudges
  for (const m of css.matchAll(/border-radius:[^;}]*?(?<![\w.-])(?:[3-9]|\d\d)px[^;}]*/g)) bad.push(`${path.relative(root, file)}: ${m[0]}`);
  for (const m of css.matchAll(/(?<![\w-])(?:margin|padding|gap)(?:-[a-z]+)?:[^;}]*?(?<![\w.-])(?:4|8|12|16|24|32|48)px[^;}]*/g)) bad.push(`${path.relative(root, file)}: ${m[0]}`);
  // text: page CSS takes its size from a --t-* token (48px and up is a display specimen), and no SVG label is under 12
  for (const m of css.matchAll(/(?<![\w-])font(?:-size)?:\s*(?:\d{3}\s+)?(\d*\.?\d+)(px|rem)/g)) {
    if (m[1] * (m[2] === 'rem' ? 16 : 1) < 48) bad.push(`${path.relative(root, file)}: ${m[0]}`);
  }
  for (const m of text.matchAll(/font-size(?:="|:\s*)(\d*\.?\d+)(?:px|(?=["';]))/g)) {
    if (Number(m[1]) < 12 && Number(m[1]) !== 0) bad.push(`${path.relative(root, file)}: ${m[0]} is under 12px`);
  }
}
assert.deepStrictEqual(bad, [], 'use the --r-*, --s-* and --t-* tokens:\n' + bad.join('\n'));
console.log(`design tokens: ${sources.length} files OK`);
