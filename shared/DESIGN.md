# ml-viz design rules

The tokens live in `theme.css`. Pages use them and add only what is particular to that page.

## Spacing
| token | px | use |
|---|---|---|
| `--s-1` | 4 | a title and its own description, a label and its control |
| `--s-2` | 8 | buttons in a row, chips, KPI tiles |
| `--s-3` | 12 | blocks inside a card |
| `--s-4` | 16 | between cards |
| `--s-5` `--s-6` `--s-7` | 24 32 48 | page sections and the end of the page |

A card spaces its own children. Do not add a top or bottom margin to something placed directly in a card.
Inside a wrapper that is not a card, use `.mt`.

## Text
| token | px | use |
|---|---|---|
| `--t-xs` | 12 | chart labels, badges, column heads. Nothing is smaller |
| `--t-s` | 13 | legends, control labels |
| `--t-m` | 14 | controls, notes, tables |
| `--t-l` | 16 | body text, `h3` |
| `--t-xl` | 20 | `h2`, headline numbers |

The page title scales with the screen. SVG charts scale with their width, so a 12 inside a shrunken chart draws smaller.

## Icons
Few, and next to words except in the top bar: theme (sun or moon), copy link, external link, play, pause, stop. They come from `theme.css`; a page adds no markup.
Links that open a new tab get the arrow automatically. The theme and "Copy link" buttons show only their icons at every width; they keep spoken labels and say what they do on hover. A plain copy turns the link icon into a tick; a warning after copying shows its words.

## Corners
`--r-s` 4 (swatches, highlights, bars), `--r-m` 8 (controls, inset boxes), `--r-l` 12 (cards), `--r-pill` (tabs, badges, status pills).

## Borders and fills: what a thing is should show
| looks like | means |
|---|---|
| `--line-strong` edge | you can press it or type in it |
| `--line` edge and shadow | a card |
| `--surface-2` fill, no edge | something to read: a result, formula or output |
| solid ink | chosen (tab, segment, preset) |
| solid accent | the main action |

Controls are `--control-h` tall: 36, 40 on narrow screens, 44 for touch. Keyboard focus is one accent outline, set once for everything.

## Badges
A badge says where a number came from (measured, simulated, published). It is tinted, square-cornered and has no edge, because it cannot be pressed.

## Shared pieces
`.card` `.grid` `.split` `.row` `.row-head` `.controls` `.ctl` `.seg` `.btn` `.tabs` `.kpi` `.pill` `.badge` `.legend`
`table.t` `.callout` `.stepline` `.formula` `.progress`. Check here before writing a new class in a page.
