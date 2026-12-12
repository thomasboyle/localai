| Pair | FG | BG | Ratio | Need | WCAG |
|---|---|---|---:|---:|---|
| body text on main bg | `#3d5842` | `#f1ebe1` | 6.63:1 | 4.5:1 | AA |
| body text on cards/input/asst | `#3d5842` | `#ffffff` | 7.86:1 | 4.5:1 | AA |
| sidebar/user bubble body + muted | `#3d5842` | `#c0cfb2` | 4.79:1 | 4.5:1 | AA |
| strong titles on main | `#334937` | `#f1ebe1` | 8.24:1 | 4.5:1 | AA |
| strong titles on cards | `#334937` | `#ffffff` | 9.77:1 | 4.5:1 | AA |
| muted on main | `#5a6d58` | `#f1ebe1` | 4.71:1 | 4.5:1 | AA |
| muted on cards | `#5a6d58` | `#ffffff` | 5.58:1 | 4.5:1 | AA |
| primary button / active row label+icons | `#ffffff` | `#44624a` | 6.79:1 | 4.5:1 | AA |
| links on main | `#44624a` | `#f1ebe1` | 5.73:1 | 4.5:1 | AA |
| links on cards | `#44624a` | `#ffffff` | 6.79:1 | 4.5:1 | AA |
| stats chip fg on white chip | `#3d5842` | `#ffffff` | 7.86:1 | 4.5:1 | AA |
| error on main | `#5c4033` | `#f1ebe1` | 7.92:1 | 4.5:1 | AA |
| error on cards | `#5c4033` | `#ffffff` | 9.39:1 | 4.5:1 | AA |
| error in sidebar | `#5c4033` | `#c0cfb2` | 5.73:1 | 4.5:1 | AA |
| large muted caret on cream | `#768e73` | `#f1ebe1` | 3.01:1 | 3.0:1 | AA |
| warn text on main | `#5c4a20` | `#f1ebe1` | 7.21:1 | 4.5:1 | AA |
| warn text on cards | `#5c4a20` | `#ffffff` | 8.55:1 | 4.5:1 | AA |
| warn chrome on cream (UI) | `#7e6c3c` | `#f1ebe1` | 4.32:1 | 3.0:1 | AA |
| warn chrome on white (UI) | `#7e6c3c` | `#ffffff` | 5.13:1 | 3.0:1 | AA |
| warn chrome on sidebar (UI) | `#7e6c3c` | `#c0cfb2` | 3.13:1 | 3.0:1 | AA |

All listed pairs meet WCAG AA: **True**.

Note: raw `#44624a` on `#c0cfb2` = 4.14:1 (fails body 4.5:1); sidebar/user text uses `--green-ink` `#3d5842` (4.79:1).

Flags: `--color-danger` `#5c4033` is a warm earth derived from the deep green (not a saturated red). `--color-warn` `#7e6c3c` / `--color-warn-text` `#5c4a20` are muted ambers outside the green/cream bases.
