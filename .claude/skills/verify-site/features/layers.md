# The seven layers that open the poteto post

`/blog/poteto-seven-layers/` (front matter `hero: layers`) opens with eight stacked plates: the seven
layers and human review. Each of the ten steps opens one plate, and its scene plays once.
`overrides/partials/layers.html` holds the words, `docs/javascripts/layers.js` the drawing.

## Sub-features

- `layers-steps` are Back and Next, a click on a plate or its name, a swipe, and the arrow keys while the focus is in the picture.
- `layers-map` keeps every plate on screen, so the reader sees where the open one stands.
- `layers-plain` shows the end picture at once with less motion, and a list of the ten texts without JavaScript.

## Driving it with ego-browser

Run `check.sh layers`. `layers.json` has `"pass": true`.
Look at the captures too: the script checks states and boxes, not looks. A swipe is not driven.

## Gotchas

- Each layer plays its own mechanism. The same motion at every step is what Wayne rejected.
- `.layers__text` has a fixed smallest height, so the buttons stay under the thumb from step to step.
  A longer text in the partial may need more of it at phone width; the check on the buttons says so.
- The post is made by `tools/refresh_vault_posts.sh`: `--hero layers` sets the front matter, and
  `--drop-block` takes out the note's own Figure 1, which this picture replaces.
