---
covers:
  - docs/assets/films/*
  - docs/javascripts/scene-film.js
checks:
  - .claude/skills/verify-site/scripts/film.mjs
---

# The film that opens a post

A film is a 3D animation in one HTML file, `docs/assets/films/NAME.html`, with everything it needs inside. A post with
`hero: NAME` shows its first picture and a start button. `docs/javascripts/scene-film.js` then loads the film into a frame.
`overrides/partials/scenes/NAME.html` holds the button, the bar under the picture and the text of every step.

The one film, `b12x`, comes from `templates/scene-blender` of the `engineer-deck` repo: `web/build.sh OUT site` writes the file.
`site` sets its words in Mulish and Marcellus; without it they get the talk's font. Change the film there, since the same one
runs in Wayne's talk.

## What a film offers the page

`window.film` has `next()`, `back()`, `start()`, `steps` and `step`, and the window gets the event `step` when the step changes. Inside a frame
a tap goes to the next step at once, the old picture dissolves into the new one, and the page keys stay with the page.

## Sub-features

- `film-start` loads nothing large before the reader asks for it.
- `film-steps` go by a tap on the picture, by Back and Next, and by the arrow keys. The last step has the film's own controls.
- `film-past` lets a wheel or a finger on the picture scroll the page. Off screen the film does not draw.
- `film-plain` is the list of the step texts without JavaScript or without WebGL2. With less motion, and on a machine that
  draws below about 7 frames a second (no graphics chip), a step shows its end picture.

## Checking it

Run `check.sh film`. `film.json` has `"pass": true`. Then look at the film itself at 1470 and 390 px: the script reads states and texts, not looks.

## Gotchas

- The list in the partial and the captions in the film say the same words, and the check compares them.
- The two first pictures are captures of the film (`b12x.html?t=4.4`, 1160x652 at 2x and 390x560 at 3x). Make them again when the film changes.
- The caption of step 8 says "(open)" for the pull request. When it merges, the film, the list and the post change together.
- The size on the start button is the file as it is sent, compressed.
