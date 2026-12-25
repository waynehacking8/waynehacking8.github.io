---
covers:
  - overrides/partials/scenes/*
  - docs/javascripts/scene.js
  - docs/javascripts/scene-*.js
  - docs/javascripts/try.js
  - hooks/scenes.py
checks:
  - .claude/skills/verify-site/scripts/scenes.mjs
  - .claude/skills/verify-site/scripts/tries.mjs
  - tests/test_wiki.py
---

# The pictures of the posts

A post with `hero: NAME` opens with one picture that shows its own idea with its own mechanism.
`overrides/partials/scenes/NAME.html` holds the words, `docs/javascripts/scene-NAME.js` the drawing, and
`docs/javascripts/scene.js` what they share: the steps and the easing between states. The pictures stand on the stage of
[toys](toys.md). (`hero: climb` is its own feature, and so is a [film](film.md), a picture that is an animation of its own.)

The line `<!-- scene: NAME -->` in a post puts a further picture there: `hooks/scenes.py` fills in the same kind of
partial. Such a picture shows another mechanism than the opening one, and is loaded when the reader is a screen away.

A **picture to try** (`scene--try`) has no steps. It asks one question, names a goal, and puts the controls above a flat
drawing of the real thing: memory, banks, a time line. `docs/javascripts/try.js` binds the controls and writes the numbers
and the sentence that `show(state)` returns. Use it where a reader understands by changing a value.

## Sub-features

- `scenes-steps` are Back and Next, a swipe, and the arrow keys while the focus is in the picture.
- `scenes-try` are the reader's own controls: a slider, switches, parts to drag. The text follows what they set.
- `scenes-plain` shows the end picture at once with less motion, and a list of the texts without JavaScript.

## Checking it

Run `check.sh scenes`, and `check.sh tries` for the pictures to try. `scenes.json` and `tries.json` have `"pass": true`.
Look at the captures too: the script checks states, boxes and numbers, not looks. A swipe is not driven.

## Gotchas

- A picture has to clear a place where a reader gets stuck. Try a sentence, a small example or a still figure first.
  It shows the real thing, never an everyday metaphor.
- Each picture plays its own mechanism. The same motion in every step or post is what Wayne rejected.
- A new picture needs a row in `SCENES` of the script, with the numbers its post states; `tests/test_wiki.py` asks for the row, and for a picture on every post.
  A picture to try has its row in `TRIES` of `tries.mjs`: what the reader sets, the numbers that follow, and whether the goal is met.
  The row of a picture inside a post also has `scene: "NAME"` right after `post`.
- With less motion only the end of a step is drawn, so the end picture has to say something by itself.
- All steps lie in one cell and start at its top, so the heading stays where the eye is.
- `.scene__text` has a fixed smallest height, so the buttons stay under the thumb from step to step.
  A longer text in the partial may need more of it at phone width; the check on the buttons says so.
- The poteto post is made by `tools/posts/refresh_vault_posts.sh`: `--hero layers` sets the front matter, and
  `--drop-block` takes out the note's own Figure 1, which its picture replaces.
