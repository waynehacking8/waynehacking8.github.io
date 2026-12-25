---
covers:
  - overrides/partials/scenes/*
  - docs/javascripts/scene.js
  - docs/javascripts/scene-*.js
  - docs/javascripts/story.js
  - hooks/scenes.py
checks:
  - .claude/skills/verify-site/scripts/scenes.mjs
  - tests/test_wiki.py
---

# The pictures of the posts

A post with `hero: NAME` opens with one picture that shows its own idea with its own mechanism.
`overrides/partials/scenes/NAME.html` holds the words, `docs/javascripts/scene-NAME.js` the drawing, and
`docs/javascripts/scene.js` what they share: the steps and the easing between states. The pictures stand on the stage of
[toys](toys.md). (`hero: climb` is its own feature, and so is a [film](film.md), a picture that is an animation of its own.)

The line `<!-- scene: NAME -->` in a post puts a further picture there: `hooks/scenes.py` fills in the same kind of
partial. Such a picture shows another mechanism than the opening one, and is loaded when the reader is a screen away.

A **story** (`story.js`, class `scene--story`) is the form for a system with steps. One real example, such as a short chat,
stays on the parts and every step changes it. The camera goes where the step happens. Beside it stand the step's name and
one or two short sentences. The last step shows how others solve the same problem.

## Sub-features

- `scenes-story` plays by itself in view. The names of the steps beside the drawing are the control, nothing stands under it, and a click on the picture, a swipe or the arrow keys work too.
- `scenes-steps` go on by themselves, each for as long as its text takes to read, until the reader touches the picture. The names of the steps are the control in every picture: beside it, on a phone as a row of short lines above it. The open one pauses. A swipe works too, and the arrow keys while the focus is in the picture. Nothing stands under a picture but its own sliders.
- `scenes-try` are the reader's own controls: a slider, switches, parts to drag. The text follows what they set.
- `scenes-plain` shows the end picture at once with less motion, and a list of the texts without JavaScript.

## Checking it

Run `check.sh scenes`. `scenes.json` has `"pass": true`.
Look at the captures too: the script checks states, boxes and numbers, not looks. A swipe is not driven.

## Gotchas

- A story shows the idea. A number stands in it only when the reader has seen where it comes from.
- Everything in a story is a function of the time (`root.story.seek`), so a check or a video can ask for any moment.
- Each picture plays its own mechanism. The same motion in every step or post is what Wayne rejected.
- A new picture needs a row in `SCENES` of the script, with the numbers its post states; `tests/test_wiki.py` asks for the row, and for a picture on every post.
  The row of a picture inside a post also has `scene: "NAME"` right after `post`.
- With less motion only the end of a step is drawn, so the end picture has to say something by itself.
- On a phone all steps lie in one cell, so the longest text sets the height and the picture stays in place.
- The poteto post is made by `tools/posts/refresh_vault_posts.sh`: `--hero layers` sets the front matter, and
  `--drop-block` takes out the note's own Figure 1, which its picture replaces.
