---
covers:
  - overrides/partials/scenes/*
  - docs/javascripts/scene.js
  - docs/javascripts/scene-*.js
  - docs/javascripts/story.js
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

A **story** (`story.js`, class `scene--story`) is the form for a system with steps. One real example, such as a short chat,
stays on the parts and every step changes it. The camera goes where the step happens. Beside it stand the step's name and
one or two short sentences. The last step shows how others solve the same problem.

A **picture to try** (`scene--try`) has no steps. It asks one question, names a goal, and puts the controls above a flat
drawing of the real thing: memory, banks, a time line. `docs/javascripts/try.js` binds the controls and writes the numbers
and the sentence that `show(state)` returns. Use it where a reader understands by changing a value.

## Sub-features

- `scenes-story` plays by itself in view. The names of the steps beside the drawing are the control, nothing stands under it, and a click on the picture, a swipe or the arrow keys work too.
- `scenes-steps` go on by themselves, each for as long as its text takes to read, until the reader touches the picture. The names of the steps are the control in every picture: beside it, on a phone as a row of short lines above it. The open one pauses. A swipe works too, and the arrow keys while the focus is in the picture. Nothing stands under a picture but its own sliders.
- `scenes-try` are the reader's own controls: a slider, switches, parts to drag. The text follows what they set.
- `scenes-plain` shows the end picture at once with less motion, and a list of the texts without JavaScript.

## Checking it

Run `check.sh scenes`, and `check.sh tries` for the pictures to try. `scenes.json` and `tries.json` have `"pass": true`.
Look at the captures too: the script checks states, boxes and numbers, not looks. A swipe is not driven.

## Telling a story

1. One real, small example goes through the whole system, and the reader can read it on the parts. In `request` it is a chat of four lines.
2. The first step shows where the thing the story is about comes from. A thing that the text only names, such as a cache, is not understood.
3. One step shows what is gained, side by side with the way without it, at the same speed for both. The caption says what the race leaves out.
4. A step has one idea. Its text says why, in words a reader without the field knows, and names whose system it is.
5. A colour has one meaning from the first step to the last.
6. The last step shows how others in the field solve the same problem, each with the same thing moving in its own way. Their facts come from the post and its sources.
7. Words on a part are read in the wide view too: few words, large.
8. Somebody who does not know the field gets one frame a second and says what each step did, why, and what is gained. What they get wrong is a fault of the picture.
9. A picture answers one named place where a reader is stuck. It shows the real thing (a time line, a receipt, a record); a comparison stands in only where nothing real can be seen, and each post has a place of its own.
10. A label stands beside what it names, on clear ground, and labels that belong together share a height. It leaves with its thing, never later. Neighbours are looked at on a phone, where they collide first.
11. Before a story goes live two fresh readers pass it from stills of the middle and end of every step, desktop and phone: one judges the look, one with a student's knowledge retells each step.

## Gotchas

- A story shows the idea. A number stands in it only when the reader has seen where it comes from.
- Everything in a story is a function of the time (`root.story.seek`), so a check or a video can ask for any moment.

- A picture has to clear a place where a reader gets stuck. Try a sentence, a small example or a still figure first.
  It shows the real thing, never an everyday metaphor.
- Each picture plays its own mechanism. The same motion in every step or post is what Wayne rejected.
- A new picture needs a row in `SCENES` of the script, with the numbers its post states; `tests/test_wiki.py` asks for the row, and for a picture on every post.
  A picture to try has its row in `TRIES` of `tries.mjs`: what the reader sets, the numbers that follow, and whether the goal is met.
  The row of a picture inside a post also has `scene: "NAME"` right after `post`.
- No label lies on a model: `scenes` reads each line of every label off the canvas, in a story at every quarter second, at
  three widths. A model of any color counts; only the paper and its shadow do not.
- A story row with `clear: true` also fails when a label comes near the edge, a part lies over a card, a card is cut off, a word is shown as read before it
  is in, or the open step's text pushes a title of the list below the picture. The picture finds the two about cards and the one about words itself
  (`root.story.covered()`, as in `scene-kimi.js`), so a picture without it cannot set the flag.
- Words on boards that stand in a 3D world are no labels: the row lists them for each step in `boards`, and the check asks that they are whole, 12 px or more and uncovered.
- A story stops drawing at its end. A `draw` that returns `true` goes on, for a run the reader sets off with a handle; the row names it in `hand`.
- With less motion only the end of a step is drawn, so the end picture has to say something by itself.
- On a phone all steps lie in one cell, so the longest text sets the height and the picture stays in place.
- The poteto post is made by `tools/posts/refresh_vault_posts.sh`: `--hero layers` sets the front matter, and
  `--drop-block` takes out the note's own Figure 1, which its picture replaces.
