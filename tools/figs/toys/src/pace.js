/* How finely a picture is drawn on this device. pace(pixel ratio) gives a function that takes the seconds since the last
   frame and returns { sharp, coarse }: the pixel ratio to draw at, and whether shadows are coarse. A device that cannot
   keep up gets fewer pixels, then coarse shadows, then fewer pixels again. After a calm while it climbs one rung, and a
   climb that turns out too much makes the next while three times as long. */
export function pace(ratio) {
  const rungs = []; let d = Math.min(ratio, 2);
  for (;; d -= 0.375) { rungs.push({ sharp: d, coarse: false }); if (d <= 1.25) break; }
  const coarse = rungs.push({ sharp: d, coarse: true }) - 1;
  while (d > 0.6) rungs.push({ sharp: d -= 0.25, coarse: true });
  let at = 0, slow = 0, calm = 0, wait = 4, climbed = false;
  return (gap) => {
    slow = gap > 0.6 ? slow + 23 : gap > 0.2 ? slow + 9 : gap > 0.04 ? slow + 1 : Math.max(0, slow - 1);  // one long gap is a load or a pause, and 30 frames a second is a phone saving power
    calm = slow > 10 ? 0 : calm + gap;
    if (slow > 45) {
      if (climbed) wait *= 3;
      if (at < coarse || (gap > 0.2 && at < rungs.length - 1)) at++;
      slow = calm = 0; climbed = false;
    } else if (calm > wait) { calm = 0; climbed = at > 0; if (climbed) at--; }
    return rungs[at];
  };
}
