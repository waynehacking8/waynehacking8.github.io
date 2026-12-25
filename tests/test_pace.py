"""tools/figs/toys/src/pace.js decides how finely a picture is drawn. A slow moment lowers it, and calm raises it again."""
import json
import os
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = """
const { pace } = await import("data:text/javascript;base64," + Buffer.from(require("fs").readFileSync(process.argv[1])).toString("base64"));
const next = pace(2), out = [];
for (const [gap, seconds] of JSON.parse(process.argv[2])) { let r; for (let t = 0; t < seconds; t += gap) { r = next(gap); if (process.argv[3]) out.push(r.sharp); } if (!process.argv[3]) out.push([r.sharp, r.coarse]); }
console.log(JSON.stringify(out));
"""


def drive(*spans, every=False):
    script = "(async () => {" + RUN + "})()"
    args = ["node", "-e", script, os.path.join(ROOT, "tools/figs/toys/src/pace.js"), json.dumps(spans)] + (["1"] if every else [])
    return json.loads(subprocess.run(args, capture_output=True, text=True, check=True).stdout)


class Pace(unittest.TestCase):
    def test_smooth_frames_stay_sharp(self):
        self.assertEqual(drive([1 / 60, 60], [1 / 120, 60]), [[2, False], [2, False]])

    def test_a_phone_saving_power_stays_sharp(self):
        self.assertEqual(drive([1 / 30, 120]), [[2, False]])

    def test_one_long_gap_changes_nothing(self):
        self.assertEqual(drive([1 / 60, 1], [3, 3], [1 / 60, 1])[-1], [2, False])

    def test_a_slow_device_goes_down_to_the_floor(self):
        self.assertEqual(drive([0.06, 60], [0.3, 60]), [[1.25, True], [0.5, True]])

    def test_calm_brings_everything_back(self):
        self.assertEqual(drive([0.3, 60], [1 / 60, 60]), [[0.5, True], [2, False]])

    def test_a_device_at_its_limit_does_not_swing(self):
        """Too slow at the full size, smooth one rung below."""
        script = "(async () => {" + RUN.split("const next")[0] + """
          const next = pace(2); let sharp = 2, changes = 0;
          for (let t = 0; t < 600;) { const gap = sharp === 2 ? 0.05 : 1 / 60, r = next(gap); t += gap; if (r.sharp !== sharp) changes++; sharp = r.sharp; }
          console.log(changes); })()"""
        out = subprocess.run(["node", "-e", script, os.path.join(ROOT, "tools/figs/toys/src/pace.js")], capture_output=True, text=True, check=True).stdout
        self.assertLessEqual(int(out), 11)


if __name__ == "__main__":
    unittest.main()
