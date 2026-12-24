"""The icons the build writes show the drawing in docs/assets/icon.png, in the sizes phones and browsers ask for.
Run: python -m unittest discover -s tests
"""
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hooks"))
import icons  # noqa: E402


class Config(dict):
    extra = property(lambda self: self["extra"])
    theme = property(lambda self: self["theme"])


class Icons(unittest.TestCase):
    def test_every_icon_is_the_drawing(self):
        drawing = Image.open(icons.SOURCE).convert("RGB")
        with tempfile.TemporaryDirectory() as folder:
            config = Config(site_dir=folder, site_name="x", extra={}, theme={})
            icons.on_config(config)
            icons.on_post_build(config)
            made = [Image.open(Path(folder) / name).convert("RGB") for name in icons.PNG]
            with Image.open(Path(folder) / "favicon.ico") as ico:
                made += [ico.ico.getimage(size).copy() for size in ((16, 16), (32, 32), (48, 48))]
            for image in made:
                image = image.convert("RGB")
                apart = ImageStat.Stat(ImageChops.difference(image, drawing.resize(image.size, Image.LANCZOS))).mean
                self.assertLess(max(apart), 6, image.size)


if __name__ == "__main__":
    unittest.main()
