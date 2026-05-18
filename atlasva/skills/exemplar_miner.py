"""
Visual exemplar mining from agent trajectories.

Maintains a bounded bank of annotated success/failure screenshots
that are injected into the VLM prompt as reference examples.
"""

from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont


def _safe_font(size: int = 16):
    for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


class ExemplarMiner:
    """Mines and annotates representative visual exemplars from trajectories."""

    def __init__(
        self,
        max_positive: int = 3,
        max_negative: int = 3,
        max_inject: int = 4,
    ):
        self.max_positive = max_positive
        self.max_negative = max_negative
        self.max_inject = max_inject

        self.positive_exemplars: List[Image.Image] = []
        self.negative_exemplars: List[Image.Image] = []

    # ------------------------------------------------------------------
    # Mining
    # ------------------------------------------------------------------

    def mine_from_validation(
        self,
        sample_images: List,
        sample_scores: List[float],
        sample_outputs: Optional[List[str]] = None,
    ):
        """Extract exemplars from a validation batch.

        Args:
            sample_images: per-episode list of PIL images (or None).
            sample_scores: scalar reward for each episode.
            sample_outputs: decoded agent outputs (optional, for annotation).
        """
        outputs = sample_outputs or [""] * len(sample_images)
        for images, score, output in zip(sample_images, sample_scores, outputs):
            last_img = self._get_last_image(images)
            if last_img is None:
                continue

            if score > 0:
                annotated = self._annotate(last_img, label="success")
                self.positive_exemplars.append(annotated)
                if len(self.positive_exemplars) > self.max_positive:
                    self.positive_exemplars.pop(0)
            else:
                annotated = self._annotate(last_img, label="failure")
                self.negative_exemplars.append(annotated)
                if len(self.negative_exemplars) > self.max_negative:
                    self.negative_exemplars.pop(0)

    def get_exemplars(self) -> List[Image.Image]:
        """Return a balanced set of exemplars (failures first, then successes)."""
        n_each = max(self.max_inject // 2, 1)
        neg = self.negative_exemplars[-n_each:]
        pos = self.positive_exemplars[-n_each:]
        combined = neg + pos
        return combined[: self.max_inject]

    def get_exemplar_labels(self) -> List[str]:
        """Parallel labels for the images returned by ``get_exemplars``."""
        n_each = max(self.max_inject // 2, 1)
        neg_count = len(self.negative_exemplars[-n_each:])
        pos_count = len(self.positive_exemplars[-n_each:])
        combined = (["FAILURE — avoid this state"] * neg_count +
                    ["SUCCESS — replicate this outcome"] * pos_count)
        return combined[: self.max_inject]

    @property
    def total_count(self) -> int:
        return len(self.positive_exemplars) + len(self.negative_exemplars)

    # ------------------------------------------------------------------
    # Annotation
    # ------------------------------------------------------------------

    @staticmethod
    def _annotate(img: Image.Image, label: str) -> Image.Image:
        annotated = img.copy().convert("RGB")
        draw = ImageDraw.Draw(annotated)
        w, h = annotated.size

        is_success = label == "success"
        color = (0, 180, 0) if is_success else (220, 30, 30)
        text = "SUCCESS" if is_success else "FAILURE"

        # Coloured border
        for i in range(3):
            draw.rectangle([i, i, w - 1 - i, h - 1 - i], outline=color)

        # Label banner
        banner_h = min(22, h // 6)
        draw.rectangle([0, 0, w - 1, banner_h], fill=color)
        font = _safe_font(max(banner_h - 4, 10))
        draw.text((4, 1), text, fill=(255, 255, 255), font=font)

        return annotated

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_last_image(images) -> Optional[Image.Image]:
        if images is None:
            return None
        if isinstance(images, Image.Image):
            return images
        if isinstance(images, (list, tuple)):
            for img in reversed(images):
                if isinstance(img, Image.Image):
                    return img
        return None

    # ------------------------------------------------------------------
    # Persistence (PIL images stored as raw bytes)
    # ------------------------------------------------------------------

    def get_state(self) -> Dict[str, Any]:
        import io
        def _imgs_to_bytes(imgs: List[Image.Image]) -> List[bytes]:
            out = []
            for im in imgs:
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                out.append(buf.getvalue())
            return out

        return {
            "positive": _imgs_to_bytes(self.positive_exemplars),
            "negative": _imgs_to_bytes(self.negative_exemplars),
        }

    def load_state(self, state: Dict[str, Any]):
        import io
        def _bytes_to_imgs(blobs: List[bytes]) -> List[Image.Image]:
            return [Image.open(io.BytesIO(b)).convert("RGB") for b in blobs]

        self.positive_exemplars = _bytes_to_imgs(state.get("positive", []))
        self.negative_exemplars = _bytes_to_imgs(state.get("negative", []))
