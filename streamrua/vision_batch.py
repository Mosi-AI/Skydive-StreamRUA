"""CPU preprocessor for one StreamRUA scene and two RGB close-ups."""

import torch
import transformers
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import SizeDict
from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
    smart_resize,
)
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor


def _supported(processor):
    """Only specialize the pinned Qwen image, normalization and token contract."""
    if transformers.__version__ != "5.6.2" or type(processor) is not Qwen3VLProcessor:
        return False
    vision = processor.image_processor
    return (
        type(vision) is Qwen2VLImageProcessor
        and type(processor.tokenizer) is Qwen2Tokenizer
        and not processor.tokenizer.split_special_tokens
        and processor.image_ids == [processor.image_token_id]
        and processor.audio_ids == [None]
        and vision.do_resize
        and vision.do_normalize
        and vision.do_rescale
        and vision.do_convert_rgb
        and vision.resample == Image.Resampling.BICUBIC
        and vision.rescale_factor == 1 / 255
        and vision.image_mean == vision.image_std == (0.5, 0.5, 0.5)
        and (vision.patch_size, vision.merge_size, vision.temporal_patch_size)
        == (16, 2, 2)
        and torch.get_default_dtype() == torch.float32
    )


def _grid(vision, image):
    height, width = smart_resize(
        image.height,
        image.width,
        factor=32,
        min_pixels=vision.size.shortest_edge,
        max_pixels=vision.size.longest_edge,
    )
    return 1, height // 16, width // 16


def _patches(vision, images, grids):
    # Each row is a 16x16 patch with three channels and two temporal samples.
    pixels = torch.empty((sum(h * w for _, h, w in grids), 3 * 2 * 16 * 16))
    offset = 0
    for image, (_, h, w) in zip(images, grids, strict=True):
        rgb = vision.process_image(image).unsqueeze(0)
        if image.size != (w * 16, h * 16):
            rgb = vision.resize(
                rgb,
                size=SizeDict(height=h * 16, width=w * 16),
                resample=vision.resample,
            )
        # Match the backend's fused mean and standard deviation in byte units.
        rgb = rgb.float(memory_format=torch.contiguous_format)
        rgb.sub_(127.5).div_(127.5)
        # Preserve Qwen's 2x2 merge order. Broadcast each still patch directly
        # into its two time slots, avoiding a duplicate frame and a final cat.
        source = rgb.view(3, h // 2, 2, 16, w // 2, 2, 16).permute(1, 4, 2, 5, 0, 3, 6)
        target = pixels[offset : offset + h * w].view(
            h // 2, w // 2, 2, 2, 3, 2, 16, 16
        )
        target.copy_(source.unsqueeze(5))
        offset += h * w
    return pixels


class VisionBatch:
    """Call as vision(text, images).to(device) after rendering the chat template.

    Keep one instance per processor. Every call re-encodes the entire prompt
    and builds independent tensors from the three images supplied in order.
    """

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, text, images):
        proc = self.processor
        if (
            not _supported(proc)
            or not isinstance(images, (list, tuple))
            or len(images) != 3
            or any(not isinstance(im, Image.Image) or im.mode != "RGB" for im in images)
            or sorted(im.size for im in images) != [(128, 192), (128, 192), (640, 480)]
            or not isinstance(text, str)
            or text.count(proc.image_token) != 3
            or "<|placeholder|>" in text
            or proc.video_token in text
        ):
            return proc(text=[text], images=images, return_tensors="pt")

        # The three image placeholders are atomic special tokens. Expand their
        # IDs after tokenization so the tokenizer need not scan hundreds of
        # identical literal placeholders. Expand right-to-left to keep indices.
        image_id = proc.image_token_id
        ids = proc.tokenizer.encode(text)
        positions = [i for i, token in enumerate(ids) if token == image_id]
        if len(positions) != 3 or proc.video_token_id in ids:
            return proc(text=[text], images=images, return_tensors="pt")
        grids = [_grid(proc.image_processor, image) for image in images]
        for i, (_, h, w) in zip(reversed(positions), reversed(grids), strict=True):
            ids[i : i + 1] = [image_id] * (h * w // 4)
        tokens = torch.tensor([ids], dtype=torch.long)
        return BatchFeature(
            data={
                "input_ids": tokens,
                "attention_mask": torch.ones_like(tokens),
                "mm_token_type_ids": tokens.eq(image_id).long(),
                "pixel_values": _patches(proc.image_processor, images, grids),
                "image_grid_thw": torch.tensor(grids, dtype=torch.long),
            }
        )
