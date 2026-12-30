"""MDC ComfyUI nodes."""

from .load_image_from_http_url import LoadImageFromHttpURL
from .mdc_face_crop import MdcFaceCrop

NODE_CLASS_MAPPINGS = {
    "LoadImageFromHttpURL": LoadImageFromHttpURL,
    "MdcFaceCrop": MdcFaceCrop,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadImageFromHttpURL": "Load Image From HTTP URL (MDC)",
    "MdcFaceCrop": "MDC Face Crop (YuNet)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
