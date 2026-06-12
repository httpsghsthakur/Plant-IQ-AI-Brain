"""
PlantIQ AI Brain — File Upload Security Scanner
Enterprise Security Architecture

Validates and sanitizes uploaded files:
- Magic byte verification (PNG, JPEG, WEBP)
- PIL-based image integrity checks
- Dimension enforcement (min/max)
- EXIF stripping and re-encoding to neutralize embedded payloads
- Filename sanitization to prevent path traversal and injection
"""

import io
import logging
import re
from typing import Optional

from fastapi import UploadFile
from PIL import Image

import config

logger = logging.getLogger("plantiq.security.file_scanner")

# ── Magic Byte Signatures ─────────────────────────────────────────────────
# Maps file extensions to their expected magic byte prefixes.
_MAGIC_BYTES: dict[str, list[bytes]] = {
    ".png": [b"\x89\x50\x4e\x47"],
    ".jpg": [b"\xff\xd8\xff"],
    ".jpeg": [b"\xff\xd8\xff"],
    ".webp": [b"\x52\x49\x46\x46"],
}

# ── Filename Sanitization ────────────────────────────────────────────────
_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]")
_MAX_FILENAME_LENGTH = 255


def get_file_extension(filename: str) -> str:
    """
    Safely extract the file extension from a filename.

    Returns the lowercased extension including the leading dot,
    or an empty string if no extension is found.
    """
    if not filename or "." not in filename:
        return ""
    # Take only the last dot-separated segment to avoid double-extension attacks
    ext = "." + filename.rsplit(".", maxsplit=1)[-1].lower().strip()
    return ext


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename to prevent path traversal and injection attacks.

    - Removes path separators (/ and \\)
    - Removes null bytes
    - Replaces disallowed characters with underscores
    - Limits length to 255 characters
    - Only allows alphanumeric, dash, underscore, and dot
    """
    if not filename:
        return "unnamed_upload"

    # Remove null bytes
    sanitized = filename.replace("\x00", "")

    # Extract just the filename (no directory components)
    sanitized = sanitized.replace("\\", "/")
    sanitized = sanitized.rsplit("/", maxsplit=1)[-1]

    # Remove leading dots to prevent hidden files
    sanitized = sanitized.lstrip(".")

    # Replace disallowed characters
    sanitized = _SAFE_FILENAME_RE.sub("_", sanitized)

    # Collapse consecutive underscores
    sanitized = re.sub(r"_{2,}", "_", sanitized)

    # Strip leading/trailing underscores
    sanitized = sanitized.strip("_")

    # Limit length (preserve extension)
    if len(sanitized) > _MAX_FILENAME_LENGTH:
        ext = get_file_extension(sanitized)
        name_part = sanitized[: _MAX_FILENAME_LENGTH - len(ext)]
        sanitized = name_part + ext

    return sanitized or "unnamed_upload"


async def validate_image_upload(file: UploadFile) -> tuple[bool, str]:
    """
    Validate an uploaded image file against security and format requirements.

    Performs the following checks in order:
    1. File size against config.MAX_UPLOAD_SIZE_BYTES
    2. File extension against config.ALLOWED_IMAGE_EXTENSIONS
    3. Magic byte signature verification
    4. PIL image integrity (open + verify)
    5. Image dimensions (min 50×50, max 4096×4096)

    Returns:
        (True, "") on success, or (False, "specific error message") on failure.
    """
    original_filename = file.filename or "unknown"

    # ── 1. Read file content ──────────────────────────────────────────
    try:
        content = await file.read()
    except Exception as exc:
        logger.error("Failed to read uploaded file — filename=%s, error=%s", original_filename, exc)
        return False, "Failed to read uploaded file"
    finally:
        # Reset file position so downstream consumers can re-read
        await file.seek(0)

    # ── 2. File size check ────────────────────────────────────────────
    file_size = len(content)
    max_size = config.MAX_UPLOAD_SIZE_BYTES
    if file_size > max_size:
        logger.warning(
            "File exceeds max size — filename=%s, size=%d, max=%d",
            original_filename,
            file_size,
            max_size,
        )
        return (
            False,
            f"File size ({file_size:,} bytes) exceeds maximum allowed "
            f"({max_size:,} bytes / {config.MAX_UPLOAD_SIZE_MB} MB)",
        )

    if file_size == 0:
        logger.warning("Empty file uploaded — filename=%s", original_filename)
        return False, "File is empty"

    # ── 3. Extension check ────────────────────────────────────────────
    extension = get_file_extension(original_filename)
    if extension not in config.ALLOWED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(config.ALLOWED_IMAGE_EXTENSIONS))
        logger.warning(
            "Disallowed file extension — filename=%s, ext=%s, allowed=%s",
            original_filename,
            extension,
            allowed,
        )
        return (
            False,
            f"File extension '{extension}' is not allowed. "
            f"Permitted extensions: {allowed}",
        )

    # ── 4. Magic byte verification ───────────────────────────────────
    expected_signatures = _MAGIC_BYTES.get(extension, [])
    if expected_signatures:
        matches_magic = any(content.startswith(sig) for sig in expected_signatures)
        if not matches_magic:
            logger.warning(
                "Magic byte mismatch — filename=%s, ext=%s, "
                "first_bytes=%s",
                original_filename,
                extension,
                content[:8].hex(),
            )
            return (
                False,
                f"File content does not match expected '{extension}' format. "
                "The file may be corrupted or its extension may be incorrect.",
            )

    # ── 5. PIL image integrity ───────────────────────────────────────
    try:
        img = Image.open(io.BytesIO(content))
        img.verify()
    except Exception as exc:
        logger.warning(
            "PIL image verification failed — filename=%s, error=%s",
            original_filename,
            exc,
        )
        return (
            False,
            "File is not a valid image or is corrupted",
        )

    # ── 6. Dimension check ───────────────────────────────────────────
    # Re-open after verify (verify() can invalidate the image object)
    try:
        img = Image.open(io.BytesIO(content))
        width, height = img.size
    except Exception as exc:
        logger.warning(
            "Failed to read image dimensions — filename=%s, error=%s",
            original_filename,
            exc,
        )
        return False, "Could not read image dimensions"

    min_dim = config.MIN_IMAGE_DIMENSION
    max_dim = config.MAX_IMAGE_DIMENSION

    if width < min_dim or height < min_dim:
        logger.warning(
            "Image below minimum dimensions — filename=%s, "
            "size=%dx%d, min=%dx%d",
            original_filename,
            width,
            height,
            min_dim,
            min_dim,
        )
        return (
            False,
            f"Image dimensions ({width}×{height}) are below the minimum "
            f"required ({min_dim}×{min_dim})",
        )

    if width > max_dim or height > max_dim:
        logger.warning(
            "Image exceeds maximum dimensions — filename=%s, "
            "size=%dx%d, max=%dx%d",
            original_filename,
            width,
            height,
            max_dim,
            max_dim,
        )
        return (
            False,
            f"Image dimensions ({width}×{height}) exceed the maximum "
            f"allowed ({max_dim}×{max_dim})",
        )

    logger.info(
        "Image validation passed — filename=%s, size=%d, "
        "dimensions=%dx%d",
        original_filename,
        file_size,
        width,
        height,
    )
    return True, ""


def sanitize_image(image_bytes: bytes) -> bytes:
    """
    Re-encode an image through PIL to strip embedded payloads and metadata.

    This function:
    - Opens the image and converts to RGB (removing alpha if present)
    - Strips all EXIF/metadata by re-saving without it
    - Re-encodes as PNG for lossless output

    Raises ValueError if the input is not a valid image.
    """
    if not image_bytes:
        raise ValueError("Empty image data provided for sanitization")

    try:
        img = Image.open(io.BytesIO(image_bytes))
    except Exception as exc:
        logger.error("Failed to open image for sanitization — error=%s", exc)
        raise ValueError(f"Invalid image data: {exc}") from exc

    # Determine original format for re-encoding
    original_format = img.format or "PNG"
    target_format = original_format.upper()

    # Normalize to supported output formats
    if target_format not in ("PNG", "JPEG", "WEBP"):
        target_format = "PNG"

    # Convert to RGB to strip alpha channel and ensure consistency
    # JPEG doesn't support alpha, so always convert for safety
    if img.mode in ("RGBA", "LA", "P"):
        # Composite alpha onto white background for JPEG compatibility
        background = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode == "P":
            img = img.convert("RGBA")
        background.paste(img, mask=img.split()[-1] if "A" in img.mode else None)
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")

    # Re-encode — this strips all EXIF/metadata
    output_buffer = io.BytesIO()
    save_kwargs: dict = {}
    if target_format == "JPEG":
        save_kwargs["quality"] = 90
        save_kwargs["optimize"] = True
    elif target_format == "PNG":
        save_kwargs["optimize"] = True
    elif target_format == "WEBP":
        save_kwargs["quality"] = 90

    img.save(output_buffer, format=target_format, **save_kwargs)
    sanitized = output_buffer.getvalue()

    logger.info(
        "Image sanitized — original_size=%d, sanitized_size=%d, "
        "format=%s",
        len(image_bytes),
        len(sanitized),
        target_format,
    )
    return sanitized
