"""
PlantIQ AI Brain — AES-256-GCM Field-Level Encryption
Provides per-field encryption with key derivation via HKDF-SHA256.
Gracefully degrades to plaintext when the master key is not configured.
"""
import base64
import copy
import logging
import os
from typing import Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes

from config import ENCRYPTION_MASTER_KEY

logger = logging.getLogger("plantiq.security.encryption")

_NONCE_LENGTH = 12  # 96-bit nonce recommended for AES-GCM
_KEY_LENGTH = 32  # 256-bit key
_INFO_PREFIX = b"plantiq-field-encryption:"


def _is_encryption_available() -> bool:
    """Return True if the master key is configured and usable."""
    if not ENCRYPTION_MASTER_KEY:
        logger.warning(
            "ENCRYPTION_MASTER_KEY is not set — field encryption is disabled. "
            "Data will be stored and returned as plaintext."
        )
        return False
    return True


def derive_key(master_key: str, context: str = "default") -> bytes:
    """
    Derive a 256-bit encryption key from the master key using HKDF-SHA256.

    Parameters
    ----------
    master_key : str
        The root secret from which sub-keys are derived.
    context : str
        A domain-separation label (e.g. "user-pii", "api-key"). Different
        contexts produce independent keys even from the same master key.

    Returns
    -------
    bytes
        A 32-byte derived key suitable for AES-256-GCM.
    """
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=_KEY_LENGTH,
        salt=None,
        info=_INFO_PREFIX + context.encode("utf-8"),
    )
    return hkdf.derive(master_key.encode("utf-8"))


def encrypt_field(plaintext: str, context: str = "default") -> str:
    """
    Encrypt a plaintext string using AES-256-GCM.

    The output format is ``base64(nonce || ciphertext_with_tag)``.

    Parameters
    ----------
    plaintext : str
        The value to encrypt.
    context : str
        Domain-separation label for key derivation.

    Returns
    -------
    str
        Base64-encoded ciphertext (nonce prepended).
    """
    if not _is_encryption_available():
        return plaintext

    try:
        key = derive_key(ENCRYPTION_MASTER_KEY, context)
        aesgcm = AESGCM(key)
        nonce = os.urandom(_NONCE_LENGTH)
        ciphertext = aesgcm.encrypt(nonce, plaintext.encode("utf-8"), None)
        # Concatenate nonce + ciphertext (ciphertext already includes the 16-byte GCM tag)
        return base64.b64encode(nonce + ciphertext).decode("ascii")
    except Exception as exc:
        logger.error("Encryption failed for context=%s: %s", context, str(exc))
        raise


def decrypt_field(ciphertext_b64: str, context: str = "default") -> str:
    """
    Decrypt a base64-encoded ciphertext produced by :func:`encrypt_field`.

    Parameters
    ----------
    ciphertext_b64 : str
        Base64 string of ``nonce || ciphertext_with_tag``.
    context : str
        Must match the context used during encryption.

    Returns
    -------
    str
        The recovered plaintext.
    """
    if not _is_encryption_available():
        return ciphertext_b64

    try:
        raw = base64.b64decode(ciphertext_b64)
        if len(raw) < _NONCE_LENGTH + 16:
            raise ValueError(
                f"Ciphertext too short ({len(raw)} bytes). "
                f"Minimum is {_NONCE_LENGTH + 16} bytes (nonce + GCM tag)."
            )
        nonce = raw[:_NONCE_LENGTH]
        ciphertext = raw[_NONCE_LENGTH:]
        key = derive_key(ENCRYPTION_MASTER_KEY, context)
        aesgcm = AESGCM(key)
        plaintext_bytes = aesgcm.decrypt(nonce, ciphertext, None)
        return plaintext_bytes.decode("utf-8")
    except Exception as exc:
        logger.error("Decryption failed for context=%s: %s", context, str(exc))
        raise


def encrypt_dict_fields(
    data: dict,
    fields: list[str],
    context: str = "default",
) -> dict:
    """
    Return a copy of *data* with the specified *fields* encrypted in-place.

    Fields that are ``None`` or missing from the dict are silently skipped.

    Parameters
    ----------
    data : dict
        The source dictionary.
    fields : list[str]
        Keys whose values should be encrypted.
    context : str
        Domain-separation label for key derivation.

    Returns
    -------
    dict
        A shallow copy of *data* with encrypted values.
    """
    result = copy.copy(data)
    for field in fields:
        value: Optional[str] = result.get(field)
        if value is None:
            continue
        if not isinstance(value, str):
            logger.warning(
                "Skipping encryption of field '%s': expected str, got %s",
                field,
                type(value).__name__,
            )
            continue
        try:
            result[field] = encrypt_field(value, context=context)
        except Exception as exc:
            logger.error(
                "Failed to encrypt field '%s' (context=%s): %s",
                field,
                context,
                str(exc),
            )
            # Leave field unchanged on error to avoid data loss
    return result


def decrypt_dict_fields(
    data: dict,
    fields: list[str],
    context: str = "default",
) -> dict:
    """
    Return a copy of *data* with the specified *fields* decrypted in-place.

    Fields that are ``None`` or missing from the dict are silently skipped.

    Parameters
    ----------
    data : dict
        The source dictionary with encrypted values.
    fields : list[str]
        Keys whose values should be decrypted.
    context : str
        Must match the context used during encryption.

    Returns
    -------
    dict
        A shallow copy of *data* with decrypted values.
    """
    result = copy.copy(data)
    for field in fields:
        value: Optional[str] = result.get(field)
        if value is None:
            continue
        if not isinstance(value, str):
            logger.warning(
                "Skipping decryption of field '%s': expected str, got %s",
                field,
                type(value).__name__,
            )
            continue
        try:
            result[field] = decrypt_field(value, context=context)
        except Exception as exc:
            logger.error(
                "Failed to decrypt field '%s' (context=%s): %s",
                field,
                context,
                str(exc),
            )
            # Leave field unchanged on error to avoid data loss
    return result
