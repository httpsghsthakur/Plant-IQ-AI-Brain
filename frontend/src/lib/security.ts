import { UserProfile } from "../types";

export type SelfServiceRole = "nursery_owner" | "worker";

const SELF_SERVICE_ROLES = new Set<SelfServiceRole>(["nursery_owner", "worker"]);
const NURSERY_ID_PATTERN = /^[A-Za-z0-9_-]{3,64}$/;
const PHONE_ALLOWED_CHARS = /^[+\d()\-\s]{7,20}$/;

export function sanitizeText(value: unknown, maxLength = 120): string | undefined {
  if (typeof value !== "string") {
    return undefined;
  }

  const trimmed = value.trim().replace(/\s+/g, " ");
  if (!trimmed) {
    return undefined;
  }

  return trimmed.slice(0, maxLength);
}

export function normalizeSelfSignupRole(value: unknown): SelfServiceRole {
  return typeof value === "string" && SELF_SERVICE_ROLES.has(value as SelfServiceRole)
    ? (value as SelfServiceRole)
    : "nursery_owner";
}

export function sanitizeNurseryId(value: unknown): string | null {
  if (typeof value !== "string") {
    return null;
  }

  const trimmed = value.trim();
  if (!trimmed) {
    return null;
  }

  return NURSERY_ID_PATTERN.test(trimmed) ? trimmed : null;
}

export function sanitizePhoneNumber(value: unknown): string | undefined {
  if (typeof value !== "string") {
    return undefined;
  }

  const trimmed = value.trim();
  if (!trimmed || !PHONE_ALLOWED_CHARS.test(trimmed)) {
    return undefined;
  }

  return trimmed;
}

export function createSafeInitialProfile(input: {
  uid: string;
  email: string;
  metadata?: Record<string, unknown> | null;
}): UserProfile {
  const role = normalizeSelfSignupRole(input.metadata?.role);

  return {
    uid: input.uid,
    email: input.email,
    fullName: sanitizeText(input.metadata?.full_name, 100) || input.email.split("@")[0],
    phone: sanitizePhoneNumber(input.metadata?.phone),
    emergencyContactName: sanitizeText(input.metadata?.emergency_contact_name, 100),
    emergencyContactPhone: sanitizePhoneNumber(input.metadata?.emergency_contact_phone),
    idProofType: sanitizeText(input.metadata?.id_proof_type, 40),
    idProofNumber: sanitizeText(input.metadata?.id_proof_number, 64),
    role,
    nurseryId: sanitizeNurseryId(input.metadata?.nursery_id),
    isVerified: role === "worker" ? false : true,
    createdAt: new Date().toISOString(),
  };
}

export function getSafeExternalUrl(value: unknown): string | null {
  if (typeof value !== "string" || !value.trim()) {
    return null;
  }

  try {
    const url = new URL(value);
    if (url.protocol !== "https:" && url.protocol !== "http:") {
      return null;
    }

    return url.toString();
  } catch {
    return null;
  }
}

export function openExternalUrl(value: unknown): boolean {
  const safeUrl = getSafeExternalUrl(value);
  if (!safeUrl) {
    return false;
  }

  window.open(safeUrl, "_blank", "noopener,noreferrer");
  return true;
}

export function openPhoneLink(value: unknown): boolean {
  const phone = sanitizePhoneNumber(value)?.replace(/[^\d+]/g, "");
  if (!phone) {
    return false;
  }

  window.location.assign(`tel:${phone}`);
  return true;
}
