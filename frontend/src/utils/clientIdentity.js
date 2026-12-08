const STORAGE_KEY = "agrigen_client_id";

/**
 * Return a browser-local opaque workspace identifier stored in localStorage.
 * Note: This scopes records per browser workspace only and is NOT user authentication.
 */
export function getClientId() {
  try {
    const existing = window.localStorage.getItem(STORAGE_KEY);
    if (existing && /^[a-zA-Z0-9_-]{8,64}$/.test(existing)) {
      return existing;
    }
    const generated =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `cli_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
    window.localStorage.setItem(STORAGE_KEY, generated);
    return generated;
  } catch {
    return "local_browser_client";
  }
}
