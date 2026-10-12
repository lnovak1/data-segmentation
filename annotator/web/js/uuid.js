/**
 * uuid.js: a new random id for a drawing, made on the iPad.
 *
 * Every new annotation gets an id the moment "Draw" is tapped, before the server knows anything
 * about it: the `client_uuid` sent with its first save. If the save is sent twice (the Wi-Fi
 * dropped the answer, the button was tapped twice), the server sees the same id and keeps one
 * annotation instead of two.
 *
 * The id is a **UUID version 4** (RFC 4122): 128 random bits, written as 32 hexadecimal digits in
 * groups of 8-4-4-4-12, of which six bits are fixed to say what kind of UUID it is:
 *
 *     xxxxxxxx-xxxx-4xxx-Vxxx-xxxxxxxxxxxx      4: the version (random); V: 8, 9, a or b (the variant)
 *
 * Browsers have `crypto.randomUUID()` for this, but only on *secure* pages (https, or the computer
 * itself); the iPad opens the app over plain http on the home network, where it does not exist.
 * `crypto.getRandomValues()` exists on every page, and it is the same source of randomness, so the
 * id is built from it here.
 */

/**
 * A new random version-4 UUID: 36 characters, lowercase.
 *
 * @returns {string} for example "3f2b8c1e-9d4a-4b7e-a1c2-5e6f7a8b9c0d"
 */
export function newClientUuid() {
  const bytes = new Uint8Array(16);
  globalThis.crypto.getRandomValues(bytes);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;      // the 13th digit: version 4 (binary 0100)
  bytes[8] = (bytes[8] & 0x3f) | 0x80;      // the 17th digit: variant binary 10xx, so 8, 9, a or b

  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join("-");
}
