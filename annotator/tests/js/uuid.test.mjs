/**
 * Tests for web/js/uuid.js: the id the iPad gives a new drawing.
 *
 * What they guard: the id is a version-4 UUID as RFC 4122 writes it (36 characters, lowercase
 * hexadecimal, the version digit 4, the variant digit 8, 9, a or b), and it is made with
 * `crypto.getRandomValues` alone, because `crypto.randomUUID` does not exist on the iPad: the page
 * is opened over plain http on the home network, and Safari gives `randomUUID` only to secure
 * (https) pages. Run them with `node --test annotator/tests/js/`.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { newClientUuid } from "../../web/js/uuid.js";
import { setGlobal } from "./helpers.mjs";

/** 8-4-4-4-12 lowercase hex digits; the 13th digit is the version (4), the 17th the variant (8, 9, a, b). */
const UUID_V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

/** A `crypto` as an insecure page has it: getRandomValues, and no randomUUID. `byte` fills every byte. */
function insecureCrypto(byte) {
  return { getRandomValues: (bytes) => bytes.fill(byte) };
}

test("the id is a version-4 UUID: 36 characters, lowercase hex, version 4, variant 8, 9, a or b", () => {
  for (let i = 0; i < 200; i++) {
    const id = newClientUuid();
    assert.equal(id.length, 36);
    assert.match(id, UUID_V4);
  }
});

test("the version and variant bits are set over whatever the random bytes were", () => {
  // All bits off: only the version (0100) and variant (10) bits are on.
  const zeros = setGlobal("crypto", insecureCrypto(0x00));
  try {
    assert.equal(newClientUuid(), "00000000-0000-4000-8000-000000000000");
  } finally {
    zeros();
  }
  // All bits on: the version and variant bits that must be off are cleared, and the hex is lowercase.
  const ones = setGlobal("crypto", insecureCrypto(0xff));
  try {
    assert.equal(newClientUuid(), "ffffffff-ffff-4fff-bfff-ffffffffffff");
  } finally {
    ones();
  }
});

test("the id is made without crypto.randomUUID, which a page opened over http does not have", (t) => {
  let asked = 0;
  t.after(setGlobal("crypto", {
    getRandomValues: (bytes) => {
      asked += 1;
      return bytes.fill(0x5a);
    },
  }));
  assert.match(newClientUuid(), UUID_V4);
  assert.equal(asked, 1, "the 16 random bytes come from getRandomValues");
});

test("ids made one after another are all different", () => {
  const ids = new Set(Array.from({ length: 1000 }, () => newClientUuid()));
  assert.equal(ids.size, 1000);
});
