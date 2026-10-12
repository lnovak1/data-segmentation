/**
 * Makes `node --test annotator/tests/js/` work.
 *
 * Since Node 21 the arguments of `node --test` are file patterns, and a folder is no longer searched:
 * Node would try to run the folder itself as a script and stop with MODULE_NOT_FOUND. A folder that
 * is run as a script runs its `index.js`, so this is that file: it loads every `*.test.mjs` next to
 * it, and the tests they register run in this one process.
 *
 * A test file that cannot even be loaded (a module that does not exist yet, a syntax error) is
 * reported as a failing test with the reason, and the other files still run.
 *
 * It needs no package.json: Node recognises the `import` syntax of a `.js` file by itself
 * (Node 22.7 and later; 20.19 and later). The patterns also work: `node --test
 * "annotator/tests/js/*.test.mjs"` runs each file in a process of its own.
 */
import test from "node:test";
import { readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));

for (const name of readdirSync(here).filter((file) => file.endsWith(".test.mjs")).sort()) {
  try {
    await import(pathToFileURL(join(here, name)).href);
  } catch (error) {
    test(`${name} can be loaded`, () => {
      throw error;
    });
  }
}
