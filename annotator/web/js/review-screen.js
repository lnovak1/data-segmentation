/**
 * review-screen.js: the images that are done, the one finished last first.
 *
 * `GET /api/projects/{p}/review` gives `[{image_id, done_at}, ...]`. Each one opens the image
 * screen, where a finished image can be looked at and corrected again.
 */

import { api, apiPath } from "./api.js";
import { formatDateTime, t } from "./i18n.js";
import { hashFor } from "./routes.js";
import { el, pageHeader } from "./ui.js";

/** @param {import("./main.js").ScreenContext} context */
export async function reviewScreen({ root, params, signal }) {
  const { project } = params;
  const done = await api(apiPath("projects", project, "review"), { signal });

  root.replaceChildren(
    el("div", { class: "page" },
      pageHeader({ title: t("review.title"), backHref: hashFor.project(project), backLabel: `← ${project}` }),
      done.length > 0
        ? el("ul", { class: "list" }, done.map((item) => reviewRow(project, item)))
        : el("p", { class: "card muted" }, t("review.empty"))));
}

/** One finished image: its id, when it was finished, and a link to open it. */
function reviewRow(project, { image_id, done_at }) {
  return el("li", {},
    el("a", { class: "list-row", href: hashFor.image(project, image_id) },
      el("strong", {}, image_id),
      done_at ? el("span", { class: "muted" }, t("review.doneAt", { when: formatDateTime(done_at) })) : null));
}
