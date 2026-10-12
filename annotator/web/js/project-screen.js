/**
 * project-screen.js: one project. Its progress, the next image of the queue, and the way to the
 * images that are done and to the project's labels.
 *
 * Two routes tell the whole story:
 *
 *     GET /api/projects/{p}/queue    {next: [image_id, ...], progress}   what is left, in order
 *     GET /api/projects/{p}/review   [{image_id, done_at}, ...]          what is done
 *
 * `next[0]` is the image to work on now (the queue order, with images that were skipped coming
 * back after the others), and "Continue" opens it. The queue can be thousands of images long, so
 * only the first is shown.
 *
 * The image screen comes here with `?all-done=1` when the expert has just finished the last image
 * of the queue; the screen then says "Tudo concluído!" at the top (only while the queue really is
 * empty: an address kept from before is not believed).
 */

import { api, apiPath } from "./api.js";
import { t } from "./i18n.js";
import { hashFor } from "./routes.js";
import { el, pageHeader, progressBlock } from "./ui.js";

/** @param {import("./main.js").ScreenContext} context */
export async function projectScreen({ root, params, query, signal }) {
  const { project } = params;
  const [queue, review] = await Promise.all([
    api(apiPath("projects", project, "queue"), { signal }),
    api(apiPath("projects", project, "review"), { signal }),
  ]);
  const next = queue.next[0];
  const justFinished = query["all-done"] === "1" && next === undefined && queue.progress.images_total > 0;

  root.replaceChildren(
    el("div", { class: "page" },
      pageHeader({ title: project, backHref: hashFor.projects(), backLabel: `← ${t("projects.title")}` }),
      justFinished ? el("p", { class: "notice notice-success", role: "status" }, t("project.allDoneNotice")) : null,
      el("section", { class: "card" },
        progressBlock(queue.progress),
        next === undefined
          ? el("p", { class: "muted" },
            queue.progress.images_total === 0 ? t("project.noImages") : t("project.allDone"))
          : el("div", { class: "next-image" },
            el("p", {}, t("project.next", { image: next })),
            el("a", { class: "btn btn-primary", href: hashFor.image(project, next) },
              t("project.continue")))),
      el("div", { class: "actions" },
        el("a", { class: "btn", href: hashFor.review(project) },
          t("project.review", { count: review.length })),
        el("a", { class: "btn", href: hashFor.labels(project) }, t("project.labels")))));
}
