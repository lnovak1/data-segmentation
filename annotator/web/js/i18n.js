/**
 * i18n.js: every text the person reads, in Portuguese (the default) and English.
 *
 * ("i18n" is short for "internationalization": i, 18 letters, n.)
 *
 * How it works:
 *
 *  - `STRINGS` has one object per language, and both have the same keys. A key is a dotted name
 *    (`"login.title"`) that says where the text is used.
 *  - `t(key, params)` gives the text of a key in the current language. A text may have
 *    `{placeholders}`, which `params` fills in: `t("progress.images", {done: 3, total: 9})`.
 *  - `getLang()` and `setLang(lang)` read and change the current language, which is remembered in
 *    localStorage (`annotator-lang`) so that it is still there the next time the page opens.
 *
 * To add a text: write it under the same key in `pt` AND in `en`. The test
 * `annotator/tests/js/i18n.test.mjs` fails if one of them is missing, if their {placeholders}
 * differ, or if some file asks for a key that does not exist. A key that is missing at run time
 * does not stop the page: `t` gives back the key itself, so the gap is visible on the screen.
 *
 * Like the other plain modules of the page, this one touches the browser (localStorage) only
 * inside its functions, never when it is loaded, so that Node can load it for the tests.
 */

import { load, save } from "./storage.js";

/** The key under which the language is remembered in localStorage. */
export const LANG_KEY = "annotator-lang";

/** The language used until one is chosen, and the one a missing text falls back to. */
export const DEFAULT_LANG = "pt";

export const STRINGS = {
  pt: {
    // --- the page around every screen
    "app.title": "Anotador de imagens",
    "lang.label": "Idioma",
    "common.back": "Voltar",
    "common.loading": "Carregando…",
    "common.retry": "Tentar de novo",
    "common.cancel": "Cancelar",

    // --- login
    "login.title": "Entrar",
    "login.intro": "Digite seu nome e o código de acesso mostrado no computador.",
    "login.name": "Seu nome",
    "login.passcode": "Código de acesso",
    "login.submit": "Entrar",
    "login.checking": "Verificando…",
    "login.needPasscode": "Digite o código de acesso.",

    // --- project picker
    "projects.title": "Projetos",
    "projects.hello": "Olá, {name}",
    "projects.empty": "Nenhum projeto encontrado.",
    "projects.emptyHint": "No computador, crie um projeto com: python -m annotator new-project",
    "projects.unavailable": "Projeto indisponível",
    "progress.images": "{done} / {total} imagens",
    "progress.boxes": "{done} / {total} caixas",

    // --- instructions (a panel on the project picker)
    "instructions.title": "Instruções",
    "instructions.flowTitle": "Como anotar uma lesão",
    "instructions.step1": "Toque em Desenhar.",
    "instructions.step2": "Desenhe a lesão com a Apple Pencil.",
    "instructions.step3": "Toque em Concluir.",
    "instructions.step4": "Escolha a etiqueta, ou crie uma nova.",
    "instructions.step5": "Toque em Salvar.",
    "instructions.gesturesTitle": "Gestos",
    "instructions.pan": "Um dedo: move a imagem.",
    "instructions.zoom": "Pinça com dois dedos: aumenta ou diminui a imagem.",
    "instructions.undo": "Toque rápido com dois dedos: desfaz o último traço.",
    "instructions.pencil": "Só a Apple Pencil desenha. Os dedos nunca pintam.",
    "instructions.boundaryTitle": "Borda da lesão",
    "instructions.boundary": "(definição da borda da lesão: a definir com o especialista)",

    // --- one project: its queue
    "project.next": "Próxima imagem: {image}",
    "project.continue": "Continuar",
    "project.review": "Revisão ({count})",
    "project.noImages": "Este projeto não tem imagens.",
    "project.allDone": "Todas as imagens estão concluídas.",
    "project.allDoneNotice": "Tudo concluído! Não há mais imagens na fila.",
    "project.labels": "Etiquetas",

    // --- review list
    "review.title": "Imagens concluídas",
    "review.empty": "Nenhuma imagem concluída ainda.",
    "review.doneAt": "Concluída em {when}",

    // --- the image screen: the picture, its boxes and its adjustments
    "image.canvas": "Imagem {image}",
    "image.nextBox": "Próxima caixa",
    "image.prevBox": "Caixa anterior",
    "image.hideBoxes": "Ocultar caixas",
    "image.showBoxes": "Mostrar caixas",
    "image.boxPosition": "Caixa {n} de {total}",
    "image.allBoxesDone": "Todas as caixas já foram resolvidas.",
    "image.adjustments": "Ajustes",
    "image.brightness": "Brilho",
    "image.contrast": "Contraste",
    "image.gamma": "Gama",
    "image.invert": "Inverter",
    "image.resetAdjustments": "Restaurar",
    "image.done": "Imagem concluída",
    "image.skip": "Pular",
    "image.statusDone": "Concluída",
    "image.unresolvedBoxes": "Ainda há caixas sem anotação e sem decisão: {boxes}",
    "image.reopened": "Uma caixa ficou sem resolver, e a imagem voltou para a fila. Toque em Imagem concluída quando terminar.",
    "image.saving": "Salvando…",
    "image.saved": "Anotação salva.",
    "image.saveFailed": "A anotação não foi salva. {detail}",

    // --- the image screen: the box that is selected
    "box.selected": "Caixa {box}",
    "box.flagged": "Caixa {box}: caixa errada",
    "box.wrong": "Caixa errada",
    "box.clear": "Desfazer",
    "box.wrongQuestion": "Caixa errada: por quê?",
    "box.reasonHealthy": "saudável",
    "box.reasonRestoration": "restauração",
    "box.reasonArtefact": "artefato",
    "box.reasonOther": "outro",

    // --- the image screen: drawing with the Pencil
    "draw.start": "Desenhar",
    "draw.tools": "Ferramentas de desenho",
    "draw.brush": "Pincel",
    "draw.lasso": "Laço",
    "draw.eraser": "Borracha",
    "draw.size": "Tamanho",
    "draw.sizeValue": "{size} px",
    "draw.undo": "Desfazer",
    "draw.redo": "Refazer",
    "draw.cancel": "Cancelar",
    "draw.finish": "Concluir",
    "draw.empty": "Nada foi desenhado. Desenhe a lesão antes de concluir.",
    "draw.discardQuestion": "Descartar este desenho?",
    "draw.discard": "Descartar",
    "draw.keepDrawing": "Continuar desenhando",

    // --- an unfinished drawing kept on the iPad (autosave)
    "draft.question": "Restaurar desenho não concluído?",
    "draft.when": "Há um desenho desta imagem que não foi concluído ({when}).",
    "draft.restore": "Restaurar",
    "draft.discard": "Descartar",
    "draft.failed": "Não foi possível restaurar o desenho.",

    // --- the label picker
    "picker.title": "Etiqueta",
    "picker.relabelTitle": "Trocar etiqueta",
    "picker.labels": "Etiquetas do projeto",
    "picker.empty": "Ainda não há etiquetas. Crie a primeira abaixo.",
    "picker.newLabel": "+ Nova etiqueta",
    "picker.create": "Criar",
    "picker.didYouMean": "Você quis dizer “{name}”?",
    "picker.useExisting": "Usar existente",
    "picker.createAnyway": "Criar mesmo assim",
    "picker.unsure": "Incerto",
    "picker.save": "Salvar",

    // --- the annotations panel (beside the picture)
    "panel.title": "Anotações ({count})",
    "panel.empty": "Nenhuma anotação nesta imagem.",
    "panel.number": "#{n}",
    "panel.unsure": "incerto",
    "panel.added": "adicionada",
    "panel.hiddenTag": "oculta",
    "panel.edit": "Editar desenho",
    "panel.relabel": "Trocar etiqueta",
    "panel.hide": "Ocultar",
    "panel.show": "Mostrar",
    "panel.delete": "Excluir",
    "panel.link": "Vincular caixa",
    "panel.deleteQuestion": "Excluir a anotação #{n}?",
    "panel.deleteText": "Ela sai da imagem e das exportações. O histórico guarda uma cópia.",
    "panel.linkQuestion": "Vincular a anotação #{n} a qual caixa?",
    "panel.linkedNow": "Vinculada agora a: {boxes}",
    "panel.linkedNone": "Agora não está vinculada a nenhuma caixa.",
    "panel.noBox": "Nenhuma caixa",

    // --- the labels of a project (the Etiquetas screen)
    "labels.title": "Etiquetas",
    "labels.empty": "Este projeto ainda não tem etiquetas. Elas são criadas ao salvar uma anotação.",
    "labels.usesNone": "sem uso",
    "labels.usesOne": "1 uso",
    "labels.uses": "{count} usos",
    "labels.rename": "Renomear",
    "labels.newName": "Novo nome para “{name}”",
    "labels.save": "Salvar",
    "labels.delete": "Excluir",
    "labels.deleteQuestion": "Excluir a etiqueta “{name}”?",
    "labels.renamed": "Etiqueta renomeada: “{name}”.",
    "labels.deleted": "Etiqueta excluída: “{name}”.",
    "labels.exists": "Já existe a etiqueta “{name}”.",
    "labels.problem": "“{name}”: {problem}",

    // --- when something goes wrong: "problem.*" are general sentences, and "error.<code>" is the
    // text for the server's error code <code> (see errors.js)
    "problem.load": "Não foi possível carregar esta tela.",
    "problem.generic": "Algo deu errado: {detail}",
    "error.network": "Sem conexão com o servidor. Verifique o Wi-Fi e tente de novo.",
    "error.wrong_passcode": "Código de acesso incorreto.",
    "error.invalid_annotator": "Digite seu nome (até 80 caracteres).",
    "error.too_many_attempts": "Aguarde um momento e tente novamente.",
    "error.unknown_project": "Projeto não encontrado.",
    "error.project_broken": "Este projeto não pode ser aberto: {message}",
    "error.unknown_image": "Imagem não encontrada neste projeto.",
    "error.unreadable_image": "Não foi possível ler esta imagem: {message}",
    "error.unsupported_image": "Este tipo de imagem não é aceito: {message}",
    "error.file_missing": "Falta um arquivo do projeto: {message}",
    "error.version_conflict": "Esta anotação foi alterada em outro lugar — recarregar",
    "error.in_use": "em uso — não pode ser excluída",
    "error.limit": "Este projeto já tem o máximo de etiquetas (254).",
    "error.invalid_label": "O nome da etiqueta deve ter de 1 a 40 caracteres.",
    "error.exists": "Já existe uma etiqueta com esse nome.",
    "error.empty_mask": "O desenho está fora da imagem.",
    "error.unknown_annotation": "Esta anotação não existe mais.",
    "error.unknown_label": "Esta etiqueta não existe mais.",
    "error.unknown_box": "Esta caixa não existe nesta imagem.",
  },

  en: {
    // --- the page around every screen
    "app.title": "Image annotator",
    "lang.label": "Language",
    "common.back": "Back",
    "common.loading": "Loading…",
    "common.retry": "Try again",
    "common.cancel": "Cancel",

    // --- login
    "login.title": "Sign in",
    "login.intro": "Enter your name and the passcode shown on the computer.",
    "login.name": "Your name",
    "login.passcode": "Passcode",
    "login.submit": "Sign in",
    "login.checking": "Checking…",
    "login.needPasscode": "Enter the passcode.",

    // --- project picker
    "projects.title": "Projects",
    "projects.hello": "Hello, {name}",
    "projects.empty": "No projects found.",
    "projects.emptyHint": "On the computer, create one with: python -m annotator new-project",
    "projects.unavailable": "Project unavailable",
    "progress.images": "{done} / {total} images",
    "progress.boxes": "{done} / {total} boxes",

    // --- instructions (a panel on the project picker)
    "instructions.title": "Instructions",
    "instructions.flowTitle": "How to annotate a lesion",
    "instructions.step1": "Tap Draw.",
    "instructions.step2": "Draw the lesion with the Apple Pencil.",
    "instructions.step3": "Tap Finish.",
    "instructions.step4": "Choose the label, or create a new one.",
    "instructions.step5": "Tap Save.",
    "instructions.gesturesTitle": "Gestures",
    "instructions.pan": "One finger: moves the image.",
    "instructions.zoom": "Pinch with two fingers: zooms the image in or out.",
    "instructions.undo": "Quick two-finger tap: undoes the last stroke.",
    "instructions.pencil": "Only the Apple Pencil draws. Fingers never paint.",
    "instructions.boundaryTitle": "Lesion boundary",
    "instructions.boundary": "(lesion boundary definition: to be agreed with the expert)",

    // --- one project: its queue
    "project.next": "Next image: {image}",
    "project.continue": "Continue",
    "project.review": "Review ({count})",
    "project.noImages": "This project has no images.",
    "project.allDone": "All images are done.",
    "project.allDoneNotice": "All done! There are no more images in the queue.",
    "project.labels": "Labels",

    // --- review list
    "review.title": "Finished images",
    "review.empty": "No finished images yet.",
    "review.doneAt": "Finished {when}",

    // --- the image screen: the picture, its boxes and its adjustments
    "image.canvas": "Image {image}",
    "image.nextBox": "Next box",
    "image.prevBox": "Previous box",
    "image.hideBoxes": "Hide boxes",
    "image.showBoxes": "Show boxes",
    "image.boxPosition": "Box {n} of {total}",
    "image.allBoxesDone": "All boxes are already resolved.",
    "image.adjustments": "Adjustments",
    "image.brightness": "Brightness",
    "image.contrast": "Contrast",
    "image.gamma": "Gamma",
    "image.invert": "Invert",
    "image.resetAdjustments": "Reset",
    "image.done": "Image done",
    "image.skip": "Skip",
    "image.statusDone": "Done",
    "image.unresolvedBoxes": "Some boxes still have no annotation and no decision: {boxes}",
    "image.reopened": "A box is no longer resolved, so the image is back in the queue. Tap Image done when you are finished.",
    "image.saving": "Saving…",
    "image.saved": "Annotation saved.",
    "image.saveFailed": "The annotation was not saved. {detail}",

    // --- the image screen: the box that is selected
    "box.selected": "Box {box}",
    "box.flagged": "Box {box}: wrong box",
    "box.wrong": "Wrong box",
    "box.clear": "Undo",
    "box.wrongQuestion": "Wrong box: why?",
    "box.reasonHealthy": "healthy",
    "box.reasonRestoration": "restoration",
    "box.reasonArtefact": "artefact",
    "box.reasonOther": "other",

    // --- the image screen: drawing with the Pencil
    "draw.start": "Draw",
    "draw.tools": "Drawing tools",
    "draw.brush": "Brush",
    "draw.lasso": "Lasso",
    "draw.eraser": "Eraser",
    "draw.size": "Size",
    "draw.sizeValue": "{size} px",
    "draw.undo": "Undo",
    "draw.redo": "Redo",
    "draw.cancel": "Cancel",
    "draw.finish": "Finish",
    "draw.empty": "Nothing is drawn yet. Draw the lesion before finishing.",
    "draw.discardQuestion": "Discard this drawing?",
    "draw.discard": "Discard",
    "draw.keepDrawing": "Keep drawing",

    // --- an unfinished drawing kept on the iPad (autosave)
    "draft.question": "Restore unfinished drawing?",
    "draft.when": "There is an unfinished drawing of this image ({when}).",
    "draft.restore": "Restore",
    "draft.discard": "Discard",
    "draft.failed": "The drawing could not be restored.",

    // --- the label picker
    "picker.title": "Label",
    "picker.relabelTitle": "Change label",
    "picker.labels": "The project's labels",
    "picker.empty": "No labels yet. Create the first one below.",
    "picker.newLabel": "+ New label",
    "picker.create": "Create",
    "picker.didYouMean": "Did you mean “{name}”?",
    "picker.useExisting": "Use existing",
    "picker.createAnyway": "Create anyway",
    "picker.unsure": "Unsure",
    "picker.save": "Save",

    // --- the annotations panel (beside the picture)
    "panel.title": "Annotations ({count})",
    "panel.empty": "No annotations on this image.",
    "panel.number": "#{n}",
    "panel.unsure": "unsure",
    "panel.added": "added",
    "panel.hiddenTag": "hidden",
    "panel.edit": "Edit drawing",
    "panel.relabel": "Change label",
    "panel.hide": "Hide",
    "panel.show": "Show",
    "panel.delete": "Delete",
    "panel.link": "Link box",
    "panel.deleteQuestion": "Delete annotation #{n}?",
    "panel.deleteText": "It leaves the image and the exports. The history keeps a copy.",
    "panel.linkQuestion": "Link annotation #{n} to which box?",
    "panel.linkedNow": "Linked now to: {boxes}",
    "panel.linkedNone": "It is not linked to any box now.",
    "panel.noBox": "No box",

    // --- the labels of a project (the Labels screen)
    "labels.title": "Labels",
    "labels.empty": "This project has no labels yet. They are created when an annotation is saved.",
    "labels.usesNone": "not used",
    "labels.usesOne": "1 use",
    "labels.uses": "{count} uses",
    "labels.rename": "Rename",
    "labels.newName": "New name for “{name}”",
    "labels.save": "Save",
    "labels.delete": "Delete",
    "labels.deleteQuestion": "Delete the label “{name}”?",
    "labels.renamed": "Label renamed: “{name}”.",
    "labels.deleted": "Label deleted: “{name}”.",
    "labels.exists": "There is already a label “{name}”.",
    "labels.problem": "“{name}”: {problem}",

    // --- when something goes wrong: "problem.*" are general sentences, and "error.<code>" is the
    // text for the server's error code <code> (see errors.js)
    "problem.load": "This screen could not be loaded.",
    "problem.generic": "Something went wrong: {detail}",
    "error.network": "Cannot reach the server. Check the Wi-Fi and try again.",
    "error.wrong_passcode": "Wrong passcode.",
    "error.invalid_annotator": "Enter your name (up to 80 characters).",
    "error.too_many_attempts": "Wait a moment and try again.",
    "error.unknown_project": "Project not found.",
    "error.project_broken": "This project cannot be opened: {message}",
    "error.unknown_image": "Image not found in this project.",
    "error.unreadable_image": "This image cannot be read: {message}",
    "error.unsupported_image": "This kind of image is not supported: {message}",
    "error.file_missing": "A file of the project is missing: {message}",
    "error.version_conflict": "This annotation was changed elsewhere — reloading",
    "error.in_use": "in use — cannot be deleted",
    "error.limit": "This project already has the most labels it can have (254).",
    "error.invalid_label": "A label name must have 1 to 40 characters.",
    "error.exists": "A label with this name already exists.",
    "error.empty_mask": "The drawing is outside the image.",
    "error.unknown_annotation": "This annotation no longer exists.",
    "error.unknown_label": "This label no longer exists.",
    "error.unknown_box": "This box is not on this image.",
  },
};

/** The language in use. null until it is first needed: it is read from storage then, not on load. */
let current = null;

/**
 * The language now in use: "pt" or "en".
 *
 * The first call reads the language remembered by an earlier visit (ignoring one that this page
 * has no texts for) and falls back to Portuguese.
 *
 * @returns {string}
 */
export function getLang() {
  if (current === null) {
    const remembered = load(LANG_KEY);
    current = Object.hasOwn(STRINGS, remembered) ? remembered : DEFAULT_LANG;
  }
  return current;
}

/**
 * Switch the language, and remember it for the next visit.
 *
 * A language with no texts is ignored. Screens write their texts when they are drawn, so after
 * changing the language the current screen has to be drawn again to show it.
 *
 * @param {string} lang "pt" or "en"
 * @returns {string} the language in use afterwards
 */
export function setLang(lang) {
  if (!Object.hasOwn(STRINGS, lang)) return getLang();
  current = lang;
  save(LANG_KEY, lang);
  return current;
}

/**
 * Whether there is a text for this key (in Portuguese, the language that is always complete).
 *
 * @param {string} key
 * @returns {boolean}
 */
export function hasKey(key) {
  return Object.hasOwn(STRINGS[DEFAULT_LANG], key);
}

/**
 * The text for `key` in the current language, with the {placeholders} filled in.
 *
 * A placeholder whose value is not in `params` is left as it is, so a forgotten value shows up on
 * the screen as "{total}" instead of as "undefined". The values are put in as they are, in a
 * single pass, so a value that looks like a placeholder is not filled in a second time.
 *
 * @param {string} key for example "progress.images"
 * @param {Record<string, string | number>} [params] for example {done: 3, total: 9}
 * @returns {string} for example "3 / 9 imagens"; the key itself if there is no such text
 */
export function t(key, params = {}) {
  const text = STRINGS[getLang()]?.[key] ?? STRINGS[DEFAULT_LANG][key] ?? key;
  return text.replace(/\{(\w+)\}/g, (placeholder, name) =>
    Object.hasOwn(params, name) ? String(params[name]) : placeholder);
}

/**
 * A date and time for the person to read, in the current language and in the time zone of the
 * device: "2026-10-11T14:03:22.123+00:00" (how the server writes times) becomes "11/10/2026 11:03".
 *
 * @param {string | null | undefined} isoText
 * @returns {string} what could not be read as a date is returned as it is (null as "")
 */
export function formatDateTime(isoText) {
  const date = new Date(isoText);
  if (isoText == null || Number.isNaN(date.getTime())) return String(isoText ?? "");
  const locale = getLang() === "pt" ? "pt-BR" : "en-GB";
  return new Intl.DateTimeFormat(locale, { dateStyle: "short", timeStyle: "short" }).format(date);
}
