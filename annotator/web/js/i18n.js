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
    "projects.emptyHint": "No computador, crie um projeto na tela de administração (/admin/).",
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

    // --- the admin page (web/admin/, js/admin/): every text of it has a key that starts with "admin.". The sentences
    // of the problems, warnings and skipped files in the reports are the server's, in English, and are shown as they are
    "admin.title": "Anotador de imagens — administração",
    "admin.lang.label": "Idioma",
    "admin.loading": "Carregando…",
    "admin.retry": "Tentar de novo",
    "admin.cancel": "Cancelar",
    "admin.close": "Fechar",
    "admin.loadFailed": "Não foi possível carregar esta tela.",

    // admin: the login
    "admin.login.title": "Administração",
    "admin.login.intro": "Digite o código de acesso do administrador (ANNOTATOR_ADMIN_PASSCODE, no arquivo .env).",
    "admin.login.passcode": "Código do administrador",
    "admin.login.submit": "Entrar",
    "admin.login.checking": "Verificando…",
    "admin.login.needPasscode": "Digite o código de acesso.",

    // admin: facts about a project, on its card and on its screen
    "admin.facts.annotations": "Anotações",
    "admin.facts.missing": "Imagens sem arquivo",
    "admin.facts.lastActivity": "Última atividade",
    "admin.facts.noActivity": "nenhuma ainda",
    "admin.facts.archived": "Arquivado",

    // admin: the list of projects
    "admin.projects.title": "Projetos",
    "admin.projects.new": "Novo projeto",
    "admin.projects.empty": "Ainda não há projetos.",
    "admin.projects.emptyHint": "Crie o primeiro: escolha a pasta de imagens e, se houver, o arquivo de caixas e o de fila.",
    "admin.projects.settings": "Configurações",
    "admin.projects.refresh": "Atualizar",
    "admin.projects.export": "Exportar",
    "admin.projects.archive": "Arquivar",
    "admin.projects.unarchive": "Desarquivar",
    "admin.projects.delete": "Excluir",
    "admin.projects.actionOn": "{action}: {name}",
    "admin.projects.refreshOf": "Atualização de “{name}”",
    "admin.projects.exportOf": "Exportação de “{name}”",
    "admin.projects.nowDeleted": "Projeto “{name}” excluído.",

    // admin: the new-project form
    "admin.new.title": "Novo projeto",
    "admin.new.back": "← Projetos",
    "admin.new.intro": "O projeto é feito com arquivos da pasta de dados, que o servidor só lê. Escolha-os e clique em Verificar.",
    "admin.new.name": "Nome",
    "admin.new.nameHint": "De 1 a 64 letras (sem acento), números, _ ou -.",
    "admin.new.imagesDir": "Pasta de imagens",
    "admin.new.boxesFile": "Arquivo de caixas (opcional)",
    "admin.new.queueFile": "Arquivo de fila (opcional)",
    "admin.new.choose": "Escolha…",
    "admin.new.none": "(nenhum)",
    "admin.new.folder": "{path} — imagens: {count}",
    "admin.new.noFolders": "Não há nenhuma pasta com imagens na pasta de dados.",
    "admin.new.check": "Verificar",
    "admin.new.checking": "Verificando…",
    "admin.new.create": "Criar projeto",
    "admin.new.creating": "Criando…",
    "admin.new.createHint": "Criar só fica disponível depois de uma verificação sem problemas.",

    // admin: the report of a check
    "admin.report.title": "Resultado da verificação",
    "admin.report.counts": "Imagens: {images} · Caixas: {boxes}",
    "admin.report.problems": "Problemas (impedem a criação)",
    "admin.report.warnings": "Avisos (não impedem a criação)",
    "admin.report.ok": "Nenhum problema. O projeto pode ser criado.",
    "admin.report.note": "As frases dos problemas e dos avisos vêm do servidor, em inglês.",

    // admin: the queue order, in the form and in the settings of a project
    "admin.order.title": "Ordem da fila",
    "admin.order.help": "O grupo de cima é trabalhado primeiro. Uma imagem que está em dois grupos fica no primeiro deles.",
    "admin.order.afterCheck": "Verifique para ver os grupos do arquivo de fila e colocá-los em ordem.",
    "admin.order.images": "imagens: {count}",
    "admin.order.up": "Subir “{name}”",
    "admin.order.down": "Descer “{name}”",

    // admin: one project
    "admin.project.back": "← Projetos",
    "admin.project.imagesDir": "Pasta de imagens",
    "admin.project.boxesFile": "Arquivo de caixas",
    "admin.project.queueFile": "Arquivo de fila",
    "admin.project.createdAt": "Criado em",
    "admin.project.none": "nenhum",
    "admin.project.isArchived": "Este projeto está arquivado: o especialista não o vê.",
    "admin.project.noQueueFile": "Este projeto não tem arquivo de fila, então não há ordem para mudar.",
    "admin.project.noGroups": "O arquivo de fila não tem grupos.",
    "admin.project.unusedGroups": "Grupos do arquivo que não contam: {groups}",
    "admin.project.saveOrder": "Salvar ordem",
    "admin.project.discardOrder": "Descartar mudanças",
    "admin.project.orderSaved": "Ordem da fila salva.",
    "admin.project.refreshTitle": "Atualizar a partir das pastas",
    "admin.project.refreshHelp": "Procura imagens novas na pasta, marca as que sumiram e refaz a fila a partir do arquivo de fila. Não mexe nas anotações.",
    "admin.project.refresh": "Atualizar",
    "admin.project.refreshing": "Atualizando…",
    "admin.project.refreshAdded": "Imagens novas",
    "admin.project.refreshMissing": "Imagens sem arquivo",
    "admin.project.refreshRequeued": "Imagens que mudaram de lugar na fila",
    "admin.project.refreshSkipped": "Arquivos ignorados",
    "admin.project.refreshProblems": "A atualização não foi feita",
    "admin.project.archiveTitle": "Arquivar",
    "admin.project.archiveHelp": "Um projeto arquivado some da lista do especialista. Nada é apagado, e ele pode voltar a qualquer hora.",
    "admin.project.archive": "Arquivar projeto",
    "admin.project.unarchive": "Desarquivar projeto",
    "admin.project.nowArchived": "Projeto “{name}” arquivado.",
    "admin.project.nowActive": "Projeto “{name}” desarquivado.",
    "admin.project.deleteTitle": "Excluir",
    "admin.project.deleteHelp": "Só é possível enquanto o projeto não tem nenhuma anotação nem decisão sobre caixas. Remove o projeto, suas imagens registradas e suas etiquetas.",
    "admin.project.deleteBlocked": "Este projeto já tem anotações ou decisões sobre caixas, então não pode ser excluído. Arquive-o para escondê-lo do especialista.",
    "admin.project.delete": "Excluir projeto",
    "admin.project.deleteQuestion": "Excluir o projeto “{name}”?",
    "admin.project.deleteText": "Não dá para desfazer. Os arquivos da pasta de dados não são tocados.",
    "admin.project.deleteConfirm": "Excluir",

    // admin: the export of a project's annotations as a COCO file (js/admin/project.js, and the Export button of the list)
    "admin.export.title": "Exportar para o treino (COCO)",
    "admin.export.help": "Grava um arquivo COCO JSON com as anotações do especialista na pasta exports/ do computador. É uma fotografia de um único momento, então pode ser feita com o especialista trabalhando. O programa nunca sobrescreve nem apaga uma exportação: o treino aponta para o arquivo exato.",
    "admin.export.includeUnfinished": "Incluir imagens não concluídas",
    "admin.export.scopeFinished": "Serão exportadas as imagens concluídas: {done} de {total}.",
    "admin.export.scopeAll": "Serão exportadas todas as {total} imagens, cada uma com o seu estado (concluída, em andamento, pulada ou a fazer).",
    "admin.export.button": "Exportar",
    "admin.export.exporting": "Exportando…",
    "admin.export.done": "Exportação pronta: {images} imagens e {annotations} anotações ({size}).",
    "admin.export.file": "Arquivo",
    "admin.export.images": "Imagens",
    "admin.export.size": "Tamanho",
    "admin.export.where": "O arquivo está em exports/{name}/, no computador.",
    "admin.export.finishedOnly": "Só as imagens concluídas foram exportadas. Para incluir as outras, use a tela do projeto (Configurações).",
    "admin.export.earlier": "Exportações anteriores",
    "admin.export.none": "Nenhuma exportação ainda.",
    "admin.export.download": "Baixar",
    "admin.export.downloadOf": "Baixar {file}",

    // admin: the backups, a card under the list of projects (js/admin/projects.js)
    "admin.backups.title": "Backups",
    "admin.backups.help": "Uma cópia de todo o banco de dados: projetos, anotações e máscaras. O servidor faz uma sozinho quando inicia e a cada 24 horas enquanto está rodando (menos enquanto o banco ainda não tem nenhum projeto), e guarda as 10 automáticas mais recentes. Os backups manuais e os feitos antes de uma restauração nunca são apagados. Os arquivos ficam na pasta backups/ do computador: no fim de cada dia de trabalho, aperte “Fazer backup agora” e copie essa pasta para outro disco. Para restaurar um backup, veja “Backups e restauração” no README: é um comando, com o servidor parado.",
    "admin.backups.button": "Fazer backup agora",
    "admin.backups.backingUp": "Fazendo backup…",
    "admin.backups.done": "Backup pronto: {file} ({size}).",
    "admin.backups.earlier": "Backups feitos",
    "admin.backups.none": "Nenhum backup ainda.",
    "admin.backups.kind.auto": "Automático",
    "admin.backups.kind.manual": "Manual",
    "admin.backups.kind.pre-restore": "Antes de restaurar",

    // admin: the sentences for the admin API's error codes (see adminErrorText in js/admin/logic.js)
    "admin.error.network": "O servidor não respondeu. Ele está rodando? Confira com: docker compose ps",
    "admin.error.exists": "Já existe um projeto com esse nome (maiúsculas e minúsculas contam como o mesmo nome).",
    "admin.error.in_use": "O projeto tem anotações ou decisões sobre caixas, então não pode ser excluído. Arquive-o.",
    "admin.error.project_problems": "O projeto tem problemas que precisam ser corrigidos antes.",
    "admin.error.invalid_path": "A pasta de imagens do projeto não pode ser lida: {message}",
    "admin.error.invalid_request": "O pedido não é válido: {message}",
    "admin.error.unsupported_media_type": "O servidor recusou o pedido: {message}",
    "admin.error.export_failed": "A pasta de exportações não pôde ser usada. Detalhe do servidor: {message}",
    "admin.error.backup_failed": "O backup não pôde ser feito ou lido. Detalhe do servidor: {message}",
    "admin.error.server_running": "O servidor está rodando, então a restauração não pode ser feita. Pare-o antes: docker compose stop annotator",
    "admin.error.not_found": "Não foi encontrado (atualize a tela): {message}",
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
    "projects.emptyHint": "On the computer, create one on the admin screen (/admin/).",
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

    // --- the admin page (web/admin/, js/admin/): every text of it has a key that starts with "admin.". The sentences
    // of the problems, warnings and skipped files in the reports are the server's, in English, and are shown as they are
    "admin.title": "Image annotator — admin",
    "admin.lang.label": "Language",
    "admin.loading": "Loading…",
    "admin.retry": "Try again",
    "admin.cancel": "Cancel",
    "admin.close": "Close",
    "admin.loadFailed": "This screen could not be loaded.",

    // admin: the login
    "admin.login.title": "Administration",
    "admin.login.intro": "Enter the admin passcode (ANNOTATOR_ADMIN_PASSCODE, in the .env file).",
    "admin.login.passcode": "Admin passcode",
    "admin.login.submit": "Sign in",
    "admin.login.checking": "Checking…",
    "admin.login.needPasscode": "Enter the passcode.",

    // admin: facts about a project, on its card and on its screen
    "admin.facts.annotations": "Annotations",
    "admin.facts.missing": "Images without a file",
    "admin.facts.lastActivity": "Last activity",
    "admin.facts.noActivity": "none yet",
    "admin.facts.archived": "Archived",

    // admin: the list of projects
    "admin.projects.title": "Projects",
    "admin.projects.new": "New project",
    "admin.projects.empty": "There are no projects yet.",
    "admin.projects.emptyHint": "Make the first one: pick the images folder and, if there are any, the boxes file and the queue file.",
    "admin.projects.settings": "Settings",
    "admin.projects.refresh": "Refresh",
    "admin.projects.export": "Export",
    "admin.projects.archive": "Archive",
    "admin.projects.unarchive": "Unarchive",
    "admin.projects.delete": "Delete",
    "admin.projects.actionOn": "{action}: {name}",
    "admin.projects.refreshOf": "Refresh of “{name}”",
    "admin.projects.exportOf": "Export of “{name}”",
    "admin.projects.nowDeleted": "Project “{name}” deleted.",

    // admin: the new-project form
    "admin.new.title": "New project",
    "admin.new.back": "← Projects",
    "admin.new.intro": "The project is made from files of the data folder, which the server only reads. Pick them and click Check.",
    "admin.new.name": "Name",
    "admin.new.nameHint": "1 to 64 letters (no accents), digits, _ or -.",
    "admin.new.imagesDir": "Images folder",
    "admin.new.boxesFile": "Boxes file (optional)",
    "admin.new.queueFile": "Queue file (optional)",
    "admin.new.choose": "Choose…",
    "admin.new.none": "(none)",
    "admin.new.folder": "{path} — images: {count}",
    "admin.new.noFolders": "There is no folder with images in the data folder.",
    "admin.new.check": "Check",
    "admin.new.checking": "Checking…",
    "admin.new.create": "Create project",
    "admin.new.creating": "Creating…",
    "admin.new.createHint": "Create is only available after a check with no problems.",

    // admin: the report of a check
    "admin.report.title": "Check result",
    "admin.report.counts": "Images: {images} · Boxes: {boxes}",
    "admin.report.problems": "Problems (they block creation)",
    "admin.report.warnings": "Warnings (they do not block creation)",
    "admin.report.ok": "No problems. The project can be created.",
    "admin.report.note": "The sentences of the problems and warnings come from the server, in English.",

    // admin: the queue order, in the form and in the settings of a project
    "admin.order.title": "Queue order",
    "admin.order.help": "The group at the top is worked on first. An image that is in two groups belongs to the first of them.",
    "admin.order.afterCheck": "Check to see the groups of the queue file and put them in order.",
    "admin.order.images": "images: {count}",
    "admin.order.up": "Move “{name}” up",
    "admin.order.down": "Move “{name}” down",

    // admin: one project
    "admin.project.back": "← Projects",
    "admin.project.imagesDir": "Images folder",
    "admin.project.boxesFile": "Boxes file",
    "admin.project.queueFile": "Queue file",
    "admin.project.createdAt": "Created",
    "admin.project.none": "none",
    "admin.project.isArchived": "This project is archived: the expert does not see it.",
    "admin.project.noQueueFile": "This project has no queue file, so there is no order to change.",
    "admin.project.noGroups": "The queue file has no groups.",
    "admin.project.unusedGroups": "Groups of the file that do not count: {groups}",
    "admin.project.saveOrder": "Save order",
    "admin.project.discardOrder": "Discard changes",
    "admin.project.orderSaved": "Queue order saved.",
    "admin.project.refreshTitle": "Refresh from the folders",
    "admin.project.refreshHelp": "Looks for new pictures in the folder, flags the ones whose file has gone, and works the queue out again from the queue file. It does not touch the annotations.",
    "admin.project.refresh": "Refresh",
    "admin.project.refreshing": "Refreshing…",
    "admin.project.refreshAdded": "New images",
    "admin.project.refreshMissing": "Images without a file",
    "admin.project.refreshRequeued": "Images that moved in the queue",
    "admin.project.refreshSkipped": "Files that were skipped",
    "admin.project.refreshProblems": "The refresh was not done",
    "admin.project.archiveTitle": "Archive",
    "admin.project.archiveHelp": "An archived project disappears from the expert's list. Nothing is deleted, and it can come back at any time.",
    "admin.project.archive": "Archive project",
    "admin.project.unarchive": "Unarchive project",
    "admin.project.nowArchived": "Project “{name}” archived.",
    "admin.project.nowActive": "Project “{name}” unarchived.",
    "admin.project.deleteTitle": "Delete",
    "admin.project.deleteHelp": "Only possible while the project has no annotation and no decision on a box. It removes the project, its registered images and its labels.",
    "admin.project.deleteBlocked": "This project already has annotations or decisions on boxes, so it cannot be deleted. Archive it to hide it from the expert.",
    "admin.project.delete": "Delete project",
    "admin.project.deleteQuestion": "Delete the project “{name}”?",
    "admin.project.deleteText": "This cannot be undone. The files of the data folder are not touched.",
    "admin.project.deleteConfirm": "Delete",

    // admin: the export of a project's annotations as a COCO file (js/admin/project.js, and the Export button of the list)
    "admin.export.title": "Export for training (COCO)",
    "admin.export.help": "Writes a COCO JSON file with the expert's annotations into the computer's exports/ folder. It is a picture of a single moment, so it can be made while the expert works. The program never overwrites or deletes an export: the training points at the exact file.",
    "admin.export.includeUnfinished": "Include unfinished images",
    "admin.export.scopeFinished": "The finished images will be exported: {done} of {total}.",
    "admin.export.scopeAll": "All {total} images will be exported, each with its status (done, in progress, skipped or to do).",
    "admin.export.button": "Export",
    "admin.export.exporting": "Exporting…",
    "admin.export.done": "Export ready: {images} images and {annotations} annotations ({size}).",
    "admin.export.file": "File",
    "admin.export.images": "Images",
    "admin.export.size": "Size",
    "admin.export.where": "The file is in exports/{name}/, on the computer.",
    "admin.export.finishedOnly": "Only the finished images were exported. To include the others, use the project's screen (Settings).",
    "admin.export.earlier": "Earlier exports",
    "admin.export.none": "No exports yet.",
    "admin.export.download": "Download",
    "admin.export.downloadOf": "Download {file}",

    // admin: the backups, a card under the list of projects (js/admin/projects.js)
    "admin.backups.title": "Backups",
    "admin.backups.help": "A copy of the whole database: projects, annotations and masks. The server makes one by itself when it starts and every 24 hours while it runs (except while the database holds no project yet), and keeps the 10 newest automatic ones. Manual backups, and those made before a restore, are never deleted. The files are in the computer's backups/ folder: at the end of each working day, press “Back up now” and copy that folder to another disk. To restore a backup, see “Backups and restore” in the README: it is a command, run with the server stopped.",
    "admin.backups.button": "Back up now",
    "admin.backups.backingUp": "Backing up…",
    "admin.backups.done": "Backup ready: {file} ({size}).",
    "admin.backups.earlier": "Backups made",
    "admin.backups.none": "No backups yet.",
    "admin.backups.kind.auto": "Automatic",
    "admin.backups.kind.manual": "Manual",
    "admin.backups.kind.pre-restore": "Before a restore",

    // admin: the sentences for the admin API's error codes (see adminErrorText in js/admin/logic.js)
    "admin.error.network": "The server did not answer. Is it running? Check with: docker compose ps",
    "admin.error.exists": "A project with this name already exists (names that differ only in case are the same name).",
    "admin.error.in_use": "The project has annotations or decisions on boxes, so it cannot be deleted. Archive it instead.",
    "admin.error.project_problems": "The project has problems that must be fixed first.",
    "admin.error.invalid_path": "The project's images folder cannot be read: {message}",
    "admin.error.invalid_request": "The request is not valid: {message}",
    "admin.error.unsupported_media_type": "The server refused the request: {message}",
    "admin.error.export_failed": "The exports folder could not be used. Server detail: {message}",
    "admin.error.backup_failed": "The backup could not be made or read. Server detail: {message}",
    "admin.error.server_running": "The server is running, so a restore cannot be done. Stop it first: docker compose stop annotator",
    "admin.error.not_found": "Not found (refresh the screen): {message}",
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
