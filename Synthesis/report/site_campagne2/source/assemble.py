"""Assemble la page : source/template.html + source/index.json -> index.html (version locale, à ouvrir
directement) et source/index_artifact.html (même page sans en-tête, pour la publication en ligne)."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
idx = (HERE / 'index.json').read_text(encoding='utf-8').replace('</', '<\\/')
t = (HERE / 'template.html').read_text(encoding='utf-8').replace('/*INDEX_JSON*/', idx)
(HERE / 'index_artifact.html').write_text(t, encoding='utf-8')
head = '<!doctype html>\n<html lang="fr">\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
(HERE.parent / 'index.html').write_text(head + t.replace('href="code/', 'href="../../sct_generation/') + '\n</html>\n', encoding='utf-8')
print('index.html :', len(t) // 1024, 'Ko')
