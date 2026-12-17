// Tabellen nach APA (7. Auflage): volle Seitenbreite, nur waagerechte Linien (oben, unter
// dem Kopf, unten), Beschriftung oben links: Nummer fett, darunter der Titel kursiv.
// Tabellen dürfen über Seiten umbrechen; der Kopf wird dann wiederholt.
#let _apa-align(a) = if a == auto or a == center { left } else { a }
#let _apa-done(it) = it.children.len() > 0 and it.children.last().func() == table.hline
#show table: it => {
  if _apa-done(it) { return it }
  let n = it.columns.len()
  let cols = if it.columns.all(c => c == auto) {
    if n == 1 { (1fr,) } else { (2fr,) + (1fr,) * (n - 1) }
  } else { it.columns }
  let aligns = if type(it.align) == array { it.align.map(_apa-align) } else { _apa-align(it.align) }
  table(columns: cols, align: aligns, inset: 6pt, stroke: none,
        table.hline(y: 0, stroke: 1pt), ..it.children, table.hline(stroke: 1pt))
}
#show table: set par(justify: false)
#show list: set par(justify: false)
#show enum: set par(justify: false)
#show figure.where(kind: "quarto-float-tbl"): set block(breakable: true)
// sticky: Beschriftung bleibt bei der Tabelle (kein Umbruch zwischen Titel und Tabelle)
#show figure.caption.where(kind: "quarto-float-tbl"): it => align(left, block(width: 100%, sticky: true)[
  #strong[#it.supplement #context it.counter.display(it.numbering)] \
  #emph(it.body)
])
