const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const html = fs.readFileSync("templates/index.html", "utf8");
const inizio = html.indexOf("  function numeroDaTesto(re) {");
const fine = html.indexOf("  function totaliMoto(dati) {");
assert.ok(inizio >= 0 && fine > inizio, "funzioni parser non trovate");

const codiceParser = html.slice(inizio, fine);
const contesto = {
  console,
  normalizza: (valore) => String(valore || "").toLowerCase(),
  estraiDataRicordo: () => "",
  aISO: () => "2026-12-27",
  nuovoId: () => "test-id",
  Date,
};
vm.createContext(contesto);
vm.runInContext(`${codiceParser}\nthis.parseVoceMoto = parseVoceMoto;`, contesto);

const parse = contesto.parseVoceMoto;

{
  const voce = parse("ho fatto benzina 20 euro, 12 litri, km 4500");
  assert.equal(voce.tipo, "benzina");
  assert.equal(voce.km, 4500);
  assert.equal(voce.litri, 12);
  assert.equal(voce.spesa, 20);
}

{
  const voce = parse("benzina 20 euro, 12 litri, 4.500 km");
  assert.equal(voce.km, 4500);
  assert.equal(voce.litri, 12);
  assert.equal(voce.spesa, 20);
}

console.log("OK: parser diario moto riconosce km 4500 e 4.500 km senza perdere litri/euro");
