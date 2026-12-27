const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const html = fs.readFileSync("templates/index.html", "utf8");
const inizio = html.indexOf("  function parsePianoStudio(testo) {");
const fine = html.indexOf("  function carteDaRipassare(dati) {");
assert.ok(inizio >= 0 && fine > inizio, "funzioni piano non trovate");

const memoria = {
  memorie: [],
  promemoria: [{ id: "esistente", testo: "non toccare", scadenza: 4102444800000, fatto: false }],
  carte: [],
  moto: [],
  piani: [],
  citta: ""
};
class DataTest extends Date {
  constructor(...args) { super(...(args.length ? args : [2026, 11, 27, 12, 0, 0])); }
  static now() { return new Date(2026, 11, 27, 12, 0, 0).getTime(); }
}
const contesto = {
  console,
  Date: DataTest,
  normalizza: (valore) => String(valore || "").toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, ""),
  estraiDataRicordo: (testo) => {
    const m = String(testo).match(/(\d{1,2})[\/-](\d{1,2})[\/-](\d{4})/);
    return m ? `${m[3]}-${m[2].padStart(2, "0")}-${m[1].padStart(2, "0")}` : "";
  },
  aISO: (data) => {
    const p = (n) => String(n).padStart(2, "0");
    return `${data.getFullYear()}-${p(data.getMonth() + 1)}-${p(data.getDate())}`;
  },
  nuovoId: (() => { let n = 0; return () => `test-${++n}`; })(),
  leggiMaggiordomo: () => JSON.parse(JSON.stringify(memoria)),
  aggiornaMaggiordomo: (modifica) => {
    const copia = JSON.parse(JSON.stringify(memoria));
    modifica(copia);
    Object.assign(memoria, copia);
    return copia;
  },
  controllaPromemoria: () => {}
};
vm.createContext(contesto);
vm.runInContext(`${html.slice(inizio, fine)}\nthis.parsePianoStudio = parsePianoStudio;\nthis.salvaPianoStudio = salvaPianoStudio;`, contesto);

const parse = contesto.parsePianoStudio;
const salva = contesto.salvaPianoStudio;
const richiesta = "Prepara un piano di studio per la verifica di storia il 30/12/2026";
const piano = parse(richiesta);
assert.ok(piano, "la richiesta deve essere riconosciuta");
assert.equal(piano.materia, "storia", "la materia non deve includere 'la verifica di'");
assert.equal(piano.dataISO, "2026-12-30");

// Due invii uguali creano una sola voce piano ma mantengono i promemoria unici.
const primo = salva(piano);
const promemoriaDopoPrimoInvio = memoria.promemoria.length;
const secondo = salva(piano);
assert.equal(memoria.piani.length, 1, "un piano identico non va duplicato");
assert.equal(memoria.promemoria.length, promemoriaDopoPrimoInvio, "i promemoria non vanno duplicati");
assert.equal(memoria.promemoria[0].testo, "non toccare", "il promemoria esistente va conservato");
assert.equal(primo.creati, 3);
assert.equal(secondo.creati, 0);

// Una data molto futura resta riconosciuta, ma il limite operativo conserva al massimo 60 giornate.
const futuro = parse("Organizza lo studio di matematica entro il 30/12/2099");
assert.ok(futuro);
const esitoFuturo = salva(futuro);
assert.equal(esitoFuturo.giorni, 60);
assert.match(esitoFuturo.testo, /copre solo i primi 60 giorni/);
assert.equal(memoria.promemoria.filter((p) => p.testo.startsWith("Studio matematica:")).length, 60);
assert.ok(!memoria.promemoria.some((p) => p.testo.startsWith("Studio matematica:") && p.testo.includes("Ripasso finale")));

console.log("OK: piano studio riconosce materia, deduplica piani/promemoria e limita a 60 giornate");
