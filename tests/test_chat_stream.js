const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const html = fs.readFileSync("templates/index.html", "utf8");
const inizio = html.indexOf("  class SSEParser {");
const fine = html.indexOf("\n\n  async function leggiErroreHttp", inizio);
assert.ok(inizio >= 0 && fine > inizio, "SSEParser/consumer non trovati");

const frameCallbacks = [];
const contesto = {
  TextDecoder,
  TextEncoder,
  console,
  requestAnimationFrame: (callback) => { frameCallbacks.push(callback); return frameCallbacks.length; }
};
vm.createContext(contesto);
vm.runInContext(`${html.slice(inizio, fine)}\nthis.SSEParser = SSEParser;\nthis.leggiRispostaStream = leggiRispostaStream;`, contesto);
const { SSEParser, leggiRispostaStream } = contesto;

function frammenta(bytes, pattern) {
  const parti = [];
  let offset = 0;
  let i = 0;
  while (offset < bytes.length) {
    const quanti = pattern[i++ % pattern.length];
    parti.push(bytes.slice(offset, offset + quanti));
    offset += quanti;
  }
  return parti;
}

function eventoDati(testo) {
  return `data: ${JSON.stringify(testo)}\n\n`;
}

function mockResponse(contentType, chunks) {
  let indice = 0;
  return {
    headers: { get: (nome) => nome.toLowerCase() === "content-type" ? contentType : null },
    body: {
      getReader() {
        return {
          async read() {
            if (indice >= chunks.length) return { value: undefined, done: true };
            return { value: chunks[indice++], done: false };
          }
        };
      }
    }
  };
}

async function consuma(contentType, wire, pattern, risposta = { content: "" }) {
  const bytes = new TextEncoder().encode(wire);
  const render = [];
  await leggiRispostaStream(mockResponse(contentType, frammenta(bytes, pattern)), risposta, () => {
    render.push(risposta.content);
  });
  while (frameCallbacks.length) frameCallbacks.shift()();
  return { risposta, render };
}

(async () => {
  {
    const testo = "Titolo ✅\n\n```js\nconst saluto = 'ciao';\n```\nLinea finale\\ con \"virgolette\"";
    const wire = `: ready\n\n: heartbeat\n\n${eventoDati(testo)}event: done\ndata: \n\n`;
    const { risposta, render } = await consuma("text/event-stream; charset=utf-8", wire, [1, 2, 1, 3, 5, 1, 8]);
    assert.equal(risposta.content, testo, "il loop deve consegnare solo il valore JSON, non framing/heartbeat");
    assert.deepEqual(render, [testo], "il rendering deve essere schedulato solo quando arriva contenuto");
  }

  {
    // JSON e UTF-8 sono spezzati in punti arbitrari, anche dentro emoji, escape,
    // backslash e virgolette: il parser deve attendere l'evento completo.
    const chunk = "prima\\riga\nseconda ✅\\\"quota\"\\\\fine";
    const wire = `: heartbeat\n\n${eventoDati(chunk)}event: done\ndata: \n\n`;
    const { risposta } = await consuma("text/event-stream", wire, [1, 1, 2, 1, 4, 3]);
    assert.equal(risposta.content, chunk, "JSON spezzato e UTF-8 devono restare lossless");
  }

  {
    const chunks = ["prima riga\n", "\n", "```text\r\n: heartbeat\r\ncorpo\r\n```\r\n", "ultima riga"];
    const atteso = chunks.join("");
    const wire = chunks.map(eventoDati).join("") + "event: done\ndata: \n\n";
    const { risposta } = await consuma("text/event-stream", wire, [7, 1, 9, 2, 3, 1]);
    assert.equal(risposta.content, atteso, "Markdown e newline del provider non devono essere alterati");
    assert.match(risposta.content, /: heartbeat/, "un heartbeat dentro il testo JSON è contenuto, non commento SSE");
  }

  {
    const { risposta, render } = await consuma("text/plain; charset=utf-8", "plain ✅\n**Markdown non parsato qui**", [1, 2, 1, 4]);
    assert.equal(risposta.content, "plain ✅\n**Markdown non parsato qui**", "fallback plain-text invariato");
    assert.equal(render.length, 1);
  }

  {
    const risposta = { content: "contenuto già ricevuto" };
    await assert.rejects(
      () => consuma("text/event-stream", `${eventoDati("contenuto già ricevuto")}\n`, [2, 1, 3], risposta),
      /Flusso SSE terminato prematuramente: evento done mancante/
    );
    assert.equal(risposta.content, "contenuto già ricevutocontenuto già ricevuto", "EOF prematuro deve preservare il contenuto parziale");
  }

  {
    // Un abort è un errore del reader e non deve essere trasformato in testo SSE.
    let indice = 0;
    const risposta = { content: "parziale" };
    const res = {
      headers: { get: () => "text/event-stream" },
      body: { getReader: () => ({
        async read() {
          if (indice++) throw Object.assign(new Error("stop"), { name: "AbortError" });
          return { value: new TextEncoder().encode(eventoDati(" altro")), done: false };
        }
      }) }
    };
    await assert.rejects(() => leggiRispostaStream(res, risposta, () => {}), (e) => e.name === "AbortError");
    assert.equal(risposta.content, "parziale altro");
  }

  console.log("OK: loop SSE integrato usa SSEParser, preserva JSON/UTF-8/Markdown, ignora heartbeat, mantiene plain-text e segnala EOF prematuro");
})().catch((errore) => {
  console.error(errore);
  process.exitCode = 1;
});
