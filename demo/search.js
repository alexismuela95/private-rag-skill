// The same search as skills/private-rag/scripts/index.py, for the languages of the example. A test compares the two.
"use strict";
function makeSearch(data) {
  const stop = new Set(data.stopwords);
  const heading = p => `${p.place}\n${p.text}`;

  function tokens(text) {
    const plain = text.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "");
    return (plain.match(/[\p{L}\p{N}_]+(?:[-.][\p{L}\p{N}_]+)*/gu) || []).filter(t => !stop.has(t))
      .map(t => t.length > 3 && /^\p{L}+$/u.test(t) && t.endsWith("s") ? t.slice(0, -1) : t);
  }

  // Only the pieces of the permitted levels are opened, and the words are counted only there
  function open(reader) {
    const levels = data.levels.slice(0, data.levels.indexOf(reader) + 1);
    const pieces = data.pieces.map((p, i) => ({ ...p, i })).filter(p => levels.includes(p.level));
    const counts = pieces.map(p => { const c = new Map(); for (const t of tokens(heading(p))) c.set(t, (c.get(t) || 0) + 1); return c; });
    const lengths = counts.map(c => [...c.values()].reduce((a, b) => a + b, 0));
    const frequency = t => counts.filter(c => c.has(t)).length;
    return { pieces, counts, lengths, average: lengths.reduce((a, b) => a + b, 0) / Math.max(1, lengths.length), frequency };
  }

  function byWords(o, question) {
    const scores = new Map(), asked = [...new Set(tokens(question))].map(t => [t, o.frequency(t)]);
    o.counts.forEach((c, n) => {
      let score = 0;
      for (const [t, f] of asked) if (c.has(t)) {
        const rare = Math.log(1 + (o.pieces.length - f + .5) / (f + .5));
        score += rare * c.get(t) * 2.5 / (c.get(t) + 1.5 * (.25 + .75 * o.lengths[n] / o.average));
      }
      if (score) scores.set(n, score);
    });
    return scores;
  }

  const before = (a, b) => a < b ? -1 : a > b ? 1 : 0;
  function order(o, scores) {
    return [...scores.keys()].sort((a, b) => scores.get(b) - scores.get(a) || before(o.pieces[a].id, o.pieces[b].id));
  }

  // `similar`: how similar each piece is to the question, calculated before with the language model
  function search(reader, question, by, similar) {
    const o = open(reader), lists = [];
    if (by !== "meaning") lists.push(byWords(o, question));
    if (by !== "words" && similar) lists.push(new Map(o.pieces.map((p, n) => [n, similar[p.i]])));
    const joined = new Map();  // the positions are added, because the scores cannot be compared
    for (const list of lists) order(o, list).forEach((n, place) => joined.set(n, (joined.get(n) || 0) + 1 / (61 + place)));
    return order(o, joined).map(n => o.pieces[n]);
  }
  return { search, tokens };
}
if (typeof module !== "undefined") module.exports = makeSearch;
