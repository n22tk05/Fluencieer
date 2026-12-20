/**
 * Pure text-alignment & script-stitching utilities for Side Panel teleprompter.
 */

export function normWords(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\u00c0-\u024f\u1e00-\u1eff']+/gi, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

export function isProgressiveRevision(prevText: string, nextText: string): boolean {
  const prevW = normWords(prevText);
  const nextW = normWords(nextText);
  if (prevW.length === 0 || nextW.length === 0) return false;
  if (prevW.join(" ") === nextW.join(" ")) return true;
  if (nextW.length < Math.max(1, prevW.length - 2)) return false;

  // 1. Strong leading prefix match (first >= 3 words identical -> same ongoing caption turn)
  const prefixCheck = Math.min(3, prevW.length, nextW.length);
  if (
    prefixCheck >= 2 &&
    prevW.slice(0, prefixCheck).join(" ") === nextW.slice(0, prefixCheck).join(" ")
  ) {
    return true;
  }

  // 2. Order-tolerant multiset overlap in leading window (immune to 1-2 revised/deleted words)
  const windowCounts = new Map<string, number>();
  const windowLen = Math.min(nextW.length, prevW.length + 5);
  for (let k = 0; k < windowLen; k++) {
    const w = nextW[k];
    if (w) windowCounts.set(w, (windowCounts.get(w) ?? 0) + 1);
  }
  let matched = 0;
  for (const pw of prevW) {
    const avail = windowCounts.get(pw) ?? 0;
    if (avail > 0) {
      matched += 1;
      windowCounts.set(pw, avail - 1);
    }
  }
  return matched / prevW.length >= 0.65;
}

function stemWord(w: string): string {
  const base = w.replace(/'s$/, "");
  if (base.length >= 4 && base.endsWith("s") && !base.endsWith("ss")) {
    return base.slice(0, -1);
  }
  return base;
}

export function combineScriptNoDup(prefix: string, locked: string): string {
  const p = prefix.trim();
  const l = locked.trim();
  if (!p) return l;
  if (!l) return p;
  if (p.toLowerCase().endsWith(l.toLowerCase())) return p;

  // Fuzzy tail-overlap guard: if user already read the locked branch aloud (even with STT
  // mishearings like "what's" vs "what" or "commit" vs "commits"), never append `locked` twice!
  const pWords = normWords(p);
  const lWords = normWords(l);
  if (lWords.length >= 3 && pWords.length >= lWords.length - 2) {
    const pStems = pWords.map(stemWord);
    const lStems = lWords.map(stemWord);
    const tailWin = pStems.slice(-(lStems.length + 8));

    // 1. If the leading 3-word phrase of `locked` (e.g. "an example of") already appears
    // in the tail of `prefix`, the user is already reading/rephrasing `locked` aloud.
    const lead3 = lStems.slice(0, 3).join(" ");
    if (lead3 && tailWin.join(" ").includes(lead3)) {
      return p;
    }

    // 2. Stemmed multiset coverage >= 50% in tail window -> already spoken!
    const tailCounts = new Map<string, number>();
    for (const w of tailWin) {
      tailCounts.set(w, (tailCounts.get(w) ?? 0) + 1);
    }
    let matched = 0;
    for (const lw of lStems) {
      const avail = tailCounts.get(lw) ?? 0;
      if (avail > 0) {
        matched += 1;
        tailCounts.set(lw, avail - 1);
      }
    }
    if (matched / lStems.length >= 0.5) {
      return p;
    }
  }

  // Normalize hyphens & punctuation so "...speech-to-text." + "speech to text..." never duplicates
  const lRaw = l.split(/\s+/);
  const lNorm = lRaw.map((w) => w.toLowerCase().replace(/[^a-z0-9']+/g, ""));
  const pFlatTail = pWords.slice(-8).join("");
  for (let k = Math.min(5, lNorm.length); k >= 1; k--) {
    const leadFlat = lNorm.slice(0, k).join("");
    if (leadFlat.length >= 3 && pFlatTail.endsWith(leadFlat)) {
      const tail = lRaw.slice(k).join(" ").trim();
      return tail ? `${p} ${tail}` : p;
    }
  }
  return `${p} ${l}`;
}

export function isEndingBranchText(text: string): boolean {
  return /[.!?]["')\]]*$/.test(text.trim());
}

export function hasReadFullBranch(liveSpoken: string, lockedBranch: string): boolean {
  const lockedW = normWords(lockedBranch).map(stemWord);
  const liveW = normWords(liveSpoken).map(stemWord);
  if (lockedW.length === 0 || liveW.length < Math.max(1, lockedW.length - 1)) return false;

  const tailWindow = liveW.slice(-(lockedW.length + 6));
  const tailCounts = new Map<string, number>();
  for (const w of tailWindow) {
    tailCounts.set(w, (tailCounts.get(w) ?? 0) + 1);
  }
  let matched = 0;
  for (const lw of lockedW) {
    const avail = tailCounts.get(lw) ?? 0;
    if (avail > 0) {
      matched += 1;
      tailCounts.set(lw, avail - 1);
    }
  }
  const coverage = matched / lockedW.length;
  if (coverage < 0.65) return false;

  const endNeed = lockedW.slice(-Math.min(2, lockedW.length));
  const liveEnd = liveW.slice(-4);
  return endNeed.some((w) => liveEnd.includes(w));
}
