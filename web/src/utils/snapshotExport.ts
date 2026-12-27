import type { TurnAggregate } from '../types/inspector';
import { formatFixed, formatMs, formatPct, formatScore } from './format';

export function buildTurnCardSnapshotText(turn: TurnAggregate): string {
  const spoken =
    turn.user_clean_text || turn.user_raw_text || turn.branches?.spoken_prefix || '—';
  const lines: string[] = [
    `Lượt #${turn.turn_id}`,
    `Lời đã nói: ${spoken}`,
    '',
    '3 nhánh gợi ý:',
  ];

  const slots = turn.branches?.slots ?? [];
  if (slots.length === 0) {
    lines.push('(Chưa có nhánh gợi ý)');
  } else {
    slots.forEach((slot, idx) => {
      const num = idx + 1;
      const label = slot.intent_label || `Slot ${slot.slot_id}`;
      const text = slot.clean_text || slot.raw_llm_output || '—';
      const droppedSuffix = slot.anti_repeat?.dropped ? ' (Bị loại lặp ý)' : '';
      lines.push(`${num}. [${label}] ${text}${droppedSuffix}`);
    });
  }

  return lines.join('\n');
}

export function buildTurnSnapshotMarkdown(
  turn: TurnAggregate,
  promptHeads: Record<string, string>,
  sessionId?: string,
): string {
  const lines: string[] = [];
  lines.push(`# Fluencieer Turn #${turn.turn_id} Snapshot`);
  lines.push(`- Session: \`${sessionId || 'unknown'}\``);
  if (turn.bookmarked) {
    lines.push(`- Bookmark: Đã đánh dấu${turn.bookmark_note ? ` — ${turn.bookmark_note}` : ''}`);
  }
  if (turn.adoption) {
    lines.push(
      `- Adoption: ${turn.adoption.is_ai_miss ? 'AI MISS' : `Khớp nhánh #${turn.adoption.best_matched_branch_id ?? 1}`} (similarity=${formatScore(turn.adoption.best_similarity)})`,
    );
  }
  lines.push('');

  if (turn.partner_text_en) {
    lines.push('## Đối phương');
    lines.push(`- EN: ${turn.partner_text_en}`);
    if (turn.partner_text_vi) {
      lines.push(`- VI (${turn.partner_translation_engine || 'unknown'}, ${formatMs(turn.partner_translation_ms)}): ${turn.partner_text_vi}`);
    }
    lines.push('');
  }

  lines.push('## Người dùng (STT)');
  lines.push(`- Raw: ${turn.user_raw_text || '—'}`);
  lines.push(`- Clean: ${turn.user_clean_text || '—'}`);
  if (turn.user_stripped_fillers?.length) {
    lines.push(`- Fillers đã lọc: ${turn.user_stripped_fillers.join(', ')}`);
  }
  lines.push('');

  if (turn.retrieval) {
    lines.push('## GraphRAG 1-hop Subgraph');
    lines.push(
      `- Seed: \`${turn.retrieval.selected_seed_id || 'none'}\` (${turn.retrieval.selection_reason || '—'}) · Retrieval: ${formatMs(turn.retrieval.retrieval_ms)} · Tokens: ${turn.retrieval.subgraph_tokens ?? '—'}`,
    );
    if (turn.retrieval.neighbor_candidates?.length) {
      for (const n of turn.retrieval.neighbor_candidates) {
        lines.push(
          `  - ${n.selected ? '[SELECTED]' : '[DROPPED]'} ${n.title} (${n.node_id}) · rel=${n.rel || '—'} · score=${formatScore(n.total_score)}${n.drop_reason ? ` · lý do: ${n.drop_reason}` : ''}`,
        );
      }
    }
    lines.push('');
  }

  if (turn.branches) {
    lines.push('## 3 Nhánh gợi ý & GPU KV-Cache');
    lines.push(
      `- Kind: ${turn.branches.kind || 'pause'} · Shared Head: \`${turn.branches.shared_head_hash || '—'}\` (${turn.branches.kv_head_matched_prefill ? 'KV HIT' : 'KV MISS'}) · E2E: ${formatMs(turn.branches.waterfall?.total_e2e_ms ?? turn.branches.total_ms)}`,
    );
    for (const s of turn.branches.slots) {
      const t = s.llama_timings;
      lines.push(
        `- Slot ${s.slot_id} (${s.intent_label || `Nhánh ${s.slot_id + 1}`}): ${s.clean_text || s.raw_llm_output || '—'}`,
      );
      lines.push(
        `  - KV: cache_n=${t?.cache_n ?? '—'}, prompt_n=${t?.prompt_n ?? '—'}, hit=${formatPct(t?.kv_hit_pct, 1)}, tok/s=${formatFixed(t?.tok_per_s, 1)}, ttft=${formatMs(t?.ttft_ms)}`,
      );
      if (s.anti_repeat?.dropped) {
        lines.push(`  - Anti-Repeat: BỊ LOẠI (overlap=${formatScore(s.anti_repeat.overlap_ratio)} >= ${s.anti_repeat.threshold ?? 0.65})`);
      }
      if (s.gloss?.text_vi) {
        lines.push(`  - Gloss VI: ${s.gloss.text_vi}`);
      }
    }
    lines.push('');
  }

  const headHash = turn.branches?.shared_head_hash || turn.prefill?.shared_head_hash;
  const headText = headHash ? promptHeads[headHash] : undefined;
  const jsonPayload = {
    session_id: sessionId || null,
    turn_id: turn.turn_id,
    partner: {
      en: turn.partner_text_en,
      vi: turn.partner_text_vi,
      engine: turn.partner_translation_engine,
    },
    user: {
      raw: turn.user_raw_text,
      clean: turn.user_clean_text,
      fillers: turn.user_stripped_fillers,
    },
    retrieval: turn.retrieval,
    branches: turn.branches,
    adoption: turn.adoption,
    shared_head_hash: headHash || null,
    shared_head_preview: headText ? headText.slice(0, 600) : null,
  };

  lines.push('## JSON Bundle');
  lines.push('```json');
  lines.push(JSON.stringify(jsonPayload, null, 2));
  lines.push('```');
  return lines.join('\n');
}
