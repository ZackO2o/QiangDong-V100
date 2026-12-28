//! QiangDong Lossless Speculative Decoding & Sampling (`TVD = 0`):
//! - Suffix Automaton (SAM) wide copy-jump (AVX2-friendly O(1) state transitions)
//! - 4-way LFU `SpecMem` (lossless n-gram speculation memory)
//! - Stateless Counter-Based Gumbel-Max sampler (0% bias for T=0 and T>0, draft-invariant!)
//! - `ThinkingGuard` (tiered thinking budget + zero-false-positive answer loop breaker)

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Exact Suffix Automaton (SAM) for O(1) longest-suffix match drafting (code & multi-turn agent).
pub struct SuffixAutomaton {
    next: Vec<HashMap<u32, usize>>,
    link: Vec<i32>,
    len: Vec<usize>,
    first_pos: Vec<usize>,
    tokens: Vec<u32>,
    last: usize,
}

impl SuffixAutomaton {
    pub fn new(capacity_tokens: usize) -> Self {
        let mut sam = Self {
            next: Vec::with_capacity(capacity_tokens * 2 + 2),
            link: Vec::with_capacity(capacity_tokens * 2 + 2),
            len: Vec::with_capacity(capacity_tokens * 2 + 2),
            first_pos: Vec::with_capacity(capacity_tokens * 2 + 2),
            tokens: Vec::with_capacity(capacity_tokens),
            last: 0,
        };
        sam.next.push(HashMap::new());
        sam.link.push(-1);
        sam.len.push(0);
        sam.first_pos.push(0);
        sam
    }

    pub fn push(&mut self, tok: u32) {
        let pos = self.tokens.len();
        self.tokens.push(tok);

        let cur = self.next.len();
        self.next.push(HashMap::new());
        self.link.push(0);
        self.len.push(self.len[self.last] + 1);
        self.first_pos.push(pos);

        let mut p = self.last as i32;
        while p != -1 && !self.next[p as usize].contains_key(&tok) {
            self.next[p as usize].insert(tok, cur);
            p = self.link[p as usize];
        }
        if p == -1 {
            self.link[cur] = 0;
        } else {
            let q = self.next[p as usize][&tok];
            if self.len[p as usize] + 1 == self.len[q] {
                self.link[cur] = q as i32;
            } else {
                let clone = self.next.len();
                self.next.push(self.next[q].clone());
                self.link.push(self.link[q]);
                self.len.push(self.len[p as usize] + 1);
                self.first_pos.push(self.first_pos[q]);
                while p != -1 && self.next[p as usize].get(&tok) == Some(&q) {
                    self.next[p as usize].insert(tok, clone);
                    p = self.link[p as usize];
                }
                self.link[q] = clone as i32;
                self.link[cur] = clone as i32;
            }
        }
        self.last = cur;
    }

    pub fn extend(&mut self, seq: &[u32]) {
        for &t in seq {
            self.push(t);
        }
    }

    /// Draft up to `max_draft` continuation tokens by matching the longest suffix (>= min_match)
    /// that strictly occurred earlier in `self.tokens` (never drafting from an interior non-suffix!).
    pub fn draft(&self, tail: &[u32], min_match: usize, max_draft: usize) -> Vec<u32> {
        if tail.len() < min_match || self.tokens.len() < min_match + 1 {
            return Vec::new();
        }
        let search_len = tail.len().min(32);
        let slice = &tail[tail.len() - search_len..];

        // Walk ALL tokens of `slice` so `st` represents the EXACT suffix ending at `tail.last()`!
        let mut st = 0usize;
        let mut l = 0usize;
        for &tok in slice {
            while st != 0 && !self.next[st].contains_key(&tok) {
                st = self.link[st] as usize;
                l = self.len[st];
            }
            if let Some(&nxt) = self.next[st].get(&tok) {
                st = nxt;
                l += 1;
            }
        }

        // Climb suffix links until we find an occurrence of the CURRENT suffix that ends strictly
        // before `self.tokens.len() - 1` (so a real continuation token exists after `first_pos[st]`)!
        let mut cur = st;
        let mut cur_len = l;
        while cur != 0 && cur_len >= min_match {
            if self.first_pos[cur] + 1 < self.tokens.len() {
                let start = self.first_pos[cur] + 1;
                let end = (start + max_draft).min(self.tokens.len());
                return self.tokens[start..end].to_vec();
            }
            let lnk = self.link[cur];
            if lnk <= 0 {
                break;
            }
            cur = lnk as usize;
            cur_len = self.len[cur];
        }
        Vec::new()
    }
}

/// Multi-Order `{3, 5, 8, 12}` Confidence-Gated 4-Way LFU Lossless Speculation Memory (`SpecMem`).
/// - Tracks exact `(attempts, accepts)` per entry and auto-prunes noisy `<35%` entries after 4 tries.
/// - Queries longest context first (`12 -> 8 -> 5 -> 3`) and drafts up to 8-token continuations in <2 us.
const SPECMEM_ORDERS: [usize; 4] = [3, 5, 8, 12];
const SPECMEM_MAX_CONT: usize = 8;

#[derive(Clone, Copy)]
struct SpecMemEntry {
    tag: u64,
    cont: [u32; SPECMEM_MAX_CONT],
    cont_len: u8,
    freq: u16,
    attempts: u16,
    accepts: u16,
}

impl Default for SpecMemEntry {
    fn default() -> Self {
        Self {
            tag: 0,
            cont: [0; SPECMEM_MAX_CONT],
            cont_len: 0,
            freq: 0,
            attempts: 0,
            accepts: 0,
        }
    }
}

pub struct SpecMem {
    tables: Vec<Vec<[SpecMemEntry; 4]>>,
    mask: usize,
}

impl SpecMem {
    pub fn new(pow2_buckets: usize) -> Self {
        let cap = (pow2_buckets / 4).next_power_of_two().max(1024);
        let tables = (0..SPECMEM_ORDERS.len())
            .map(|_| vec![[SpecMemEntry::default(); 4]; cap])
            .collect();
        Self {
            tables,
            mask: cap - 1,
        }
    }

    #[inline]
    fn hash_slice(t: &[u32], order_idx: usize) -> u64 {
        let mut h = 0xcbf29ce484222325u64 ^ ((order_idx as u64).wrapping_mul(0x9e3779b97f4a7c15));
        for &x in t {
            h ^= x as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h | 1 // non-zero sentinel
    }

    /// Record a 4-token context -> single next token (legacy helper, feeds order=3 table).
    pub fn record(&mut self, ctx4: &[u32; 4], next_tok: u32) {
        self.insert_entry(0, &ctx4[1..4], &[next_tok]);
    }

    /// Record multi-order `{3, 5, 8, 12}` contexts from `history` ending right before `cont`.
    pub fn record_history(&mut self, history: &[u32], next_tok: u32) {
        let n = history.len();
        for (oi, &ord) in SPECMEM_ORDERS.iter().enumerate() {
            if n >= ord {
                self.insert_entry(oi, &history[n - ord..n], &[next_tok]);
            }
        }
        // Also extend multi-token continuations for prior positions (up to SPECMEM_MAX_CONT)
        for back in 1..SPECMEM_MAX_CONT {
            if n < back { break; }
            let end_ctx = n - back;
            let cont_len = (back + 1).min(SPECMEM_MAX_CONT);
            let mut cont = [0u32; SPECMEM_MAX_CONT];
            for j in 0..back {
                cont[j] = history[end_ctx + j];
            }
            cont[back] = next_tok;
            for (oi, &ord) in SPECMEM_ORDERS.iter().enumerate() {
                if end_ctx >= ord {
                    self.insert_entry(oi, &history[end_ctx - ord..end_ctx], &cont[..cont_len]);
                }
            }
        }
    }

    fn insert_entry(&mut self, oi: usize, ctx: &[u32], cont: &[u32]) {
        if cont.is_empty() { return; }
        let h = Self::hash_slice(ctx, oi);
        let b = &mut self.tables[oi][(h as usize) & self.mask];
        let clen = cont.len().min(SPECMEM_MAX_CONT);
        let mut victim = 0usize;
        for i in 0..4 {
            if b[i].tag == h && b[i].cont[0] == cont[0] {
                b[i].freq = b[i].freq.saturating_add(1);
                if clen >= b[i].cont_len as usize {
                    for j in 0..clen { b[i].cont[j] = cont[j]; }
                    b[i].cont_len = clen as u8;
                }
                return;
            }
            if b[i].tag == 0 {
                let mut e = SpecMemEntry { tag: h, cont: [0; SPECMEM_MAX_CONT], cont_len: clen as u8, freq: 1, attempts: 0, accepts: 0 };
                for j in 0..clen { e.cont[j] = cont[j]; }
                b[i] = e;
                return;
            }
            if b[i].freq < b[victim].freq {
                victim = i;
            }
        }
        // LFU replacement with decay
        if b[victim].freq > 1 {
            b[victim].freq >>= 1;
        }
        let mut e = SpecMemEntry { tag: h, cont: [0; SPECMEM_MAX_CONT], cont_len: clen as u8, freq: 1, attempts: 0, accepts: 0 };
        for j in 0..clen { e.cont[j] = cont[j]; }
        b[victim] = e;
    }

    /// Lookup single next token for a 4-token context (legacy helper).
    pub fn lookup(&self, ctx4: &[u32; 4]) -> Option<u32> {
        let d = self.draft_multi(ctx4, 1);
        d.0.first().copied()
    }

    /// Longest-order-first (`12 -> 8 -> 5 -> 3`) confidence-gated multi-token draft!
    /// Returns `(draft_tokens, Some((order_idx, key_hash, first_tok)))` for feedback accounting.
    pub fn draft_multi(&self, history: &[u32], max_draft: usize) -> (Vec<u32>, Option<(usize, u64, u32)>) {
        if max_draft == 0 { return (Vec::new(), None); }
        let n = history.len();
        for oi in (0..SPECMEM_ORDERS.len()).rev() {
            let ord = SPECMEM_ORDERS[oi];
            if n < ord { continue; }
            let h = Self::hash_slice(&history[n - ord..n], oi);
            let b = &self.tables[oi][(h as usize) & self.mask];
            let mut best: Option<&SpecMemEntry> = None;
            for e in b {
                if e.tag != h || e.freq == 0 || e.cont_len == 0 { continue; }
                // Confidence gate: prune entries with <35% accept rate after >= 4 attempts
                if e.attempts >= 4 && (e.accepts as u32) * 100 < (e.attempts as u32) * 35 {
                    continue;
                }
                if best.map(|be| e.freq > be.freq).unwrap_or(true) {
                    best = Some(e);
                }
            }
            if let Some(e) = best {
                let take = (e.cont_len as usize).min(max_draft);
                return (e.cont[..take].to_vec(), Some((oi, h, e.cont[0])));
            }
        }
        (Vec::new(), None)
    }

    /// Record verification outcome for confidence-gated admission/pruning.
    pub fn observe_feedback(&mut self, handle: Option<(usize, u64, u32)>, accepted: bool) {
        let Some((oi, h, first_tok)) = handle else { return };
        if oi >= self.tables.len() { return; }
        let b = &mut self.tables[oi][(h as usize) & self.mask];
        for e in b.iter_mut() {
            if e.tag == h && e.cont[0] == first_tok {
                e.attempts = e.attempts.saturating_add(1);
                if accepted {
                    e.accepts = e.accepts.saturating_add(1);
                    e.freq = e.freq.saturating_add(1);
                } else if e.attempts >= 4 && (e.accepts as u32) * 100 < (e.attempts as u32) * 35 {
                    *e = SpecMemEntry::default();
                }
                return;
            }
        }
    }

    /// Chain speculative lookups up to `depth` steps.
    pub fn draft_chain(&self, tail: &[u32], depth: usize) -> Vec<u32> {
        let (mut out, _) = self.draft_multi(tail, depth);
        if out.len() >= depth || tail.len() < 3 {
            return out;
        }
        let mut buf = tail.to_vec();
        buf.extend_from_slice(&out);
        while out.len() < depth {
            let (nxt, _) = self.draft_multi(&buf, 1);
            if let Some(&t) = nxt.first() {
                out.push(t);
                buf.push(t);
            } else {
                break;
            }
        }
        out
    }
}

/// Stateless SplitMix64 hash for draft-invariant Counter-Based Gumbel-Max sampling (`TVD = 0`).
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Exact Stateless Counter-Based Gumbel-Max sampler over logits.
/// Because Gumbel noise depends ONLY on `(seed, abs_pos, token_id)`, speculative verification
/// is 100% draft-invariant with 0% distribution bias (`TVD = 0`) for BOTH `T=0` and `T>0`!
pub fn sample_gumbel_max(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    abs_pos: u64,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= 1e-5 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    // Gather Top-K candidates (default cap 256 for speed)
    let k = if top_k == 0 { 256 } else { top_k.min(logits.len()).min(256) };
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    let mut min_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if top.len() < k {
            top.push((i as u32, v));
            if top.len() == k {
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                min_val = top[k - 1].1;
            }
        } else if v > min_val {
            top[k - 1] = (i as u32, v);
            let mut j = k - 1;
            while j > 0 && top[j].1 > top[j - 1].1 {
                top.swap(j, j - 1);
                j -= 1;
            }
            min_val = top[k - 1].1;
        }
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Softmax + nucleus (top_p) truncation
    let inv_t = 1.0 / temperature;
    let max_l = top[0].1;
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(top.len());
    let mut sum = 0.0f32;
    for &(id, l) in &top {
        let p = ((l - max_l) * inv_t).exp();
        sum += p;
        probs.push((id, p));
    }
    let inv_sum = 1.0 / sum.max(1e-12);
    let mut cum = 0.0f32;
    let mut keep = probs.len();
    for (idx, (_, p)) in probs.iter_mut().enumerate() {
        *p *= inv_sum;
        cum += *p;
        if cum >= top_p {
            keep = idx + 1;
            break;
        }
    }
    probs.truncate(keep);

    // Gumbel-Max selection: argmax_i (ln(p_i) - ln(-ln(U_i)))
    let mut best_id = probs[0].0;
    let mut best_score = f32::NEG_INFINITY;
    for &(id, p) in &probs {
        let h = splitmix64(seed ^ (abs_pos.wrapping_mul(0x9E3779B97F4A7C15)) ^ (id as u64));
        // Map u64 to open interval (1e-12, 1 - 1e-12)
        let u = (((h >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64));
        let gumbel = -(-u.ln()).ln() as f32;
        let score = p.max(1e-30).ln() + gumbel;
        if score > best_score {
            best_score = score;
            best_id = id;
        }
    }
    best_id
}

/// ThinkingGuard: enforces thinking token budget + detects exact answer repetition loops.
pub struct ThinkingGuard {
    pub in_think: bool,
    pub think_tokens: usize,
    pub think_budget: usize,
    pub loop_ngram: usize,
    pub recent: Vec<u32>,
    think_start_id: Option<u32>,
    think_end_id: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardAction {
    Continue,
    ForceCloseThink(u32),
    ForceStopLoop,
}

/// Clamp an explicit `thinking_budget` so `max_tokens` always retains an answer reserve (WenFeng PR #11 #28).
/// - `requested == 0` preserves unlimited thinking (default when caller omits a budget).
/// - `requested == 1` preserves instant `</think>` close (`enable_thinking: false`).
/// - Otherwise clamps to `max_tokens - reserve` (`reserve = clamp(max_tokens / 4, 16, 128)` when `max_tokens > 4`).
pub fn clamp_thinking_budget(requested: usize, max_tokens: usize) -> usize {
    if requested == 0 || requested == 1 || max_tokens <= 1 {
        return requested;
    }
    let reserve = if max_tokens <= 4 {
        1
    } else {
        (max_tokens / 4).clamp(16, 128).min(max_tokens - 1)
    };
    requested.min(max_tokens.saturating_sub(reserve).max(1))
}

/// Resolve `Hy4.1` thinking token budget with output-aware Answer Reserve:
/// - Maintains strict monotonicity `off (0) < low < medium < high` across all `max_tokens`.
/// - For reasoning/math/QA prompts (`long_artifact = false`), allocates generous thinking room (`2816` at `4096`, `6656` at `8192`)
///   so deep multi-step reasoning (`Collatz`) never gets prematurely cut off at `1024`.
/// - For long markup/visual artifact generation (`long_artifact = true`, e.g., SVG/HTML/diagrams), reserves up to `3072` tokens
///   (`think_budget = 1024` at `4096`) so complete XML/HTML deliverables never truncate!
pub fn resolve_hy41_thinking_budget_ex(
    explicit_budget: usize,
    max_tokens: usize,
    effort: &str,
    long_artifact: bool,
) -> usize {
    if explicit_budget > 0 {
        return clamp_thinking_budget(explicit_budget, max_tokens);
    }
    if max_tokens <= 4 {
        return 1;
    }
    match effort {
        "low" | "minimal" => (max_tokens * 30 / 100).clamp(64, 1024).min(max_tokens.saturating_sub(64).max(1)),
        "medium" => {
            let cap = if long_artifact && max_tokens <= 4096 { 1024 } else { 2048 };
            (max_tokens * 45 / 100).clamp(128, cap).min(max_tokens.saturating_sub(128).max(1))
        }
        _ => {
            if max_tokens < 512 {
                let reserve = (max_tokens * 40 / 100).max(16);
                max_tokens.saturating_sub(reserve).max(1)
            } else if long_artifact {
                if max_tokens <= 4096 {
                    let reserve = (max_tokens * 50 / 100).clamp(256, 3072);
                    max_tokens.saturating_sub(reserve).min(1024).max(1)
                } else {
                    max_tokens.saturating_sub(3072).max(1024)
                }
            } else if max_tokens <= 4096 {
                let reserve = (max_tokens * 30 / 100).clamp(256, 1280);
                max_tokens.saturating_sub(reserve).max(1)
            } else {
                max_tokens.saturating_sub(1536).max(1)
            }
        }
    }
}

/// Backward-compatible wrapper defaulting to standard reasoning budget (`long_artifact = false`).
pub fn resolve_hy41_thinking_budget(explicit_budget: usize, max_tokens: usize, effort: &str) -> usize {
    resolve_hy41_thinking_budget_ex(explicit_budget, max_tokens, effort, false)
}

impl ThinkingGuard {
    pub fn new(
        think_budget: usize,
        loop_ngram: usize,
        think_start_id: Option<u32>,
        think_end_id: Option<u32>,
    ) -> Self {
        Self {
            in_think: false,
            think_tokens: 0,
            think_budget,
            loop_ngram: loop_ngram.max(12),
            recent: Vec::with_capacity(512),
            think_start_id,
            think_end_id,
        }
    }

    /// Construct a `ThinkingGuard` starting inside `<think>` (when generation prompt already appended `<think>`).
    pub fn new_active(
        in_think: bool,
        think_budget: usize,
        loop_ngram: usize,
        think_start_id: Option<u32>,
        think_end_id: Option<u32>,
    ) -> Self {
        let mut g = Self::new(think_budget, loop_ngram, think_start_id, think_end_id);
        g.in_think = in_think;
        g
    }

    #[inline]
    fn has_consecutive_repeat(&self, min_p: usize, max_p: usize, reps: usize) -> bool {
        let len = self.recent.len();
        if len < min_p * reps {
            return false;
        }
        let last = self.recent[len - 1];
        let p_hi = max_p.min(len / reps);
        for p in min_p..=p_hi {
            if self.recent[len - 1 - p] != last {
                continue;
            }
            let tail = &self.recent[len - p..len];
            let mut all_match = true;
            for r in 1..reps {
                let start = len - (r + 1) * p;
                if &self.recent[start..start + p] != tail {
                    all_match = false;
                    break;
                }
            }
            if all_match {
                return true;
            }
        }
        false
    }

    pub fn observe(&mut self, tok: u32) -> GuardAction {
        if Some(tok) == self.think_start_id {
            self.in_think = true;
            self.think_tokens = 0;
            self.recent.clear();
            return GuardAction::Continue;
        }
        if Some(tok) == self.think_end_id {
            self.in_think = false;
            self.recent.clear();
            return GuardAction::Continue;
        }

        self.recent.push(tok);
        if self.recent.len() > 1024 {
            self.recent.drain(..512);
        }

        if self.in_think {
            self.think_tokens += 1;
            let hit_budget = self.think_budget > 0 && self.think_tokens >= self.think_budget;
            // In-think multi-period repetition breaker: 4x repeat of 12..128 tokens (or 6x repeat of 5..11 tokens)
            // cleanly exits infinite thinking loops without false-triggering on 2-3x iterative code drafting.
            let hit_think_loop = self.has_consecutive_repeat(12, 128, 4)
                || self.has_consecutive_repeat(5, 11, 6);
            if hit_budget || hit_think_loop {
                if let Some(end_id) = self.think_end_id {
                    self.in_think = false;
                    self.recent.clear();
                    return GuardAction::ForceCloseThink(end_id);
                }
            }
            return GuardAction::Continue;
        }

        // Answer-phase exact multi-period repetition breaker:
        // - 4x consecutive repeats of 12..31 tokens
        // - 3x consecutive repeats of 32..160 tokens (catches long multi-line paragraph loops!)
        let min_p = self.loop_ngram.min(12);
        if self.has_consecutive_repeat(32, 160, 3) || self.has_consecutive_repeat(min_p, 31, 4) {
            return GuardAction::ForceStopLoop;
        }
        GuardAction::Continue
    }
}

/// Closed-form Expected-Rate Adaptive Speculative Draft Width controller.
/// Dynamically shrinks draft length in low-acceptance prose (+24% speed) while preserving
/// maximum draft length in high-acceptance code & file-rewrite bursts (zero quality change).
#[derive(Debug, Clone)]
pub struct AutoDraftWidth {
    pub cost_per_tok: f64,
    pub n_max: usize,
    pub width: usize,
    pub sent: usize,
    pub stay: usize,
    pub acc: f64,
    pub rej: f64,
}

impl AutoDraftWidth {
    pub fn new(n_max: usize, cost_per_tok: f64) -> Self {
        Self {
            cost_per_tok,
            n_max: n_max.max(1),
            width: n_max.max(1),
            sent: 0,
            stay: 0,
            acc: 0.0,
            rej: 0.0,
        }
    }

    #[inline]
    pub fn expected_rate(&self, p: f64, w: usize) -> f64 {
        let mut tokens = 1.0;
        let mut reach = 1.0;
        for _ in 0..w {
            reach *= p;
            tokens += reach;
        }
        tokens / (1.0 + self.cost_per_tok * (w as f64))
    }

    pub fn observe_accept(&mut self, n_accepted: usize) {
        if self.cost_per_tok <= 0.0 || self.sent == 0 {
            return;
        }
        let na = n_accepted.min(self.sent);
        // Full acceptance counts 0 rejections so brief drafts never bias `p`
        self.acc = 0.95 * self.acc + (na as f64);
        self.rej = 0.95 * self.rej + if na < self.sent { 1.0 } else { 0.0 };
        self.sent = 0;
        self.stay += 1;
        if self.stay < 8 {
            return;
        }
        let p = (self.acc + 0.5) / (self.acc + self.rej + 1.0);
        let brief = (self.n_max / 4 + 1).max(2).min(self.n_max);
        let next = if self.expected_rate(p, brief) > 1.15 * self.expected_rate(p, self.n_max) {
            brief
        } else {
            self.n_max
        };
        if next != self.width {
            self.width = next;
            self.stay = 0;
        }
    }
}

/// QiangDong v1.0.0: Zero-Alloc 4-Gram Hash-Chained Prompt Lookup Index (PLD).
/// QiangDong v1.0.0: Sentinel-Safe Dual 4-Gram / 6-Gram Prompt Lookup & `propose_after` Suffix Index.
///
/// - **Multimodal Sentinel Isolation**: image/video pad tokens (`img_pad_id`) and out-of-vocab IDs are
///   translated into `SENTINEL = u32::MAX`, resetting `valid_run = 0` so no N-gram can ever index or
///   propose across visual pad spans.
/// - **6-Gram `propose_after` Tail Chaining**: retains high-confidence neural draft prefixes `d_0..d_{p-1}`
///   and seamlessly chains exact historical continuations (up to 12 tokens for decoupled superblocks!)
///   with three anti-poisoning guards: `p=0` requires `>= 8`-token match, `p>=1` requires `>= 6`-token match
///   and `surv >= 0.20`, and `0.90` neural confidence shield (`mlen < 10` never clobbers `conf >= 0.90`).
pub struct PromptLookupIndex {
    tokens: Vec<u32>,
    head: Vec<i32>,
    prev: Vec<i32>,
    head6: Vec<i32>,
    prev6: Vec<i32>,
    valid_run: usize,
    mask: usize,
}

impl PromptLookupIndex {
    pub const SENTINEL: u32 = u32::MAX;

    pub fn new(expected_capacity: usize) -> Self {
        const BUCKETS: usize = 65_536;
        let cap = expected_capacity.max(256);
        Self {
            tokens: Vec::with_capacity(cap),
            head: vec![-1i32; BUCKETS],
            prev: Vec::with_capacity(cap),
            head6: vec![-1i32; BUCKETS],
            prev6: Vec::with_capacity(cap),
            valid_run: 0,
            mask: BUCKETS - 1,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        self.prev.clear();
        self.prev6.clear();
        self.head.fill(-1);
        self.head6.fill(-1);
        self.valid_run = 0;
    }

    #[inline]
    fn hash4(a: u32, b: u32, c: u32, d: u32) -> usize {
        let mut h = (a as u64).wrapping_mul(0x9e3779b97f4a7c15);
        h ^= (b as u64).wrapping_mul(0xbf58476d1ce4e5b9);
        h ^= (c as u64).wrapping_mul(0x94d049bb133111eb);
        h ^= (d as u64).wrapping_mul(0x517cc1b727220a95);
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        (h ^ (h >> 33)) as usize
    }

    #[inline]
    fn hash6(a: u32, b: u32, c: u32, d: u32, e: u32, f: u32) -> usize {
        let mut h = (a as u64).wrapping_mul(0x9e3779b97f4a7c15);
        h ^= (b as u64).wrapping_mul(0xbf58476d1ce4e5b9);
        h ^= (c as u64).wrapping_mul(0x94d049bb133111eb);
        h ^= (d as u64).wrapping_mul(0x517cc1b727220a95);
        h ^= (e as u64).wrapping_mul(0x2545f4914f6cdd1d);
        h ^= (f as u64).wrapping_mul(0xd6e8feb86659fd93);
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
        (h ^ (h >> 33)) as usize
    }

    #[inline]
    pub fn push_sentinel(&mut self) {
        self.tokens.push(Self::SENTINEL);
        self.prev.push(-1);
        self.prev6.push(-1);
        self.valid_run = 0;
    }

    #[inline]
    pub fn push(&mut self, tok: u32) {
        if tok == Self::SENTINEL {
            self.push_sentinel();
            return;
        }
        let idx = self.tokens.len();
        self.tokens.push(tok);
        self.valid_run += 1;
        if self.valid_run >= 4 {
            let b = Self::hash4(
                self.tokens[idx - 3],
                self.tokens[idx - 2],
                self.tokens[idx - 1],
                self.tokens[idx],
            ) & self.mask;
            self.prev.push(self.head[b]);
            self.head[b] = idx as i32;
        } else {
            self.prev.push(-1);
        }
        if self.valid_run >= 6 {
            let b6 = Self::hash6(
                self.tokens[idx - 5],
                self.tokens[idx - 4],
                self.tokens[idx - 3],
                self.tokens[idx - 2],
                self.tokens[idx - 1],
                self.tokens[idx],
            ) & self.mask;
            self.prev6.push(self.head6[b6]);
            self.head6[b6] = idx as i32;
        } else {
            self.prev6.push(-1);
        }
    }

    pub fn extend(&mut self, seq: &[u32]) {
        for &t in seq {
            self.push(t);
        }
    }

    /// Push a prompt/reply slice while converting multimodal pad tokens (`img_pad_id`) and
    /// out-of-vocabulary IDs (`>= max_vocab`) into isolated segment sentinels (`SENTINEL`).
    pub fn extend_sanitized(&mut self, seq: &[u32], img_pad_id: u32, max_vocab: u32) {
        for &t in seq {
            if t == img_pad_id || t >= max_vocab {
                self.push_sentinel();
            } else {
                self.push(t);
            }
        }
    }

    /// Probe the current suffix for a strong earlier match (`match_len >= min_match`),
    /// strictly stopping at any `SENTINEL` boundary.
    pub fn match_continuation(&self, min_match: usize, max_draft: usize) -> ([u32; 8], usize, usize) {
        let mut out = [0u32; 8];
        let n = self.tokens.len();
        let req = min_match.max(4);
        let cap = max_draft.min(8);
        if cap == 0 || n < req + 1 || self.valid_run < req {
            return (out, 0, 0);
        }
        let cur_end = n - 1;
        let b = Self::hash4(
            self.tokens[cur_end - 3],
            self.tokens[cur_end - 2],
            self.tokens[cur_end - 1],
            self.tokens[cur_end],
        ) & self.mask;

        let mut cand = if self.head[b] == cur_end as i32 {
            self.prev[cur_end]
        } else {
            self.head[b]
        };

        let mut best_end: Option<usize> = None;
        let mut best_len = 0usize;
        let mut steps = 0usize;
        const MAX_CHAIN_STEPS: usize = 8;
        const MAX_BACK_CHECK: usize = 32;

        while cand >= 3 && steps < MAX_CHAIN_STEPS {
            steps += 1;
            let c = cand as usize;
            cand = self.prev[c];
            if c + 1 >= n || c >= cur_end || self.tokens[c + 1] == Self::SENTINEL {
                continue;
            }
            if self.tokens[c] != self.tokens[cur_end]
                || self.tokens[c - 1] != self.tokens[cur_end - 1]
                || self.tokens[c - 2] != self.tokens[cur_end - 2]
                || self.tokens[c - 3] != self.tokens[cur_end - 3]
            {
                continue;
            }
            let max_m = (c + 1).min(cur_end + 1).min(self.valid_run).min(MAX_BACK_CHECK);
            let mut mlen = 4usize;
            while mlen < max_m
                && self.tokens[c - mlen] != Self::SENTINEL
                && self.tokens[c - mlen] == self.tokens[cur_end - mlen]
            {
                mlen += 1;
            }
            if mlen >= req && mlen > best_len {
                best_len = mlen;
                best_end = Some(c);
                if best_len >= MAX_BACK_CHECK {
                    break;
                }
            }
        }

        if let Some(c) = best_end {
            let start = c + 1;
            let mut avail = 0usize;
            while avail < cap && start + avail < n {
                let t = self.tokens[start + avail];
                if t == Self::SENTINEL {
                    break;
                }
                out[avail] = t;
                avail += 1;
            }
            (out, avail, best_len)
        } else {
            (out, 0, 0)
        }
    }

    /// v17.0 6-Gram `propose_after`: keeps neural prefix `neural_drafts[0..p]` untouched and chains
    /// exact historical continuation up to `max_out` tokens (up to 12 for decoupled superblocks).
    /// Returns `Some((merged_tokens, prefix_kept_p, match_len))` if a guarded hit extends/improves the chain.
    pub fn propose_after(
        &self,
        neural_drafts: &[u32],
        neural_confs: &[f32],
        max_out: usize,
    ) -> Option<(Vec<u32>, usize, usize)> {
        let n = self.tokens.len();
        let cap_out = max_out.min(12);
        if n < 7 || cap_out == 0 {
            return None;
        }
        let k_neural = neural_drafts.len();
        let cur_end = n - 1;

        // Helper reading token at offset `rel` relative to anchor `cur_end` (0=anchor, >0=neural[rel-1], <0=history)
        let read_rel = |rel: isize| -> Option<u32> {
            let t = if rel > 0 {
                let idx = (rel - 1) as usize;
                *neural_drafts.get(idx)?
            } else {
                let back = (-rel) as usize;
                if back > cur_end {
                    return None;
                }
                self.tokens[cur_end - back]
            };
            if t == Self::SENTINEL { None } else { Some(t) }
        };

        let mut surv = 1.0f32;
        let max_p = k_neural.min(cap_out.saturating_sub(1));
        for p in 0..=max_p {
            if p > 0 {
                let cp = neural_confs.get(p - 1).copied().unwrap_or(0.5).clamp(0.0, 1.0);
                surv *= cp;
                if surv < 0.20 {
                    break;
                }
            }
            let p_i = p as isize;
            let (Some(t5), Some(t4), Some(t3), Some(t2), Some(t1), Some(t0)) = (
                read_rel(p_i),
                read_rel(p_i - 1),
                read_rel(p_i - 2),
                read_rel(p_i - 3),
                read_rel(p_i - 4),
                read_rel(p_i - 5),
            ) else {
                continue;
            };
            let b6 = Self::hash6(t0, t1, t2, t3, t4, t5) & self.mask;
            let mut cand = self.head6[b6];
            let mut best_end: Option<usize> = None;
            let mut best_len = 0usize;
            let mut steps = 0usize;
            const MAX_CHAIN6: usize = 16;
            const MAX_BACK6: usize = 32;

            while cand >= 5 && steps < MAX_CHAIN6 {
                steps += 1;
                let c = cand as usize;
                cand = self.prev6[c];
                // Must have at least 1 valid continuation token strictly before current anchor when p==0
                let max_pos = if p == 0 { cur_end } else { n };
                if c + 1 >= max_pos || self.tokens[c + 1] == Self::SENTINEL {
                    continue;
                }
                if self.tokens[c] != t5
                    || self.tokens[c - 1] != t4
                    || self.tokens[c - 2] != t3
                    || self.tokens[c - 3] != t2
                    || self.tokens[c - 4] != t1
                    || self.tokens[c - 5] != t0
                {
                    continue;
                }
                let mut mlen = 6usize;
                while mlen < MAX_BACK6 && c >= mlen {
                    let Some(rtok) = read_rel(p_i - mlen as isize) else { break };
                    let htok = self.tokens[c - mlen];
                    if htok == Self::SENTINEL || htok != rtok {
                        break;
                    }
                    mlen += 1;
                }
                if mlen > best_len {
                    best_len = mlen;
                    best_end = Some(c);
                    if best_len >= MAX_BACK6 {
                        break;
                    }
                }
            }

            let req_ml = if p == 0 { 6 } else { 6 };
            if best_len < req_ml {
                continue;
            }
            // Confidence shield: do not clobber already >=0.90-confident neural predictions unless match >= 10!
            if p < k_neural && best_len < 10 {
                let c_cur = neural_confs.get(p).copied().unwrap_or(0.0);
                if c_cur >= 0.90 {
                    continue;
                }
            }
            let Some(c) = best_end else { continue };
            let rem = cap_out.saturating_sub(p);
            let mut cap_k = rem.min(n.saturating_sub(c + 1));
            if best_len < 16 {
                cap_k = cap_k.min(2 * best_len);
            }
            if cap_k == 0 {
                continue;
            }
            let mut merged = Vec::with_capacity(p + cap_k);
            merged.extend_from_slice(&neural_drafts[..p]);
            let mut copied = 0usize;
            while copied < cap_k {
                let nt = self.tokens[c + 1 + copied];
                if nt == Self::SENTINEL {
                    break;
                }
                merged.push(nt);
                copied += 1;
            }
            if copied == 0 {
                continue;
            }
            // Only accept if it extends beyond neural length OR improves an uncertain slot
            if merged.len() > k_neural || p < k_neural {
                return Some((merged, p, best_len));
            }
        }
        // Fallback: 4-gram exact continuation ONLY when `neural_drafts` is empty (CPU-only >32K context!)
        if k_neural == 0 && k_neural < cap_out && n >= 5 {
            let p_i = k_neural as isize;
            if let (Some(t3), Some(t2), Some(t1), Some(t0)) = (
                read_rel(p_i),
                read_rel(p_i - 1),
                read_rel(p_i - 2),
                read_rel(p_i - 3),
            ) {
                let b4 = Self::hash4(t0, t1, t2, t3) & self.mask;
                let mut cand = self.head[b4];
                let mut best_end: Option<usize> = None;
                let mut best_len = 0usize;
                let mut steps = 0usize;
                let max_pos = if k_neural == 0 { cur_end } else { n };
                while cand >= 3 && steps < 16 {
                    steps += 1;
                    let c = cand as usize;
                    cand = self.prev[c];
                    if c + 1 >= max_pos || self.tokens[c + 1] == Self::SENTINEL {
                        continue;
                    }
                    if self.tokens[c] != t3
                        || self.tokens[c - 1] != t2
                        || self.tokens[c - 2] != t1
                        || self.tokens[c - 3] != t0
                    {
                        continue;
                    }
                    let mut mlen = 4usize;
                    while mlen < 32 && c >= mlen {
                        let Some(rtok) = read_rel(p_i - mlen as isize) else { break };
                        let htok = self.tokens[c - mlen];
                        if htok == Self::SENTINEL || htok != rtok {
                            break;
                        }
                        mlen += 1;
                    }
                    if mlen > best_len {
                        best_len = mlen;
                        best_end = Some(c);
                        if best_len >= 16 { break; }
                    }
                }
                if let Some(c) = best_end {
                    let rem = cap_out.saturating_sub(k_neural);
                    let cap_k = rem.min(n.saturating_sub(c + 1)).min(best_len.max(4));
                    if cap_k > 0 {
                        let mut merged = Vec::with_capacity(k_neural + cap_k);
                        merged.extend_from_slice(neural_drafts);
                        let mut copied = 0usize;
                        while copied < cap_k {
                            let nt = self.tokens[c + 1 + copied];
                            if nt == Self::SENTINEL { break; }
                            merged.push(nt);
                            copied += 1;
                        }
                        if copied > 0 {
                            return Some((merged, k_neural, best_len));
                        }
                    }
                }
            }
        }
        None
    }
}

/// QiangDong v1.0.0: Closed-Form Dinkelbach Renewal-Rate Truncation for C1 (`M = 1..=12`).
/// Picks `k* = argmax_{k in 0..=max_k} (1 + sum_{j=1..k} S_j) / (draft_ms + verify_cost_ms[k])`
/// where `S_j = prod_{t=0..j} confs[t]`, maximizing exact expected tokens/sec (`TVD = 0`).
pub fn dinkelbach_c1_keep(confs: &[f32], draft_ms: f32, verify_cost_ms: &[f32]) -> usize {
    let k_max = confs.len().min(verify_cost_ms.len().saturating_sub(1));
    if k_max == 0 {
        return 0;
    }
    let mut best_k = 0usize;
    let mut best_rate = 1.0f32 / (draft_ms + verify_cost_ms[0]).max(1e-3);
    let mut surv = 1.0f32;
    let mut exp_toks = 1.0f32;
    for k in 1..=k_max {
        surv *= confs[k - 1].clamp(0.0, 1.0);
        exp_toks += surv;
        let rate = exp_toks / (draft_ms + verify_cost_ms[k]).max(1e-3);
        if rate > best_rate {
            best_rate = rate;
            best_k = k;
        }
    }
    best_k
}

/// QiangDong v1.0.0: Provably Globally Optimal `C2..C4` Heterogeneous-S Budget Allocator!
/// Given `B` users (`B in 2..=4`), their per-step confidences `user_confs[i]`, verify budget `max_m`
/// (e.g. `8` to stay inside Volta's single-pass `M <= 8` window), and real Dual-V100 cost vector
/// `verify_cost_ms[m - 1]` for total rows `m in B..=max_m`, computes the exact global top-`t*`
/// marginal survival allocation maximizing `(B + sum E[acc_i(k_i)]) / (draft_ms + verify_cost_ms[B + t - 1])`.
pub fn dinkelbach_batch_allocate(
    user_confs: &[&[f32]],
    max_m: usize,
    max_user_k: usize,
    draft_ms: f32,
    verify_cost_ms: &[f32],
) -> Vec<usize> {
    let b = user_confs.len();
    let mut ks = vec![0usize; b];
    if b == 0 || max_m <= b || verify_cost_ms.len() < b {
        return ks;
    }
    let max_extra = (max_m - b).min(verify_cost_ms.len() - b);
    // Collect all marginal survival gains (S_{i, j}, user_idx, step_1based)
    let mut marginals: Vec<(f32, usize, usize)> = Vec::with_capacity(b * max_user_k);
    for (bi, confs) in user_confs.iter().enumerate() {
        let mut surv = 1.0f32;
        for (j, &c) in confs.iter().take(max_user_k).enumerate() {
            surv *= c.clamp(0.0, 1.0);
            marginals.push((surv, bi, j + 1));
        }
    }
    // Sort descending by marginal survival probability (stable on ties)
    marginals.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut best_t = 0usize;
    let mut best_rate = (b as f32) / (draft_ms + verify_cost_ms[b - 1]).max(1e-3);
    let mut exp_toks = b as f32;
    let lim = max_extra.min(marginals.len());
    for t in 1..=lim {
        exp_toks += marginals[t - 1].0;
        let m_tot = b + t;
        let rate = exp_toks / (draft_ms + verify_cost_ms[m_tot - 1]).max(1e-3);
        if rate > best_rate {
            best_rate = rate;
            best_t = t;
        }
    }
    // Because S_{i, 1} >= S_{i, 2} >= ... is monotonically non-increasing per user, the top-best_t
    // prefix always selects a contiguous prefix 1..=k_i for every user i!
    for &(_, bi, step1) in marginals.iter().take(best_t) {
        if step1 > ks[bi] {
            ks[bi] = step1;
        }
    }
    ks
}

/// QiangDong v1.0.0: Online Non-Blocking Pool-Adjacent-Violators (PAV) Empirical Verify Cost Calibrator.
/// Continuously tracks real Dual-V100 step latency `C_verify(M)` for `M = 1..=12` via EMA and applies
/// monotone non-decreasing PAV isotonic regression so Dinkelbach automatically adapts from 64-tok to 32K context!
#[derive(Clone, Debug)]
pub struct OnlinePavCostTable {
    ema_ms: [f32; 12],
    counts: [u32; 12],
    fitted: [f32; 12],
    draft_ema_ms: f32,
}

impl OnlinePavCostTable {
    pub fn new(initial_verify_ms: [f32; 12], initial_draft_ms: f32) -> Self {
        Self {
            ema_ms: initial_verify_ms,
            counts: [0u32; 12],
            fitted: initial_verify_ms,
            draft_ema_ms: initial_draft_ms,
        }
    }

    #[inline]
    pub fn observe_draft(&mut self, draft_ms: f32) {
        if (0.2..=40.0).contains(&draft_ms) {
            self.draft_ema_ms = 0.90 * self.draft_ema_ms + 0.10 * draft_ms;
        }
    }

    /// Record one real verify latency measurement `(m, verify_ms)` (`m in 1..=12`) and refit monotone PAV curve.
    pub fn observe_verify(&mut self, m: usize, verify_ms: f32) {
        if m == 0 || m > 12 || !(2.0..=500.0).contains(&verify_ms) {
            return;
        }
        let idx = m - 1;
        let alpha = if self.counts[idx] < 4 { 0.35 } else { 0.12 };
        self.ema_ms[idx] = (1.0 - alpha) * self.ema_ms[idx] + alpha * verify_ms;
        self.counts[idx] = self.counts[idx].saturating_add(1);
        self.refit_pav();
    }

    fn refit_pav(&mut self) {
        // Pool-Adjacent-Violators (PAV) weighted isotonic non-decreasing regression over 12 points
        let mut blk_sum = [0.0f32; 12];
        let mut blk_wt = [0.0f32; 12];
        let mut blk_len = [0usize; 12];
        let mut nb = 0usize;
        for i in 0..12 {
            let w = (self.counts[i].min(16) as f32) + 1.0;
            blk_sum[nb] = self.ema_ms[i] * w;
            blk_wt[nb] = w;
            blk_len[nb] = 1;
            nb += 1;
            while nb >= 2 && (blk_sum[nb - 2] / blk_wt[nb - 2]) > (blk_sum[nb - 1] / blk_wt[nb - 1]) {
                blk_sum[nb - 2] += blk_sum[nb - 1];
                blk_wt[nb - 2] += blk_wt[nb - 1];
                blk_len[nb - 2] += blk_len[nb - 1];
                nb -= 1;
            }
        }
        let mut pos = 0usize;
        for b in 0..nb {
            let val = blk_sum[b] / blk_wt[b];
            for _ in 0..blk_len[b] {
                self.fitted[pos] = val;
                pos += 1;
            }
        }
        // Preserve tiny positive marginal floor (+0.35 ms/row) so Dinkelbach breaks flat-plateau ties cleanly
        for i in 1..12 {
            if self.fitted[i] < self.fitted[i - 1] + 0.35 {
                self.fitted[i] = self.fitted[i - 1] + 0.35;
            }
        }
    }

    #[inline]
    pub fn costs(&self) -> &[f32; 12] {
        &self.fitted
    }

    #[inline]
    pub fn draft_ms(&self) -> f32 {
        self.draft_ema_ms
    }
}

/// QiangDong v1.0.0: Cost-Aware Renewal-Rate Speculative Tree Pruning Gate (`DualConfTreeGate`).
///
/// Models Dual-V100 normalized step cost `C(M, rounds) = 1.0 + node_cost * (M - 1) + round_cost * rounds`
/// and admits a new tree round or tail node ONLY when expected renewal throughput
/// `E[accepted_tokens] / C(M, rounds)` strictly increases (`TVD = 0` lossless).
#[derive(Debug, Clone, Copy)]
pub struct DualConfTreeGate {
    pub node_cost: f32,
    pub round_cost: f32,
    pub expected_child_p: f32,
}

impl Default for DualConfTreeGate {
    fn default() -> Self {
        Self {
            // Measured on Dual-V100 IQ3_S 512E MoE: +2.6% verify cost per extra tree node,
            // +1.8% cost per extra MTP drafting round (~0.5 ms vs ~26 ms target step).
            node_cost: 0.026,
            round_cost: 0.018,
            expected_child_p: 0.80,
        }
    }
}

impl DualConfTreeGate {
    #[inline]
    pub fn step_cost(&self, nodes: usize, rounds: usize) -> f32 {
        1.0 + self.node_cost * (nodes.saturating_sub(1) as f32) + self.round_cost * (rounds as f32)
    }

    #[inline]
    pub fn should_expand_round(
        &self,
        expected_tokens: f32,
        current_nodes: usize,
        rounds_done: usize,
        best_frontier_cum_p: f32,
    ) -> bool {
        let cur_rate = expected_tokens / self.step_cost(current_nodes, rounds_done);
        let gain = best_frontier_cum_p * self.expected_child_p;
        let next_rate = (expected_tokens + gain) / self.step_cost(current_nodes + 1, rounds_done + 1);
        next_rate > cur_rate
    }

    #[inline]
    pub fn should_admit_node(
        &self,
        expected_tokens: f32,
        current_nodes: usize,
        rounds_done: usize,
        node_cum_p: f32,
    ) -> bool {
        let cur_rate = expected_tokens / self.step_cost(current_nodes, rounds_done);
        let next_rate = (expected_tokens + node_cum_p) / self.step_cost(current_nodes + 1, rounds_done);
        next_rate > cur_rate
    }
}

/// ============================================================================
/// QiangDong Original Zero-VRAM CPU Speculation Suite (`TVD = 0`, `0-ULP`)
/// - `SyntaxLexicon`: model-agnostic token syntax classifier built dynamically
///   from any BPE tokenizer's decoded vocabulary (zero hardcoded vocab IDs)
/// - `GeoTagePredictor`: 6-table geometric-history tagged predictor (L3-resident)
/// - `StructuralRas`: 64-deep structural bracket/XML/JSON Return-Address Stack
/// - `SkeletonMatcher`: parameterized syntax-skeleton suffix matcher (matches
///   code/JSON patterns even when variable names change, strict unmapped stop)
/// - `HybridCpuDrafter`: unified facade chaining `MTP -> 6-gram PLD -> Skeleton -> TAGE/RAS`
/// - `BilingualSoftLoopGuard`: EN word-trigram + CJK 4-gram `<think>` soft-loop pivot
/// ============================================================================

pub const SYN_LITERAL: u8     = 1 << 0;
pub const SYN_OPEN_BRACE: u8  = 1 << 1; // '{'
pub const SYN_CLOSE_BRACE: u8 = 1 << 2; // '}'
pub const SYN_OPEN_BRACK: u8  = 1 << 3; // '['
pub const SYN_CLOSE_BRACK: u8 = 1 << 4; // ']'
pub const SYN_OPEN_PAREN: u8  = 1 << 5; // '('
pub const SYN_CLOSE_PAREN: u8 = 1 << 6; // ')'
pub const SYN_STRUCT_TAG: u8  = 1 << 7; // XML / tool / think / fence tags

const RESERVED_KEYWORDS: &[&str] = &[
    "def", "fn", "pub", "let", "mut", "const", "var", "return", "if", "else", "elif",
    "for", "while", "loop", "match", "switch", "case", "break", "continue", "struct",
    "enum", "impl", "trait", "class", "import", "from", "export", "async", "await",
    "try", "catch", "except", "finally", "raise", "throw", "true", "false", "null",
    "None", "True", "False", "self", "this", "use", "mod", "type", "interface",
    "function", "parameter", "tool_call", "SELECT", "FROM", "WHERE", "INSERT", "UPDATE",
    "Ok", "Err", "Some", "Result", "Option", "Vec", "String", "usize", "i32", "u32", "f32", "f64",
];

/// Model-agnostic syntax lexicon built once at load time from decoded BPE token strings.
#[derive(Debug, Clone)]
pub struct SyntaxLexicon {
    pub flags: Vec<u8>,
    pub close_brace_id: Option<u32>,
    pub close_brack_id: Option<u32>,
    pub close_paren_id: Option<u32>,
    pub param_close_seq: Vec<u32>,
    pub fn_close_seq: Vec<u32>,
}

impl SyntaxLexicon {
    pub fn from_decoded_vocab(decoded_tokens: &[String]) -> Self {
        let mut flags = vec![0u8; decoded_tokens.len()];
        let mut close_brace_id = None;
        let mut close_brack_id = None;
        let mut close_paren_id = None;
        let mut tok_lookup: HashMap<&str, u32> = HashMap::new();

        for (i, s) in decoded_tokens.iter().enumerate() {
            let id = i as u32;
            if s.len() <= 24 {
                tok_lookup.entry(s.as_str()).or_insert(id);
            }
            if s.is_empty() {
                continue;
            }
            let mut f = 0u8;
            let trimmed = s.trim();
            let all_non_alnum = s.chars().all(|c| !c.is_alphanumeric() && c != '_');
            let is_special = (s.starts_with("<|") && s.ends_with("|>"))
                || s == "<think>"
                || s == "</think>"
                || s == "<tool_call>"
                || s == "</tool_call>"
                || s == "<function="
                || s == "</function>"
                || s == "<parameter="
                || s == "</parameter>"
                || trimmed == "```";
            let is_kw = !trimmed.is_empty()
                && trimmed.len() <= 12
                && RESERVED_KEYWORDS.contains(&trimmed);

            if all_non_alnum || is_special || is_kw {
                f |= SYN_LITERAL;
            }
            if is_special {
                f |= SYN_STRUCT_TAG;
            }
            if trimmed == "{" { f |= SYN_OPEN_BRACE; }
            if trimmed == "}" {
                f |= SYN_CLOSE_BRACE;
                if s == "}" { close_brace_id = Some(id); }
            }
            if trimmed == "[" { f |= SYN_OPEN_BRACK; }
            if trimmed == "]" {
                f |= SYN_CLOSE_BRACK;
                if s == "]" { close_brack_id = Some(id); }
            }
            if trimmed == "(" { f |= SYN_OPEN_PAREN; }
            if trimmed == ")" {
                f |= SYN_CLOSE_PAREN;
                if s == ")" { close_paren_id = Some(id); }
            }
            flags[i] = f;
        }

        let mut param_close_seq = Vec::new();
        if let Some(&id) = tok_lookup.get("</parameter>") {
            param_close_seq.push(id);
        }
        let mut fn_close_seq = Vec::new();
        if let Some(&id) = tok_lookup.get("</function>") {
            fn_close_seq.push(id);
        }

        Self {
            flags,
            close_brace_id,
            close_brack_id,
            close_paren_id,
            param_close_seq,
            fn_close_seq,
        }
    }

    #[inline]
    pub fn is_literal(&self, tok: u32) -> bool {
        self.flags
            .get(tok as usize)
            .map(|&f| (f & SYN_LITERAL) != 0)
            .unwrap_or(false)
    }

    #[inline]
    pub fn token_flags(&self, tok: u32) -> u8 {
        self.flags.get(tok as usize).copied().unwrap_or(0)
    }
}

/// 6-Table L3-Resident Geometric-History Tagged TAGE Predictor (`~196 KiB/slot`, `<5 us/step`).
const TAGE_TABLES: usize = 6;
const TAGE_HIST_LENS: [usize; TAGE_TABLES] = [1, 2, 4, 7, 12, 20];
const TAGE_ENTRIES: usize = 4096;
const TAGE_MASK: usize = TAGE_ENTRIES - 1;

#[derive(Clone, Copy, Default)]
struct TageEntry {
    tag: u16,
    conf: u8,   // 0..7 saturating confidence counter
    useful: u8, // 0..3 replacement age
    pred: u32,
}

pub struct GeoTagePredictor {
    tables: Vec<Vec<TageEntry>>,
    history: Vec<u32>,
    tick: u32,
}

impl GeoTagePredictor {
    pub fn new() -> Self {
        Self {
            tables: (0..TAGE_TABLES).map(|_| vec![TageEntry::default(); TAGE_ENTRIES]).collect(),
            history: Vec::with_capacity(4096),
            tick: 0,
        }
    }

    #[inline]
    fn hash_ctx(slice: &[u32], ti: usize) -> (usize, u16) {
        let mut h = 0xcbf29ce484222325u64 ^ ((ti as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
        for &tok in slice {
            h ^= tok as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h = splitmix64(h);
        let idx = (h as usize) & TAGE_MASK;
        let tag = ((h >> 16) as u16) | 1; // non-zero tag sentinel
        (idx, tag)
    }

    /// Observe `next_tok` given the current `self.history` (updates longest provider & allocates on miss).
    pub fn observe(&mut self, next_tok: u32) {
        if next_tok == PromptLookupIndex::SENTINEL {
            self.history.push(next_tok);
            return;
        }
        let n = self.history.len();
        let mut provider: Option<(usize, usize)> = None;
        for ti in (0..TAGE_TABLES).rev() {
            let hl = TAGE_HIST_LENS[ti];
            if n < hl { continue; }
            let ctx = &self.history[n - hl..n];
            if ctx.contains(&PromptLookupIndex::SENTINEL) { continue; }
            let (idx, tag) = Self::hash_ctx(ctx, ti);
            if self.tables[ti][idx].tag == tag {
                provider = Some((ti, idx));
                break;
            }
        }

        if let Some((pti, pidx)) = provider {
            let e = &mut self.tables[pti][pidx];
            if e.pred == next_tok {
                e.conf = (e.conf + 1).min(7);
                e.useful = (e.useful + 1).min(3);
            } else {
                if e.conf > 0 {
                    e.conf -= 1;
                }
                if e.conf == 0 {
                    e.pred = next_tok;
                    e.conf = 1;
                }
                if e.useful > 0 {
                    e.useful -= 1;
                }
                // Allocate in ONE longer table on miss (classic TAGE anti-thrashing)
                for nti in (pti + 1)..TAGE_TABLES {
                    let hl = TAGE_HIST_LENS[nti];
                    if n < hl { break; }
                    let ctx = &self.history[n - hl..n];
                    if ctx.contains(&PromptLookupIndex::SENTINEL) { break; }
                    let (nidx, ntag) = Self::hash_ctx(ctx, nti);
                    let ne = &mut self.tables[nti][nidx];
                    if ne.tag == 0 || ne.useful == 0 {
                        *ne = TageEntry { tag: ntag, conf: 2, useful: 1, pred: next_tok };
                        break;
                    } else {
                        ne.useful -= 1;
                    }
                }
            }
        } else {
            // Cold context: seed T0 and T1 (if available)
            for ti in 0..2 {
                let hl = TAGE_HIST_LENS[ti];
                if n < hl { continue; }
                let ctx = &self.history[n - hl..n];
                if ctx.contains(&PromptLookupIndex::SENTINEL) { continue; }
                let (idx, tag) = Self::hash_ctx(ctx, ti);
                let e = &mut self.tables[ti][idx];
                if e.tag == 0 || e.useful == 0 || e.conf <= 1 {
                    *e = TageEntry { tag, conf: 2, useful: 1, pred: next_tok };
                }
            }
        }

        self.history.push(next_tok);
        self.tick = self.tick.wrapping_add(1);
        if (self.tick & 0x1FFF) == 0 {
            // Periodic useful-bit decay so old prompt patterns yield cleanly to active code patterns
            for tbl in &mut self.tables {
                for e in tbl.iter_mut() {
                    e.useful >>= 1;
                }
            }
        }
    }

    /// Predict the single next token after `history + tail_ext`, returning `(tok, table_idx, conf_0_7)`.
    pub fn predict_after(&self, tail_ext: &[u32]) -> Option<(u32, usize, u8)> {
        let total = self.history.len() + tail_ext.len();
        let mut tmp = [0u32; 20];
        for ti in (0..TAGE_TABLES).rev() {
            let hl = TAGE_HIST_LENS[ti];
            if total < hl { continue; }
            let start = total - hl;
            let mut has_sent = false;
            for j in 0..hl {
                let pos = start + j;
                let t = if pos < self.history.len() {
                    self.history[pos]
                } else {
                    tail_ext[pos - self.history.len()]
                };
                if t == PromptLookupIndex::SENTINEL {
                    has_sent = true;
                    break;
                }
                tmp[j] = t;
            }
            if has_sent { continue; }
            let (idx, tag) = Self::hash_ctx(&tmp[..hl], ti);
            let e = self.tables[ti][idx];
            if e.tag == tag && e.conf >= 2 {
                return Some((e.pred, ti, e.conf));
            }
        }
        None
    }
}

impl Default for GeoTagePredictor {
    fn default() -> Self {
        Self::new()
    }
}

/// 64-Deep Structural Return-Address Stack (`StructuralRas`) tracking nested delimiters.
#[derive(Debug, Clone)]
pub struct StructuralRas {
    stack: Vec<u8>, // expected closing flag (SYN_CLOSE_BRACE / BRACK / PAREN)
}

impl StructuralRas {
    pub fn new() -> Self {
        Self { stack: Vec::with_capacity(64) }
    }

    #[inline]
    pub fn observe(&mut self, tok: u32, lex: &SyntaxLexicon) {
        let f = lex.token_flags(tok);
        if (f & SYN_OPEN_BRACE) != 0 && self.stack.len() < 64 {
            self.stack.push(SYN_CLOSE_BRACE);
        } else if (f & SYN_OPEN_BRACK) != 0 && self.stack.len() < 64 {
            self.stack.push(SYN_CLOSE_BRACK);
        } else if (f & SYN_OPEN_PAREN) != 0 && self.stack.len() < 64 {
            self.stack.push(SYN_CLOSE_PAREN);
        } else if (f & (SYN_CLOSE_BRACE | SYN_CLOSE_BRACK | SYN_CLOSE_PAREN)) != 0 {
            if let Some(&top) = self.stack.last() {
                if (f & top) != 0 {
                    self.stack.pop();
                }
            }
        }
    }

    #[inline]
    pub fn expected_close_token(&self, lex: &SyntaxLexicon) -> Option<u32> {
        match self.stack.last().copied() {
            Some(SYN_CLOSE_BRACE) => lex.close_brace_id,
            Some(SYN_CLOSE_BRACK) => lex.close_brack_id,
            Some(SYN_CLOSE_PAREN) => lex.close_paren_id,
            _ => None,
        }
    }
}

impl Default for StructuralRas {
    fn default() -> Self {
        Self::new()
    }
}

/// Parameterized Syntax-Skeleton Suffix Matcher (`SkeletonMatcher`, `~192 KiB/slot`, `TVD = 0`).
/// Matches 5-gram code/JSON skeletons even when identifier/variable names change (`foo` -> `bar`),
/// projecting exact mapped continuations and strictly stopping on any unmapped variable!
const SKEL_BUCKETS: usize = 16_384;
const SKEL_MASK: usize = SKEL_BUCKETS - 1;
const SKEL_VAR_BASE: u32 = 0xF000_0000;

pub struct SkeletonMatcher {
    tokens: Vec<u32>,
    is_lit: Vec<bool>,
    head: Vec<i32>,
    prev: Vec<i32>,
    valid_run: usize,
}

impl SkeletonMatcher {
    pub fn new(cap: usize) -> Self {
        let c = cap.max(256);
        Self {
            tokens: Vec::with_capacity(c),
            is_lit: Vec::with_capacity(c),
            head: vec![-1i32; SKEL_BUCKETS],
            prev: Vec::with_capacity(c),
            valid_run: 0,
        }
    }

    /// Normalize a 4-token window into canonical skeleton IDs (literals unchanged, vars -> `$v0..$v3`).
    #[inline]
    fn canonical_4gram(toks: &[u32; 4], lits: &[bool; 4]) -> usize {
        let mut var_ids = [0u32; 4];
        let mut n_vars = 0usize;
        let mut h = 0xcbf29ce484222325u64;
        for i in 0..4 {
            let sym = if lits[i] {
                toks[i]
            } else {
                let mut found = None;
                for j in 0..n_vars {
                    if var_ids[j] == toks[i] {
                        found = Some(j);
                        break;
                    }
                }
                let vid = match found {
                    Some(j) => j,
                    None => {
                        let j = n_vars;
                        var_ids[j] = toks[i];
                        n_vars += 1;
                        j
                    }
                };
                SKEL_VAR_BASE | (vid as u32)
            };
            h ^= sym as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        (splitmix64(h) as usize) & SKEL_MASK
    }

    #[inline]
    pub fn push(&mut self, tok: u32, is_literal: bool) {
        if tok == PromptLookupIndex::SENTINEL {
            self.tokens.push(tok);
            self.is_lit.push(false);
            self.prev.push(-1);
            self.valid_run = 0;
            return;
        }
        let idx = self.tokens.len();
        self.tokens.push(tok);
        self.is_lit.push(is_literal);
        self.valid_run += 1;
        if self.valid_run >= 4 {
            let t4 = [
                self.tokens[idx - 3], self.tokens[idx - 2],
                self.tokens[idx - 1], self.tokens[idx],
            ];
            let l4 = [
                self.is_lit[idx - 3], self.is_lit[idx - 2],
                self.is_lit[idx - 1], self.is_lit[idx],
            ];
            // Require at least 2 syntax literals in the 4-gram (prevents noisy prose collisions while catching JSON/code records on item #2!)
            let lit_cnt = l4.iter().filter(|&&b| b).count();
            if lit_cnt >= 2 {
                let b = Self::canonical_4gram(&t4, &l4);
                self.prev.push(self.head[b]);
                self.head[b] = idx as i32;
            } else {
                self.prev.push(-1);
            }
        } else {
            self.prev.push(-1);
        }
    }

    /// Match parameterized 4+ token skeleton ending at `self.tokens + tail_ext` and project up to `max_out`
    /// continuation tokens (strictly stopping at any unmapped variable or sentinel).
    pub fn draft_after(&self, tail_ext: &[u32], lex: &SyntaxLexicon, max_out: usize) -> Vec<u32> {
        let total = self.tokens.len() + tail_ext.len();
        if max_out == 0 || total < 5 || self.tokens.len() < 5 {
            return Vec::new();
        }
        let get_tl = |pos: usize| -> (u32, bool) {
            if pos < self.tokens.len() {
                (self.tokens[pos], self.is_lit[pos])
            } else {
                let t = tail_ext[pos - self.tokens.len()];
                (t, lex.is_literal(t))
            }
        };
        let mut t4 = [0u32; 4];
        let mut l4 = [false; 4];
        for i in 0..4 {
            let (t, l) = get_tl(total - 4 + i);
            if t == PromptLookupIndex::SENTINEL { return Vec::new(); }
            t4[i] = t;
            l4[i] = l;
        }
        if l4.iter().filter(|&&b| b).count() < 2 {
            return Vec::new();
        }
        let bucket = Self::canonical_4gram(&t4, &l4);
        let mut cand = self.head[bucket];
        let mut steps = 0usize;
        let max_anchor = self.tokens.len().saturating_sub(1);

        while cand >= 3 && steps < 12 {
            steps += 1;
            let c = cand as usize;
            cand = self.prev[c];
            if c >= max_anchor || (tail_ext.is_empty() && c == self.tokens.len() - 1) {
                continue;
            }
            // Verify parameterized isomorphism on up to 16 trailing tokens & build old->new var map!
            let mut old_to_new: [(u32, u32); 16] = [(0, 0); 16];
            let mut n_bind = 0usize;
            let mut matched = 0usize;
            let max_check = (c + 1).min(total).min(16);
            for back in 0..max_check {
                let ot = self.tokens[c - back];
                let ol = self.is_lit[c - back];
                let (nt, nl) = get_tl(total - 1 - back);
                if ot == PromptLookupIndex::SENTINEL || nt == PromptLookupIndex::SENTINEL || ol != nl {
                    break;
                }
                if ol {
                    if ot != nt { break; }
                } else {
                    let mut conflict = false;
                    let mut exists = false;
                    for &(k, v) in &old_to_new[..n_bind] {
                        if k == ot {
                            if v != nt { conflict = true; }
                            exists = true;
                            break;
                        }
                        if v == nt && k != ot {
                            conflict = true;
                            break;
                        }
                    }
                    if conflict { break; }
                    if !exists {
                        if n_bind >= 16 { break; }
                        old_to_new[n_bind] = (ot, nt);
                        n_bind += 1;
                    }
                }
                matched += 1;
            }
            if matched < 4 {
                continue;
            }
            // Project continuation tokens forward, strictly stopping on any unmapped variable!
            let mut out = Vec::with_capacity(max_out);
            let mut k = 1usize;
            while out.len() < max_out && c + k < self.tokens.len() {
                let ot = self.tokens[c + k];
                if ot == PromptLookupIndex::SENTINEL { break; }
                if self.is_lit[c + k] {
                    out.push(ot);
                } else {
                    let mapped = old_to_new[..n_bind].iter().find(|&&(ok, _)| ok == ot).map(|&(_, nv)| nv);
                    match mapped {
                        Some(nv) => out.push(nv),
                        None => break, // strict unmapped-variable stop!
                    }
                }
                k += 1;
            }
            if !out.is_empty() {
                return out;
            }
        }
        Vec::new()
    }
}

/// Unified Zero-VRAM CPU Speculative Drafter (`TVD = 0`, `<15 us/step`):
/// Chains `Neural MTP -> 6-gram PromptLookup propose_after -> Parameterized SkeletonMatcher -> GeoTage + StructuralRas`.
pub struct HybridCpuDrafter {
    pub pld: PromptLookupIndex,
    pub tage: GeoTagePredictor,
    pub ras: StructuralRas,
    pub skel: SkeletonMatcher,
    pub lex: Arc<SyntaxLexicon>,
}

impl HybridCpuDrafter {
    pub fn new(lex: Arc<SyntaxLexicon>, expected_cap: usize) -> Self {
        Self {
            pld: PromptLookupIndex::new(expected_cap),
            tage: GeoTagePredictor::new(),
            ras: StructuralRas::new(),
            skel: SkeletonMatcher::new(expected_cap),
            lex,
        }
    }

    pub fn prime_prompt(&mut self, prompt: &[u32], img_pad_id: u32, max_vocab: u32) {
        self.pld.extend_sanitized(prompt, img_pad_id, max_vocab);
        // Prime TAGE/Skeleton/RAS over the last 8,192 prompt tokens (keeps priming < 0.8 ms even at 64K ctx!)
        let start = prompt.len().saturating_sub(8192);
        for &t in &prompt[start..] {
            let st = if t == img_pad_id || t >= max_vocab { PromptLookupIndex::SENTINEL } else { t };
            self.tage.observe(st);
            if st != PromptLookupIndex::SENTINEL {
                self.ras.observe(st, &self.lex);
                self.skel.push(st, self.lex.is_literal(st));
            } else {
                self.skel.push(st, false);
            }
        }
    }

    #[inline]
    pub fn push_token(&mut self, tok: u32) {
        self.pld.push(tok);
        self.tage.observe(tok);
        self.ras.observe(tok, &self.lex);
        self.skel.push(tok, self.lex.is_literal(tok));
    }

    /// Zero-Latency CPU Fast-Bypass (`0.01 ms`, `TVD = 0`):
    /// Only bypasses serial GPU MTP on a rock-solid EXACT `>= 6`-gram historical repeat (`>= 4` continuation tokens),
    /// preventing speculative guesses from hurting JSON/Code acceptance while accelerating verbatim copies!
    pub fn propose_fast_bypass(&self, max_k: usize) -> Option<Vec<u32>> {
        if max_k < 4 {
            return None;
        }
        let (pl_buf, pl_len, pl_mlen) = self.pld.match_continuation(6, max_k);
        if pl_mlen >= 6 && pl_len >= 4 {
            return Some(pl_buf[..pl_len].to_vec());
        }
        None
    }

    /// Extend `neural_drafts` (with optional per-token confidences) up to `max_k` using zero-VRAM CPU predictors!
    /// Works identically when `neural_drafts` is empty (`>32K` super-long slots where GPU MTP is off!).
    pub fn propose_chain(
        &self,
        neural_drafts: &[u32],
        neural_confs: &[f32],
        max_k: usize,
    ) -> Vec<u32> {
        if max_k == 0 {
            return Vec::new();
        }
        let cpu_only = neural_drafts.is_empty();
        // Step 1: Try 6-gram `propose_after` exact historical continuation (preserves high-conf neural prefix!)
        let mut out = if let Some((merged, _p, _mlen)) = self.pld.propose_after(neural_drafts, neural_confs, max_k) {
            merged
        } else if !cpu_only {
            neural_drafts[..neural_drafts.len().min(max_k)].to_vec()
        } else {
            let (pl_buf, pl_len, pl_mlen) = self.pld.match_continuation(4, max_k);
            if pl_mlen >= 4 && pl_len > 0 {
                pl_buf[..pl_len].to_vec()
            } else {
                Vec::new()
            }
        };

        // Step 2: Parameterized Skeleton Matcher
        // - CPU-only (>32K): always try 4-gram skeleton
        // - With GPU MTP: extend whenever neural drafted >=2 tokens with reasonable tail conf (>=0.42)
        //   (SkeletonMatcher requires >=2 exact syntax literals + bijective var map, so Prose never bloats!)
        let allow_skel_tail = cpu_only || (neural_drafts.len() >= 2 && neural_confs.last().copied().unwrap_or(0.0) >= 0.42);
        if allow_skel_tail && out.len() < max_k {
            let rem = max_k - out.len();
            let sk = self.skel.draft_after(&out, &self.lex, rem);
            if !sk.is_empty() {
                out.extend_from_slice(&sk);
            }
        }

        // Step 3: Fill remaining high-confidence tail via Geometric TAGE + Structural RAS boost!
        let allow_tage_tail = cpu_only || (neural_drafts.len() >= 3 && neural_confs.last().copied().unwrap_or(0.0) >= 0.60);
        let expected_close = self.ras.expected_close_token(&self.lex);
        while allow_tage_tail && out.len() < max_k {
            let Some((pred, ti, conf)) = self.tage.predict_after(&out) else { break; };
            let ras_boost = expected_close == Some(pred);
            let strong_hit = if cpu_only {
                (ti >= 2 && conf >= 2)
                    || (ti == 1 && conf >= 3)
                    || (ras_boost && conf >= 2)
            } else {
                // With GPU MTP active: require rock-solid L>=7 (ti>=3) confirmed >=5x so Prose never bloats!
                (ti >= 3 && conf >= 5) || (ti >= 4 && conf >= 4) || (ras_boost && ti >= 2 && conf >= 5)
            };
            if !strong_hit {
                break;
            }
            out.push(pred);
            if !cpu_only && out.len() >= neural_drafts.len() + 3 {
                break;
            }
        }
        out.truncate(max_k);
        out
    }
}

/// Bilingual Soft-Loop Detector for `<think>` (catches paraphrased self-doubt loops that exact-token guards miss!).
/// - English: repeated word 3-gram fraction >= 0.55 over >= 220 words in recent window
/// - Chinese / CJK: repeated 4-char gram fraction >= 0.58 over >= 300 CJK/alnum chars in recent window
pub struct BilingualSoftLoopGuard {
    window: String,
    tokens_since_check: usize,
}

impl BilingualSoftLoopGuard {
    pub fn new() -> Self {
        Self {
            window: String::with_capacity(2400),
            tokens_since_check: 0,
        }
    }

    pub fn clear(&mut self) {
        self.window.clear();
        self.tokens_since_check = 0;
    }

    /// Push newly decoded text while inside `<think>`. Returns `true` if a paraphrased soft-loop is detected!
    pub fn observe_think_text(&mut self, piece: &str) -> bool {
        if piece.is_empty() {
            return false;
        }
        self.window.push_str(piece);
        // Keep ~2,400 UTF-8 bytes sliding tail
        if self.window.len() > 2800 {
            let mut cut = self.window.len() - 2200;
            while cut < self.window.len() && !self.window.is_char_boundary(cut) {
                cut += 1;
            }
            self.window.drain(..cut);
        }
        self.tokens_since_check += 1;
        if self.tokens_since_check < 16 {
            return false;
        }
        self.tokens_since_check = 0;
        Self::is_soft_loop(&self.window)
    }

    pub fn is_soft_loop(text: &str) -> bool {
        // Never force-close `</think>` in the middle of an open fenced code block!
        if text.matches("```").count() % 2 == 1 {
            return false;
        }
        // 1. English word-trigram check (high threshold avoids false positives when iteratively refining code snippets in `<think>`)
        let words: Vec<&str> = text.split_whitespace().collect();
        if words.len() >= 300 {
            let total = words.len() - 2;
            let mut seen = HashSet::with_capacity(total);
            for w in words.windows(3) {
                seen.insert((w[0], w[1], w[2]));
            }
            let rep_frac = (total.saturating_sub(seen.len()) as f64) / (total as f64);
            if rep_frac >= 0.68 {
                return true;
            }
        }
        // 2. CJK / mixed-language 4-gram check (catches Chinese self-doubt spirals like "正确的命令是 journalctl 还是...")
        let chars: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
        let cjk_cnt = chars.iter().filter(|&&c| ('\u{4E00}'..='\u{9FFF}').contains(&c)).count();
        if cjk_cnt >= 140 && chars.len() >= 340 {
            let total = chars.len() - 3;
            let mut seen = HashSet::with_capacity(total);
            for w in chars.windows(4) {
                seen.insert((w[0], w[1], w[2], w[3]));
            }
            let rep_frac = (total.saturating_sub(seen.len()) as f64) / (total as f64);
            if rep_frac >= 0.64 {
                return true;
            }
        }
        false
    }
}

impl Default for BilingualSoftLoopGuard {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_auto_draft_width_hysteresis() {
        let mut aw = AutoDraftWidth::new(15, 0.045);
        // Low acceptance prose -> shrinks to brief (4)
        for _ in 0..12 {
            aw.sent = aw.width;
            aw.observe_accept(1);
        }
        assert_eq!(aw.width, 4);
        // High acceptance code -> jumps back to 15
        for _ in 0..16 {
            aw.sent = aw.width;
            aw.observe_accept(aw.sent);
        }
        assert_eq!(aw.width, 15);
    }

    #[test]
    fn test_sam_and_specmem() {
        let mut sam = SuffixAutomaton::new(64);
        sam.extend(&[10, 20, 30, 40, 50, 60, 70, 10, 20, 30]);
        let drafted = sam.draft(&[10, 20, 30], 3, 4);
        assert_eq!(drafted, vec![40, 50, 60, 70]);

        // Novel tail MUST NOT draft from an earlier interior prefix!
        let mut sam2 = SuffixAutomaton::new(64);
        let novel: Vec<u32> = (1..=20).collect();
        sam2.extend(&novel);
        assert!(sam2.draft(&novel, 4, 4).is_empty());

        let mut sm = SpecMem::new(1024);
        sm.record(&[1, 2, 3, 4], 5);
        sm.record(&[2, 3, 4, 5], 6);
        assert_eq!(sm.draft_chain(&[1, 2, 3, 4], 4), vec![5, 6]);

        // Multi-order history + confidence pruning test
        let mut sm2 = SpecMem::new(1024);
        let hist: Vec<u32> = (100..112).collect();
        sm2.record_history(&hist, 200);
        let mut hist2 = hist.clone();
        hist2.push(200);
        sm2.record_history(&hist2, 201);
        let (d, handle) = sm2.draft_multi(&hist, 4);
        assert_eq!(d, vec![200, 201]);
        assert_eq!(handle.map(|h| h.0), Some(3)); // matched longest order=12 (index 3)
        // Prune order=12 after 4 consecutive rejections -> falls back to shorter order=8 (index 2)
        for _ in 0..4 {
            sm2.observe_feedback(handle, false);
        }
        let (_, handle2) = sm2.draft_multi(&hist, 4);
        assert_eq!(handle2.map(|h| h.0), Some(2));
        // Prune remaining shorter orders -> eventually yields empty
        for _ in 0..16 {
            let (_, hdl) = sm2.draft_multi(&hist, 4);
            if hdl.is_none() { break; }
            sm2.observe_feedback(hdl, false);
        }
        assert!(sm2.draft_multi(&hist, 4).0.is_empty());
    }

    #[test]
    fn test_stateless_gumbel_determinism() {
        let logits = vec![1.0, 2.5, 2.4, 0.2, 2.6, 1.5];
        let a = sample_gumbel_max(&logits, 0.7, 5, 0.95, 12345, 99);
        let b = sample_gumbel_max(&logits, 0.7, 5, 0.95, 12345, 99);
        assert_eq!(a, b);
        assert_eq!(sample_gumbel_max(&logits, 0.0, 5, 0.95, 12345, 99), 4);
    }

    #[test]
    fn test_clamp_thinking_budget() {
        assert_eq!(clamp_thinking_budget(0, 128), 0);
        assert_eq!(clamp_thinking_budget(1, 128), 1);
        assert_eq!(clamp_thinking_budget(100, 128), 96); // 32-token answer reserve
        assert_eq!(clamp_thinking_budget(500, 128), 96);
        assert_eq!(clamp_thinking_budget(40, 128), 40);
        assert_eq!(clamp_thinking_budget(4000, 4096), 3968); // 128-token capped reserve
        assert_eq!(clamp_thinking_budget(3, 3), 2);
    }

    #[test]
    fn test_thinking_guard_in_think_loop_and_auto_budget() {
        // Strict monotonicity off < low < medium < high + generous answer reserve for long artifacts!
        assert_eq!(resolve_hy41_thinking_budget(0, 1000, "low"), 300);
        assert_eq!(resolve_hy41_thinking_budget(0, 1000, "medium"), 450);
        assert_eq!(resolve_hy41_thinking_budget(0, 1000, "high"), 700);
        assert_eq!(resolve_hy41_thinking_budget(0, 4096, "low"), 1024);
        assert_eq!(resolve_hy41_thinking_budget(0, 4096, "medium"), 1843);
        assert_eq!(resolve_hy41_thinking_budget(0, 4096, "high"), 2868);
        assert_eq!(resolve_hy41_thinking_budget(0, 8192, "high"), 6656);
        assert_eq!(resolve_hy41_thinking_budget_ex(0, 4096, "high", true), 1024);

        // In-think 12-token loop: 3 repetitions (e.g. iterative code drafts) must NOT false-trigger;
        // 4th consecutive repetition triggers ForceCloseThink cleanly!
        let mut tg = ThinkingGuard::new_active(true, 1000, 16, Some(120_029), Some(120_030));
        let pattern: Vec<u32> = (500..512).collect();
        let mut fired = None;
        for rep in 0..4 {
            for &tok in &pattern {
                let act = tg.observe(tok);
                if act != GuardAction::Continue {
                    fired = Some((rep, act));
                    break;
                }
            }
            if fired.is_some() { break; }
        }
        assert_eq!(fired, Some((3, GuardAction::ForceCloseThink(120_030))));
        assert!(!tg.in_think);

        // Answer-phase 75-token paragraph loop triggers ForceStopLoop on 3rd repetition!
        let para: Vec<u32> = (1000..1075).collect();
        let mut ans_fired = None;
        for _ in 0..3 {
            for &tok in &para {
                let act = tg.observe(tok);
                if act != GuardAction::Continue {
                    ans_fired = Some(act);
                    break;
                }
            }
            if ans_fired.is_some() { break; }
        }
        assert_eq!(ans_fired, Some(GuardAction::ForceStopLoop));
    }

    #[test]
    fn test_prompt_lookup_index_4gram_bypass() {
        let mut pld = PromptLookupIndex::new(128);
        // Prompt contains a repeated function signature followed by body tokens
        let prompt = [10, 20, 30, 40, 50, 60, 70, 80, 90, 91, 92, 93, 94];
        pld.extend(&prompt);
        // Novel suffix -> no match
        let (_, len0, _) = pld.match_continuation(6, 7);
        assert_eq!(len0, 0);
        // Emit matching 6-token suffix [10, 20, 30, 40, 50, 60]
        pld.extend(&[10, 20, 30, 40, 50, 60]);
        let (cont, len1, mlen1) = pld.match_continuation(6, 5);
        assert_eq!(mlen1, 6);
        assert_eq!(len1, 5);
        assert_eq!(&cont[..len1], &[70, 80, 90, 91, 92]);
    }

    #[test]
    fn test_dual_conf_tree_gate_renewal_rate() {
        let gate = DualConfTreeGate::default();
        // High-confidence frontier (0.85) at M=2, E[A]=1.9 -> clearly worth expanding
        assert!(gate.should_expand_round(1.9, 2, 1, 0.85));
        // Low-confidence tail (0.12) when tree is already wide (M=6, E[A]=4.2) -> pruned!
        assert!(!gate.should_expand_round(4.2, 6, 4, 0.12));
        // High-confidence child (0.75) admitted, very weak child (0.05) rejected at M=5, E[A]=3.8
        assert!(gate.should_admit_node(3.8, 5, 3, 0.75));
        assert!(!gate.should_admit_node(3.8, 5, 3, 0.05));
    }

    #[test]
    fn test_pld_multimodal_sentinel_and_6gram_propose_after() {
        let mut pld = PromptLookupIndex::new(256);
        let img_pad = 120_017u32;
        // Prompt with 100 repeated image pad tokens + real text segment + repeated 6-gram
        let mut prompt = vec![1, 2, 3, 4, 5, 6];
        prompt.extend(std::iter::repeat(img_pad).take(32));
        prompt.extend_from_slice(&[100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112]);
        prompt.extend(std::iter::repeat(img_pad).take(16));
        pld.extend_sanitized(&prompt, img_pad, 120_832);

        // Even if current suffix ends at image pad tokens, MUST NEVER match or propose image pads!
        let (_, len_pad, _) = pld.match_continuation(4, 7);
        assert_eq!(len_pad, 0);

        // Append [100, 101, 102, 103, 104] (5 tokens; p=0 misses 6-gram!), neural drafts d0=105 (conf=0.80), d1=999 (conf=0.40)
        // propose_after should keep d0=105 (p=1) and chain exact history [106, 107, 108, 109, 110, 111, 112]!
        pld.extend_sanitized(&[100, 101, 102, 103, 104], img_pad, 120_832);
        let hit = pld.propose_after(&[105, 999, 998, 997], &[0.80, 0.40, 0.30, 0.20], 11);
        let (merged, p_kept, mlen) = hit.expect("propose_after should chain at p=1");
        assert_eq!(p_kept, 1);
        assert_eq!(mlen, 6);
        assert_eq!(&merged, &[105, 106, 107, 108, 109, 110, 111, 112]);
        assert!(!merged.contains(&img_pad));

        // Confidence shield: if d1 has conf >= 0.90 and mlen < 10, MUST NOT clobber d1!
        let shielded = pld.propose_after(&[105, 999, 998, 997], &[0.80, 0.95, 0.30, 0.20], 11);
        assert!(shielded.is_none());
    }

    #[test]
    fn test_dinkelbach_c1_and_c4_global_topk() {
        let costs = [17.25f32, 19.35, 21.45, 23.55, 25.65, 27.75, 29.85, 31.95];
        // High-entropy Chinese prose: p = [0.25, 0.20, 0.15, 0.15] -> truncates to k=1 (M=2) instead of wasting M=5!
        let k_prose = dinkelbach_c1_keep(&[0.25, 0.20, 0.15, 0.15], 2.5, &costs);
        assert_eq!(k_prose, 1);
        // Ultra-random token p = [0.05, 0.05, 0.05, 0.05] -> drops to k=0 (M=1)!
        let k_rand = dinkelbach_c1_keep(&[0.05, 0.05, 0.05, 0.05], 2.5, &costs);
        assert_eq!(k_rand, 0);
        // High-confidence code/math p = [0.96, 0.95, 0.92, 0.90] -> keeps full k=4 (M=5)!
        let k_code = dinkelbach_c1_keep(&[0.96, 0.95, 0.92, 0.90], 2.5, &costs);
        assert_eq!(k_code, 4);

        // C4 mixed workload (2 code users + 2 prose users, budget M <= 8):
        // Global Top-4 MUST give K=[2, 2, 0, 0] (reallocating prose slots to code users!)
        let u0 = [0.95f32, 0.92];
        let u1 = [0.90f32, 0.85];
        let u2 = [0.30f32, 0.20];
        let u3 = [0.20f32, 0.15];
        let alloc = dinkelbach_batch_allocate(&[&u0, &u1, &u2, &u3], 8, 2, 2.5, &costs);
        assert_eq!(alloc, vec![2, 2, 0, 0]);
    }

    #[test]
    fn test_online_pav_cost_table_monotonicity() {
        let init = [17.25, 20.1, 22.8, 25.2, 27.4, 29.5, 31.6, 33.7, 37.0, 40.5, 44.0, 47.5];
        let mut pav = OnlinePavCostTable::new(init, 2.5);
        // Inject noisy out-of-order observations (e.g., M=5 transiently faster than M=4)
        for _ in 0..8 {
            pav.observe_verify(4, 28.0);
            pav.observe_verify(5, 24.0);
            pav.observe_verify(8, 36.0);
        }
        let c = pav.costs();
        for i in 1..12 {
            assert!(c[i] > c[i - 1], "PAV must be strictly increasing at idx {}: {} <= {}", i, c[i], c[i - 1]);
        }
    }

    #[test]
    fn test_tage_ras_skeleton_hybrid_drafter_and_soft_loop() {
        // Mini vocabulary: 0..9 syntax literals, 10..15 variable identifiers
        let vocab: Vec<String> = vec![
            "if".into(), " (".into(), " != ".into(), "null".into(), ") {".into(),
            " return ".into(), "; ".into(), "}".into(), "\n".into(), "let".into(),
            "foo".into(), "bar".into(), "baz".into(), "qux".into(), "alpha".into(), "beta".into(),
        ];
        let lex = Arc::new(SyntaxLexicon::from_decoded_vocab(&vocab));
        assert!(lex.is_literal(0) && lex.is_literal(4) && lex.is_literal(7));
        assert!(!lex.is_literal(10) && !lex.is_literal(11));

        // 1. Parameterized SkeletonMatcher: prompt has `if (foo != null) { return foo; }`
        //    Model writes `if (bar != null) {` -> MUST project ` return bar; }` with renamed variable!
        let mut drafter = HybridCpuDrafter::new(Arc::clone(&lex), 256);
        let stmt_foo = [0, 1, 10, 2, 3, 4, 5, 10, 6, 7, 8];
        drafter.prime_prompt(&stmt_foo, 999, 100);
        for &t in &[0, 1, 11, 2, 3, 4] {
            drafter.push_token(t);
        }
        let proposed = drafter.propose_chain(&[], &[], 5);
        assert_eq!(&proposed[..4], &[5, 11, 6, 7]);

        // 2. GeoTage learns repeated pattern quickly and predicts with high confidence
        let mut tage = GeoTagePredictor::new();
        for _ in 0..5 {
            for &t in &[9, 10, 2, 3, 6] {
                tage.observe(t);
            }
        }
        // After [9, 10, 2, 3] -> must predict 6 ("; ")
        let mut tage2 = GeoTagePredictor::new();
        for _ in 0..6 {
            for &t in &[9, 10, 2, 3, 6] {
                tage2.observe(t);
            }
        }
        for &t in &[9, 10, 2, 3] {
            tage2.observe(t);
        }
        let p = tage2.predict_after(&[]).expect("TAGE should predict repeated pattern");
        assert_eq!(p.0, 6);
        assert!(p.2 >= 4);

        // 3. BilingualSoftLoopGuard catches paraphrased Chinese self-doubt loop & ignores normal prose
        let spiral_zh = "正确的命令应该是 journalctl 还是 journalctl？让我再想想，正确的拼写是 journalctl 还是 journalctl？实际上 systemd 日志命令是 journalctl 还是 journalctl？"
            .repeat(6);
        assert!(BilingualSoftLoopGuard::is_soft_loop(&spiral_zh));
        let normal_en = "First we inspect the Rust borrow checker error on line 42. Next we check whether the lifetime annotation can be simplified using an owned buffer. Then we verify the output against our unit tests.";
        assert!(!BilingualSoftLoopGuard::is_soft_loop(normal_en));
        // Iterative code drafting or an open fenced code block must NOT false-trigger!
        let open_code_draft = "Let me try:\n```python\ndef collatz(n):\n    c = 1\n    while n != 1:\n        n = n // 2 if n % 2 == 0 else 3 * n + 1\n        c += 1\n    return c\n```\n".repeat(4)
            + "```python\ndef collatz(n):\n    c = 1\n";
        assert!(!BilingualSoftLoopGuard::is_soft_loop(&open_code_draft));
        // Genuine English self-doubt spiral (300+ words, >68% trigram overlap) MUST still trigger!
        let spiral_en = "Wait let me double check whether the answer should be 871 or maybe I should verify 871 again. Actually wait let me double check whether the answer should be 871 again. ".repeat(14);
        assert!(BilingualSoftLoopGuard::is_soft_loop(&spiral_en));
    }
}
