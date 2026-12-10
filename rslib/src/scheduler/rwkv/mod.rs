// Copyright: Ankitects Pty Ltd and contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

//! Hayaki: the opt-in RWKV review queue (Hayaki ADR-0009).
//!
//! With the collection config key [CONFIG_KEY] set to true and the model
//! ready, review cards in their home deck are queued when the model's
//! immediate head predicts that their chance of recall has fallen to the
//! deck's desired retention. Everything else, including answering, stays
//! upstream's. While the model is not ready, the queue is upstream's.
//!
//! The model state is derived from the revlog and never synced. Each device
//! replays the revlog once, keeps a snapshot beside the collection, and then
//! follows new answers, undos and syncs through [Engine::catch_up].

pub(crate) mod history;
mod size;

use std::collections::HashMap;
use std::collections::HashSet;
use std::fmt;
use std::io::BufReader;
use std::io::BufWriter;
use std::io::Read;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::time::Instant;

use fushi_rwkv::ReviewInput;
use fushi_rwkv::RwkvRuntime;
use history::CardHistory;
use history::KeptRow;
use history::Mappings;
use history::RevlogRow;
use serde::Deserialize;
use serde::Serialize;
pub use size::LoadedModel;
pub use size::ModelSize;
pub use size::WeightsFile;
pub use size::SIZE_CONFIG_KEY;

use super::queue::DueCard;
use super::queue::DueCardKind;
use super::timing::SchedTimingToday;
use crate::card::CardQueue;
use crate::prelude::*;

/// The collection config key that turns RWKV scheduling on. Absent means off.
pub const CONFIG_KEY: &str = "hayakiRwkvScheduling";

/// The collection config key that fixes each day's RWKV reviews at the first
/// study of the day. Absent means off: the list follows every answer.
pub const DAILY_LIST_CONFIG_KEY: &str = "hayakiRwkvDailyList";

/// A card answered today comes back only after this long...
const MIN_ELAPSED_SECS: i64 = 30;
/// ...and after this many other answers (kuma3 defaults).
const MIN_INTERVENING_REVIEWS: u64 = 5;
/// Frontier end-of-day scores are refreshed after this many answers, because
/// every answer moves the deck, preset and collection streams.
const REQUERY_EVERY_ANSWERS: u32 = 20;
/// Non-frontier high-recall scores are refreshed after this many answers.
const FULL_REQUERY_AGE: u64 = 200;
const REPLAY_CHUNK: usize = 8_192;
const SNAPSHOT_MAGIC: &[u8; 8] = b"HYKRWKV3";
/// Upper bound on JSON metadata length inside a snapshot file (guards OOM).
const MAX_SNAPSHOT_META_BYTES: u64 = 256 * 1024 * 1024;
/// Undo history kept for catch-up, like the runtime's own journal (about
/// 600 entries).
const JOURNAL_CAP: usize = 512;
/// A failed engine prepares again after this long.
const RETRY_FAILED_AFTER: std::time::Duration = std::time::Duration::from_secs(600);

fn lock_or_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

#[derive(Debug, Clone, PartialEq, Default)]
pub enum Status {
    #[default]
    NotPrepared,
    Preparing {
        done: u64,
        total: u64,
    },
    Ready,
    Failed(String),
}

/// What the runtime has replayed, so changes to the collection can be
/// applied incrementally.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Replayed {
    /// Kept rows replayed so far, across the whole timeline.
    rows: u64,
    cards: HashMap<i64, CardHistory>,
    mappings: Mappings,
    signature: Signature,
    /// Configured rollover hour (0..24). Comparing the configured hour instead
    /// of UTC modular seconds avoids twice-yearly DST full replays.
    rollover_hour: u8,
    /// Revlog rows seen since the last full replay or restore, oldest first,
    /// so undoing them can be followed. Capped like the runtime's own journal.
    #[serde(skip)]
    journal: Vec<JournalEntry>,
}

#[derive(Debug, Clone)]
struct JournalEntry {
    review_id: i64,
    /// Set for rows appended to the runtime. Rows the model does not replay
    /// (rescheduling, set due date) are kept too, so undoing them is followed.
    appended: Option<Appended>,
}

#[derive(Debug, Clone)]
struct Appended {
    card_id: i64,
    previous: Option<CardHistory>,
    previous_scores: Vec<(i64, Score)>,
}

#[derive(Debug, Clone, Copy)]
struct Score {
    day: i64,
    last_review_id: i64,
    note_id: i64,
    r: f32,
    gen: u64,
}

/// The reviews the RWKV rule chose at the first study of a day, lowest
/// predicted recall first. Kept beside the collection, so closing the app
/// keeps them. A card leaves the day's queue once answered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct DailyList {
    day: i64,
    size: ModelSize,
    retentions_hash: u64,
    cards: Vec<DailyCard>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct DailyCard {
    id: i64,
    /// None for a card the model could not score.
    r: Option<f32>,
}

impl DailyList {
    fn is_for(&self, day: i64, size: ModelSize, retentions_hash: u64) -> bool {
        self.day == day && self.size == size && self.retentions_hash == retentions_hash
    }

    fn read(path: &Path) -> Option<Self> {
        serde_json::from_slice(&std::fs::read(path).ok()?).ok()
    }

    fn write(&self, path: &Path) {
        if let Ok(bytes) = serde_json::to_vec(self) {
            replace_file(path, &bytes);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CountsCacheKey {
    epoch: u64,
    signature: Signature,
    today: i64,
    daily_list: bool,
    retentions_hash: u64,
}

#[derive(Debug, Clone)]
struct CountsCache {
    key: CountsCacheKey,
    /// Earliest timestamp (seconds) at which a same-day answered card may
    /// become eligible for re-query. None means no same-day card can unlock.
    valid_before_secs: Option<i64>,
    counts: HashMap<DeckId, u32>,
}

#[derive(Default)]
pub struct Engine {
    status: Status,
    failed_at: Option<Instant>,
    model: Option<LoadedModel>,
    runtime: Option<RwkvRuntime>,
    replayed: Replayed,
    scores: HashMap<i64, Score>,
    /// Secondary index for O(1) note score eviction instead of O(N) scan.
    note_to_cards: HashMap<i64, Vec<i64>>,
    counts_cache: Option<CountsCache>,
    answers_since_requery: u32,
    /// The day's reviews, fixed at the first study of the day while
    /// [DAILY_LIST_CONFIG_KEY] is on.
    daily: Option<DailyList>,
    /// Bumped whenever the engine becomes ready or replays in full, so cached
    /// study queues built under another state are rebuilt.
    pub(crate) epoch: u64,
    /// Bumped when a replay or restore starts and when the collection closes,
    /// so a thread working for an older state discards its result.
    replay_generation: u64,
    snapshot_path: Option<PathBuf>,
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine")
            .field("status", &self.status)
            .field("rows", &self.replayed.rows)
            .field("epoch", &self.epoch)
            .finish()
    }
}

pub type SharedEngine = Arc<Mutex<Engine>>;

/// The model the app loaded with PrepareRwkv in this process. A collection
/// opened later (another profile, or after a full sync) that chose the same
/// size prepares itself from it without another call.
static LOADED_MODEL: Mutex<Option<LoadedModel>> = Mutex::new(None);

pub fn set_loaded_model(model: LoadedModel) {
    *lock_or_recover(&LOADED_MODEL) = Some(model);
}

pub fn loaded_model(size: ModelSize) -> Option<LoadedModel> {
    lock_or_recover(&LOADED_MODEL)
        .clone()
        .filter(|loaded| loaded.size == size)
}

/// What a caller needs to know about one review card the RWKV rule queues.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RwkvDueCard {
    pub card: DueCard,
    pub retrievability: f32,
}

struct ReplayInput {
    revlog: Vec<RevlogRow>,
    mappings: Mappings,
    timing: SchedTimingToday,
    rollover_hour: u8,
    signature: Signature,
}

/// What catch-up compares to decide whether anything changed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Signature {
    revlog_count: u64,
    revlog_max_id: i64,
    cards_max_mod: i64,
    cards_count: u64,
    /// Overflow-safe modular checksum of `(id, nid, home_deck)` across cards,
    /// catching same-second moves and undo moves whose `mod` didn't increase.
    cards_checksum: i64,
    /// Hash of normal deck `(deck_id, config_id)` pairs, catching preset edits.
    decks_hash: u64,
    /// Local deletions write graves until the next sync.
    graves_count: u64,
    /// A sync can bring cards with modification times older than local ones,
    /// so a changed sync time compares every card.
    last_sync: i64,
}

impl Signature {
    fn read(col: &Collection) -> Result<Self> {
        let db = &col.storage.db;
        let (revlog_count, revlog_max_id) = db.query_row(
            "select count(), coalesce(max(id), 0) from revlog",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        // Modulo 65537 keeps each per-row term <= 1.72e10 so SQLite SUM stays an
        // exact 64-bit INTEGER (never overflowing to REAL) up to >500M cards.
        let (cards_count, cards_max_mod, cards_checksum) = db.query_row(
            "select count(), coalesce(max(mod), 0), \
             coalesce(sum((id % 65537) * ((nid % 65537) + ((case when odid != 0 then odid else did end) % 65537) * 3)), 0) \
             from cards",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;
        let graves_count = db.query_row("select count() from graves", [], |row| row.get(0))?;
        let mut deck_pairs: Vec<(i64, i64)> = col
            .storage
            .get_all_decks()?
            .into_iter()
            .filter_map(|d| Some((d.id.0, d.config_id()?.0)))
            .collect();
        deck_pairs.sort_unstable();
        let mut decks_hash = FNV_OFFSET_BASIS;
        for (did, cid) in deck_pairs {
            decks_hash = fnv1a_update(decks_hash, &did.to_le_bytes());
            decks_hash = fnv1a_update(decks_hash, &cid.to_le_bytes());
        }
        Ok(Self {
            revlog_count,
            revlog_max_id,
            cards_max_mod,
            cards_count,
            cards_checksum,
            decks_hash,
            graves_count,
            last_sync: col.storage.get_collection_timestamps()?.last_sync.0,
        })
    }
}

fn retentions_hash_and_max(
    decks: &HashMap<DeckId, Deck>,
    configs: &HashMap<DeckConfigId, DeckConfig>,
) -> (u64, f32) {
    let mut pairs: Vec<(i64, u32)> = Vec::with_capacity(decks.len());
    let mut max_target = 0.9f32;
    for (&deck_id, deck) in decks {
        if let Some(config) = deck.config_id().and_then(|cid| configs.get(&cid)) {
            let r = deck.effective_desired_retention(config);
            if r.is_finite() && r > max_target {
                max_target = r;
            }
            pairs.push((deck_id.0, r.to_bits()));
        }
    }
    pairs.sort_unstable();
    let mut h = FNV_OFFSET_BASIS;
    for (did, bits) in pairs {
        h = fnv1a_update(h, &did.to_le_bytes());
        h = fnv1a_update(h, &bits.to_le_bytes());
    }
    (h, max_target)
}

impl Engine {
    pub fn status(&self) -> &Status {
        &self.status
    }

    fn is_ready(&self) -> bool {
        self.status == Status::Ready && self.runtime.is_some()
    }

    fn size(&self) -> Option<ModelSize> {
        self.model.as_ref().map(|loaded| loaded.size)
    }

    fn clear_scores(&mut self) {
        self.scores.clear();
        self.note_to_cards.clear();
        self.counts_cache = None;
    }

    fn insert_score(&mut self, card_id: i64, score: Score) {
        if self.scores.insert(card_id, score).is_none() {
            self.note_to_cards
                .entry(score.note_id)
                .or_default()
                .push(card_id);
        }
    }

    /// Drops a model of another size than the collection chose, so study
    /// uses upstream's rule until the chosen one is prepared.
    fn forget_other_size(&mut self, chosen: ModelSize) {
        if self.size().is_some_and(|size| size != chosen) {
            self.replay_generation += 1;
            self.model = None;
            self.runtime = None;
            self.replayed = Replayed::default();
            self.clear_scores();
            self.status = Status::NotPrepared;
            self.failed_at = None;
            self.epoch += 1;
        }
    }

    fn fail(&mut self, message: String) {
        self.status = Status::Failed(message);
        self.failed_at = Some(Instant::now());
        self.runtime = None;
        self.counts_cache = None;
        self.epoch += 1;
    }

    fn push_journal(&mut self, entry: JournalEntry) {
        self.replayed.journal.push(entry);
        if self.replayed.journal.len() > JOURNAL_CAP {
            self.replayed.journal.remove(0);
        }
    }

    /// Appends one kept row through the runtime's journal. Returns false if
    /// the runtime refused it, which the caller answers with a full replay.
    fn append(&mut self, row: &KeptRow, timing: &SchedTimingToday) -> bool {
        let Some(runtime) = self.runtime.as_mut() else {
            return false;
        };
        let previous = self.replayed.cards.get(&row.card_id).copied();
        let (input, history) =
            history::answered_input(row, previous.as_ref(), self.replayed.rows, timing);
        if runtime
            .append(&[input], &[row.review_id as u64], &[row.review_id])
            .is_err()
        {
            return false;
        }
        self.replayed.rows += 1;
        self.replayed.cards.insert(row.card_id, history);
        let previous_scores = self.forget_note_scores(row.note_id);
        self.push_journal(JournalEntry {
            review_id: row.review_id,
            appended: Some(Appended {
                card_id: row.card_id,
                previous,
                previous_scores,
            }),
        });
        self.counts_cache = None;
        self.answers_since_requery += 1;
        true
    }

    /// Undoes the newest journal entry if it is `review_id`.
    fn undo_newest(&mut self, review_id: i64) -> bool {
        let Some(entry) = self.replayed.journal.last().cloned() else {
            return false;
        };
        if entry.review_id != review_id {
            return false;
        }
        if let Some(appended) = entry.appended {
            let Some(runtime) = self.runtime.as_mut() else {
                return false;
            };
            if !matches!(runtime.unappend(review_id as u64), Ok(true)) {
                return false;
            }
            self.replayed.rows -= 1;
            let note_id = self
                .replayed
                .cards
                .get(&appended.card_id)
                .map(|h| h.note_id)
                .unwrap_or_default();
            match appended.previous {
                Some(previous) => self.replayed.cards.insert(appended.card_id, previous),
                None => self.replayed.cards.remove(&appended.card_id),
            };
            self.forget_note_scores(note_id);
            for (cid, score) in appended.previous_scores {
                self.insert_score(cid, score);
            }
            self.answers_since_requery = self.answers_since_requery.saturating_sub(1);
        }
        self.counts_cache = None;
        self.replayed.journal.pop();
        true
    }

    fn forget_note_scores(&mut self, note_id: i64) -> Vec<(i64, Score)> {
        let mut removed = Vec::new();
        if let Some(cards) = self.note_to_cards.remove(&note_id) {
            for cid in cards {
                if let Some(score) = self.scores.remove(&cid) {
                    removed.push((cid, score));
                }
            }
        }
        removed
    }

    /// Evicts cached scores near the review threshold (or aged beyond
    /// `FULL_REQUERY_AGE`) without stalling the study loop on thousands of
    /// high-recall cards.
    fn evict_frontier_scores(&mut self, max_target: f32) {
        let frontier = (max_target + 0.04).min(0.999);
        let now_gen = self.replayed.rows;
        let mut evicted_notes: HashSet<i64> = HashSet::new();
        self.scores.retain(|_, score| {
            let keep = score.r > frontier && now_gen.saturating_sub(score.gen) < FULL_REQUERY_AGE;
            if !keep {
                evicted_notes.insert(score.note_id);
            }
            keep
        });
        for nid in evicted_notes {
            if let Some(cards) = self.note_to_cards.get_mut(&nid) {
                cards.retain(|cid| self.scores.contains_key(cid));
                if cards.is_empty() {
                    self.note_to_cards.remove(&nid);
                }
            }
        }
    }

    /// Streams the snapshot file directly to a unique temp file beside `path`
    /// with zero full-buffer RAM duplication.
    fn write_snapshot_to_tmp(
        path: &Path,
        sha256: &str,
        replayed: &Replayed,
        runtime: &RwkvRuntime,
    ) -> Option<PathBuf> {
        let replayed_bytes = serde_json::to_vec(replayed).ok()?;
        let tmp = unique_tmp_path(path);
        let write_res = (|| -> std::io::Result<()> {
            let file = std::fs::File::create(&tmp)?;
            let mut w = BufWriter::with_capacity(256 * 1024, file);
            w.write_all(SNAPSHOT_MAGIC)?;
            w.write_all(sha256.as_bytes())?;
            w.write_all(&(replayed_bytes.len() as u64).to_le_bytes())?;
            w.write_all(&replayed_bytes)?;
            runtime
                .write_snapshot(&mut w)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            w.flush()
        })();
        match write_res {
            Ok(()) => Some(tmp),
            Err(_) => {
                let _ = std::fs::remove_file(&tmp);
                None
            }
        }
    }

    /// Streams a snapshot from disk; refuses corrupted headers, mismatched
    /// weights, or overflowing metadata lengths.
    fn read_snapshot(path: &Path, loaded: &LoadedModel) -> Option<(Replayed, RwkvRuntime)> {
        let file = std::fs::File::open(path).ok()?;
        let file_len = file.metadata().ok()?.len();
        let sha256 = loaded.size.weights().sha256;
        let header_len = SNAPSHOT_MAGIC.len() + sha256.len();
        let body_offset = (header_len + 8) as u64;
        if file_len < body_offset {
            return None;
        }
        let mut reader = BufReader::with_capacity(256 * 1024, file);
        let mut header = vec![0u8; header_len + 8];
        reader.read_exact(&mut header).ok()?;
        if &header[..SNAPSHOT_MAGIC.len()] != SNAPSHOT_MAGIC
            || &header[SNAPSHOT_MAGIC.len()..header_len] != sha256.as_bytes()
        {
            return None;
        }
        let meta_len = u64::from_le_bytes(header[header_len..header_len + 8].try_into().ok()?);
        if meta_len > MAX_SNAPSHOT_META_BYTES {
            return None;
        }
        let state_offset = body_offset.checked_add(meta_len)?;
        if state_offset > file_len {
            return None;
        }
        let mut meta_buf = vec![0u8; meta_len as usize];
        reader.read_exact(&mut meta_buf).ok()?;
        let replayed: Replayed = serde_json::from_slice(&meta_buf).ok()?;
        let state_len = file_len - state_offset;
        let mut runtime = RwkvRuntime::new(&loaded.model, loaded.size.precision(), 0).ok()?;
        runtime.read_snapshot(&mut reader, state_len).ok()?;
        Some((replayed, runtime))
    }

    /// Called when the collection closes: keeps the current state for the
    /// next open, and stops any replay thread from installing or writing.
    pub(crate) fn on_close(&mut self) {
        self.replay_generation += 1;
        if self.is_ready() {
            if let (Some(path), Some(size), Some(runtime)) =
                (&self.snapshot_path, self.size(), self.runtime.as_ref())
            {
                if let Some(tmp) = Self::write_snapshot_to_tmp(
                    path,
                    size.weights().sha256,
                    &self.replayed,
                    runtime,
                ) {
                    if std::fs::rename(&tmp, path).is_err() {
                        let _ = std::fs::remove_file(&tmp);
                    }
                }
            }
        }
    }
}

/// Whether `path` holds a snapshot taken with the weights `sha256`, read
/// from its header only. A snapshot of another model is replaced by the next
/// full replay.
fn snapshot_is_for(path: &Path, sha256: &str) -> bool {
    let mut header = vec![0; SNAPSHOT_MAGIC.len() + sha256.len()];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut header))
        .is_ok_and(|_| {
            &header[..SNAPSHOT_MAGIC.len()] == SNAPSHOT_MAGIC
                && &header[SNAPSHOT_MAGIC.len()..] == sha256.as_bytes()
        })
}

fn unique_tmp_path(path: &Path) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    path.with_extension(format!("rwkv.{}.{nanos}.tmp", std::process::id()))
}

/// Writes `bytes` to `path` through a temporary file, so a reader never sees
/// half of it. Failures are ignored: the file only saves work.
fn replace_file(path: &Path, bytes: &[u8]) {
    let tmp = unique_tmp_path(path);
    if std::fs::write(&tmp, bytes).is_ok() && std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// Replays `input` into a fresh runtime off the collection thread, streams its
/// snapshot off-lock, then atomically renames and installs under `shared` only
/// if no newer replay or `on_close` superseded it.
fn spawn_full_replay(
    shared: SharedEngine,
    model: LoadedModel,
    input: ReplayInput,
    generation: u64,
) {
    std::thread::spawn(move || {
        let result = full_replay(&shared, &model, &input, generation);
        match result {
            Ok((runtime, mut replayed)) => {
                replayed.signature = input.signature;
                let snapshot_path = {
                    let engine = lock_or_recover(&shared);
                    if engine.replay_generation != generation {
                        return;
                    }
                    engine.snapshot_path.clone()
                };
                let tmp = snapshot_path.as_deref().and_then(|path| {
                    Engine::write_snapshot_to_tmp(
                        path,
                        model.size.weights().sha256,
                        &replayed,
                        &runtime,
                    )
                });
                let mut engine = lock_or_recover(&shared);
                if engine.replay_generation != generation {
                    if let Some(tmp) = tmp {
                        let _ = std::fs::remove_file(&tmp);
                    }
                    return;
                }
                if let (Some(path), Some(tmp)) = (snapshot_path, tmp) {
                    if std::fs::rename(&tmp, &path).is_err() {
                        let _ = std::fs::remove_file(&tmp);
                    }
                }
                engine.runtime = Some(runtime);
                engine.replayed = replayed;
                engine.clear_scores();
                engine.answers_since_requery = 0;
                engine.status = Status::Ready;
                engine.epoch += 1;
            }
            Err(message) => {
                let mut engine = lock_or_recover(&shared);
                if engine.replay_generation != generation {
                    return;
                }
                engine.fail(message);
            }
        }
    });
}

/// Restores the snapshot off the collection thread. If it cannot be read, it
/// is removed and the engine goes back to not prepared, so the next
/// preparation replays in full.
fn spawn_restore(shared: SharedEngine, model: LoadedModel, path: PathBuf, generation: u64) {
    std::thread::spawn(move || {
        let restored = Engine::read_snapshot(&path, &model);
        let mut engine = lock_or_recover(&shared);
        if engine.replay_generation != generation {
            return;
        }
        match restored {
            Some((replayed, runtime)) => {
                engine.runtime = Some(runtime);
                engine.replayed = replayed;
                engine.clear_scores();
                engine.answers_since_requery = 0;
                engine.status = Status::Ready;
            }
            None => {
                let _ = std::fs::remove_file(&path);
                engine.status = Status::NotPrepared;
            }
        }
        engine.epoch += 1;
    });
}

fn full_replay(
    shared: &SharedEngine,
    loaded: &LoadedModel,
    input: &ReplayInput,
    generation: u64,
) -> std::result::Result<(RwkvRuntime, Replayed), String> {
    let rows = history::select_rows(&input.revlog, &input.mappings);
    let total = rows.len() as u64;
    let mut runtime =
        RwkvRuntime::new(&loaded.model, loaded.size.precision(), 0).map_err(|e| e.to_string())?;
    let mut replayed = Replayed {
        mappings: input.mappings.clone(),
        rollover_hour: input.rollover_hour,
        ..Default::default()
    };
    let mut inputs: Vec<ReviewInput> = Vec::with_capacity(REPLAY_CHUNK);
    for (index, row) in rows.iter().enumerate() {
        let previous = replayed.cards.get(&row.card_id);
        let (review, card) = history::answered_input(row, previous, index as u64, &input.timing);
        replayed.cards.insert(row.card_id, card);
        inputs.push(review);
        if inputs.len() == REPLAY_CHUNK || index + 1 == rows.len() {
            runtime.replay(&inputs, false).map_err(|e| e.to_string())?;
            inputs.clear();
            let mut engine = lock_or_recover(shared);
            if engine.replay_generation != generation {
                return Err("superseded".into());
            }
            engine.status = Status::Preparing {
                done: index as u64 + 1,
                total,
            };
        }
    }
    replayed.rows = total;
    Ok((runtime, replayed))
}

/// When the scheduling day began, in milliseconds like revlog ids.
fn day_start_ms(timing: &SchedTimingToday) -> i64 {
    (timing.next_day_at.0 - 86_400) * 1000
}

/// A card answered today comes back only after [MIN_ELAPSED_SECS] and
/// [MIN_INTERVENING_REVIEWS] other answers.
fn same_day_guard_passes(intervening_reviews: u64, elapsed_secs: i64) -> bool {
    intervening_reviews >= MIN_INTERVENING_REVIEWS && elapsed_secs >= MIN_ELAPSED_SECS
}

/// What [Collection::rwkv_catch_up] found.
enum CatchUp {
    Ready,
    NotReady,
}

impl Collection {
    pub fn rwkv_enabled(&self) -> bool {
        self.get_config_optional::<bool, _>(CONFIG_KEY)
            .unwrap_or(false)
    }

    fn rwkv_snapshot_path(&self) -> PathBuf {
        self.col_path.with_extension("rwkv")
    }

    /// Whether each day's reviews are fixed at the first study of the day.
    pub fn rwkv_daily_list(&self) -> bool {
        self.get_config_optional::<bool, _>(DAILY_LIST_CONFIG_KEY)
            .unwrap_or(false)
    }

    /// Where the day's list is kept. None for an in-memory collection.
    fn rwkv_daily_list_path(&self) -> Option<PathBuf> {
        self.col_path
            .is_file()
            .then(|| self.col_path.with_extension("rwkv-daily"))
    }

    /// The model the collection chose; a sync can change it.
    pub fn rwkv_size(&self) -> ModelSize {
        self.get_config_optional(SIZE_CONFIG_KEY)
            .unwrap_or_default()
    }

    /// Chooses the model. The engine drops a model of another size at once,
    /// so study uses upstream's rule until the app prepares the new one.
    pub fn rwkv_set_size(&mut self, size: ModelSize) -> Result<()> {
        self.set_config_json(SIZE_CONFIG_KEY, &size, false)?;
        lock_or_recover(&self.state.rwkv).forget_other_size(size);
        Ok(())
    }

    /// Whether the switch is on, the chosen size, and the status of that
    /// size's model. An engine still holding another size is not prepared.
    pub fn rwkv_status(&self) -> (bool, ModelSize, Status) {
        let size = self.rwkv_size();
        let engine = lock_or_recover(&self.state.rwkv);
        let status = if engine.size().is_some_and(|loaded| loaded != size) {
            Status::NotPrepared
        } else {
            engine.status.clone()
        };
        (self.rwkv_enabled(), size, status)
    }

    /// Installs the model, then restores the snapshot or starts a full
    /// replay, both in the background. Safe to call again; a ready or
    /// preparing engine of the same size is kept. A model of a size the
    /// collection no longer chose is ignored.
    pub fn rwkv_prepare(&mut self, model: LoadedModel) -> Result<()> {
        let chosen = self.rwkv_size();
        if model.size != chosen {
            return Ok(());
        }
        let shared = self.state.rwkv.clone();
        // An in-memory collection (tests) has no file to keep a snapshot beside.
        let snapshot_path = self.col_path.is_file().then(|| self.rwkv_snapshot_path());
        let mut engine = lock_or_recover(&shared);
        engine.snapshot_path = snapshot_path.clone();
        engine.forget_other_size(chosen);
        if engine.is_ready()
            || (matches!(engine.status, Status::Preparing { .. }) && engine.model.is_some())
        {
            return Ok(());
        }
        engine.model = Some(model.clone());
        engine.failed_at = None;
        let sha256 = model.size.weights().sha256;
        if let Some(path) = snapshot_path.filter(|path| snapshot_is_for(path, sha256)) {
            engine.replay_generation += 1;
            engine.runtime = None;
            engine.status = Status::Preparing { done: 0, total: 0 };
            engine.epoch += 1;
            spawn_restore(shared.clone(), model, path, engine.replay_generation);
            return Ok(());
        }
        let timing = self.timing_today()?;
        self.rwkv_start_full_replay(&shared, &mut engine, &timing)
    }

    fn rwkv_rollover_hour(&self) -> u8 {
        self.rollover_for_current_scheduler().unwrap_or(4)
    }

    fn rwkv_start_full_replay(
        &mut self,
        shared: &SharedEngine,
        engine: &mut Engine,
        timing: &SchedTimingToday,
    ) -> Result<()> {
        let Some(model) = engine.model.clone() else {
            return Ok(());
        };
        let input = ReplayInput {
            revlog: history::read_revlog(self, None)?,
            mappings: Mappings::load(self)?,
            timing: *timing,
            rollover_hour: self.rwkv_rollover_hour(),
            signature: Signature::read(self)?,
        };
        engine.replay_generation += 1;
        engine.runtime = None;
        engine.counts_cache = None;
        engine.status = Status::Preparing {
            done: 0,
            total: input.revlog.len() as u64,
        };
        engine.epoch += 1;
        spawn_full_replay(shared.clone(), model, input, engine.replay_generation);
        Ok(())
    }

    /// Brings a ready engine up to date with the collection.
    fn rwkv_catch_up(
        &mut self,
        shared: &SharedEngine,
        engine: &mut Engine,
        timing: &SchedTimingToday,
    ) -> Result<CatchUp> {
        if !engine.is_ready() {
            return Ok(CatchUp::NotReady);
        }
        if self.rwkv_rollover_hour() != engine.replayed.rollover_hour {
            self.rwkv_start_full_replay(shared, engine, timing)?;
            return Ok(CatchUp::NotReady);
        }
        let signature = Signature::read(self)?;
        if signature == engine.replayed.signature {
            return Ok(CatchUp::Ready);
        }
        if !self.rwkv_apply_changes(engine, &signature, timing)? {
            self.rwkv_start_full_replay(shared, engine, timing)?;
            return Ok(CatchUp::NotReady);
        }
        engine.replayed.signature = signature;
        engine.counts_cache = None;
        Ok(CatchUp::Ready)
    }

    /// Applies changes since the last catch-up incrementally. Returns false
    /// when only a full replay gives the right state.
    fn rwkv_apply_changes(
        &mut self,
        engine: &mut Engine,
        signature: &Signature,
        timing: &SchedTimingToday,
    ) -> Result<bool> {
        let old = engine.replayed.signature;

        // Presets: compare whenever deck preset hash changed.
        if signature.decks_hash != old.decks_hash {
            let deck_presets = Mappings::load_deck_presets(self)?;
            engine.replayed.mappings.deck_presets = deck_presets;
            let mappings = &engine.replayed.mappings;
            if engine
                .replayed
                .cards
                .values()
                .any(|h| mappings.preset_for_deck(h.home_deck_id) != h.preset_id)
            {
                return Ok(false);
            }
        }

        // Cards. A sync, a deletion, a count/checksum change, or a lower
        // modification time compares every card; otherwise local changes are
        // found by modification time.
        if signature.last_sync != old.last_sync
            || signature.graves_count != old.graves_count
            || signature.cards_count != old.cards_count
            || signature.cards_checksum != old.cards_checksum
            || signature.cards_max_mod < old.cards_max_mod
            || signature.revlog_count < old.revlog_count
            || signature.revlog_max_id < old.revlog_max_id
        {
            let cards = Mappings::load_cards(self)?;
            for (card, history) in &engine.replayed.cards {
                match cards.get(card) {
                    Some(&(note, deck))
                        if note == history.note_id && deck == history.home_deck_id => {}
                    _ => return Ok(false),
                }
            }
            engine.replayed.mappings.cards = cards;
        } else if signature.cards_max_mod != old.cards_max_mod {
            let changed: Vec<(i64, i64, i64)> = self
                .storage
                .db
                .prepare(
                    "select id, nid, case when odid != 0 then odid else did end from cards where mod > ?",
                )?
                .query_map([old.cards_max_mod], |row| {
                    Ok((row.get(0)?, row.get(1)?, row.get(2)?))
                })?
                .collect::<std::result::Result<_, _>>()?;
            for (card, note, deck) in changed {
                if let Some(history) = engine.replayed.cards.get(&card) {
                    if history.note_id != note || history.home_deck_id != deck {
                        return Ok(false);
                    }
                }
                engine.replayed.mappings.cards.insert(card, (note, deck));
            }
        }

        // Revlog rows removed: only an undo of the newest journal entries can
        // be followed.
        let mut known_count = old.revlog_count;
        let mut known_max = old.revlog_max_id;
        if signature.revlog_max_id < known_max || signature.revlog_count < known_count {
            if engine.replayed.journal.is_empty() {
                return Ok(false);
            }
            let ids = engine
                .replayed
                .journal
                .iter()
                .map(|e| e.review_id.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let present: HashSet<i64> = self
                .storage
                .db
                .prepare(&format!("select id from revlog where id in ({ids})"))?
                .query_map([], |row| row.get(0))?
                .collect::<std::result::Result<_, _>>()?;
            while let Some(entry) = engine.replayed.journal.last().cloned() {
                if present.contains(&entry.review_id) {
                    break;
                }
                if !engine.undo_newest(entry.review_id) {
                    return Ok(false);
                }
                known_count -= 1;
            }
            if engine
                .replayed
                .journal
                .iter()
                .any(|e| !present.contains(&e.review_id))
            {
                return Ok(false);
            }
            known_max = self.storage.db.query_row(
                "select coalesce(max(id), 0) from revlog where id <= ?",
                [known_max],
                |row| row.get(0),
            )?;
        }

        // New rows: only rows newer than everything replayed can be appended.
        let new_rows = history::read_revlog(self, Some(known_max))?;
        if known_count + new_rows.len() as u64 != signature.revlog_count {
            // Rows older than the newest replayed one arrived (a sync).
            return Ok(false);
        }
        for row in new_rows {
            if row.is_forget_marker() && engine.replayed.cards.contains_key(&row.card_id) {
                return Ok(false);
            }
            let mapping = engine.replayed.mappings.cards.get(&row.card_id).copied();
            let (Some((note_id, home_deck_id)), true) = (mapping, row.is_replayable()) else {
                engine.push_journal(JournalEntry {
                    review_id: row.id,
                    appended: None,
                });
                continue;
            };
            let previous_kind = engine.replayed.cards.get(&row.card_id).map(|h| h.last_kind);
            // A new learning sequence drops the card's earlier reviews.
            if row.kind == 0 && previous_kind.is_some_and(|kind| kind != 0) {
                return Ok(false);
            }
            let kept = KeptRow {
                review_id: row.id,
                card_id: row.card_id,
                note_id,
                home_deck_id,
                preset_id: engine.replayed.mappings.preset_for_deck(home_deck_id),
                ease: row.ease,
                duration_millis: row.duration_millis,
                review_kind: row.kind,
                is_learning_start: row.kind == 0 && previous_kind.is_none(),
            };
            if !engine.append(&kept, timing) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Runs `func` with the engine when RWKV scheduling is on and the engine
    /// is ready and current. Returns None otherwise, and the caller uses
    /// upstream's rule.
    fn with_ready_rwkv<T>(
        &mut self,
        func: impl FnOnce(&mut Self, &mut Engine, &SchedTimingToday) -> Result<T>,
    ) -> Result<Option<T>> {
        if !self.rwkv_enabled() {
            return Ok(None);
        }
        let shared = self.state.rwkv.clone();
        let chosen = self.rwkv_size();
        let needs_preparing = shared.try_lock().is_ok_and(|mut engine| {
            // A sync can bring another device's choice.
            engine.forget_other_size(chosen);
            match engine.status {
                Status::NotPrepared => true,
                Status::Failed(_) => engine
                    .failed_at
                    .is_none_or(|at| at.elapsed() >= RETRY_FAILED_AFTER),
                _ => false,
            }
        });
        if needs_preparing {
            if let Some(model) = loaded_model(chosen) {
                self.rwkv_prepare(model)?;
            }
        }
        // A replay thread holds the lock only briefly; if it is held, the
        // caller falls back rather than wait.
        let Ok(mut engine) = shared.try_lock() else {
            return Ok(None);
        };
        // The first try_lock may have failed while a thread of the old size
        // held the engine.
        engine.forget_other_size(chosen);
        let timing = self.timing_today()?;
        match self.rwkv_catch_up(&shared, &mut engine, &timing) {
            Ok(CatchUp::Ready) => {}
            Ok(CatchUp::NotReady) => return Ok(None),
            Err(err) => {
                engine.fail(err.to_string());
                return Ok(None);
            }
        }
        match func(self, &mut engine, &timing) {
            Ok(value) => Ok(Some(value)),
            Err(err) => {
                engine.fail(err.to_string());
                Ok(None)
            }
        }
    }

    /// The epoch the queues must be built under; differs from the one stored
    /// with the queues after the engine became ready or replayed, or the
    /// daily list was switched. None while a replay thread holds the engine,
    /// so callers keep what they have.
    pub(crate) fn rwkv_epoch(&self) -> Option<u64> {
        if !self.rwkv_enabled() {
            return Some(0);
        }
        let daily = u64::from(self.rwkv_daily_list());
        self.state
            .rwkv
            .try_lock()
            .ok()
            .map(|engine| engine.epoch * 2 + daily)
    }

    /// The review cards in their home deck that the RWKV rule queues today,
    /// lowest predicted recall first. `active_only` limits them to the
    /// active decks of the current queue build. None when RWKV is off or not
    /// ready.
    pub(crate) fn rwkv_due_review_cards(
        &mut self,
        active_only: bool,
    ) -> Result<Option<Vec<RwkvDueCard>>> {
        self.with_ready_rwkv(|col, engine, timing| {
            col.rwkv_select(engine, timing, active_only)
                .map(|(due, _)| due)
        })
    }

    /// Returns `(due_cards, next_same_day_unlock_secs)`.
    fn rwkv_select(
        &mut self,
        engine: &mut Engine,
        timing: &SchedTimingToday,
        active_only: bool,
    ) -> Result<(Vec<RwkvDueCard>, Option<i64>)> {
        let decks = self.storage.get_decks_map()?;
        let configs = self.storage.get_deck_config_map()?;
        let (retentions_hash, max_target) = retentions_hash_and_max(&decks, &configs);

        let candidates = self.rwkv_candidates(active_only)?;
        let daily_path = self.rwkv_daily_list_path();
        if !self.rwkv_daily_list() {
            engine.daily = None;
            if let Some(path) = daily_path.filter(|path| path.exists()) {
                let _ = std::fs::remove_file(path);
            }
            return self.rwkv_score(
                engine, timing, candidates, true, &decks, &configs, max_target,
            );
        }

        let today = timing.days_elapsed as i64;
        let size = engine.size().or_invalid("RWKV model missing")?;
        if !engine
            .daily
            .as_ref()
            .is_some_and(|list| list.is_for(today, size, retentions_hash))
        {
            let kept = daily_path
                .as_deref()
                .and_then(DailyList::read)
                .filter(|list| list.is_for(today, size, retentions_hash));
            let list = match kept {
                Some(list) => list,
                None => {
                    // The list covers every deck, so studying one deck first
                    // fixes the other decks' reviews too.
                    let every = if active_only {
                        self.rwkv_candidates(false)?
                    } else {
                        candidates.clone()
                    };
                    let (due, _) = self
                        .rwkv_score(engine, timing, every, false, &decks, &configs, max_target)?;
                    let list = DailyList {
                        day: today,
                        size,
                        retentions_hash,
                        cards: due
                            .iter()
                            .map(|c| DailyCard {
                                id: c.card.id.0,
                                r: c.retrievability.is_finite().then_some(c.retrievability),
                            })
                            .collect(),
                    };
                    if let Some(path) = &daily_path {
                        list.write(path);
                    }
                    list
                }
            };
            engine.daily = Some(list);
        }

        // Cards leave the list once answered, or once no longer review cards
        // in their home deck (and the active decks, with `active_only`).
        let day_start_ms = day_start_ms(timing);
        let mut by_id: HashMap<i64, DueCard> =
            candidates.into_iter().map(|c| (c.id.0, c)).collect();
        let list = engine.daily.as_ref().or_invalid("RWKV daily list")?;
        let due = list
            .cards
            .iter()
            .filter_map(|entry| {
                let card = by_id.remove(&entry.id)?;
                let answered_today = engine
                    .replayed
                    .cards
                    .get(&entry.id)
                    .is_some_and(|last| last.last_review_id >= day_start_ms);
                (!answered_today).then_some(RwkvDueCard {
                    card,
                    retrievability: entry.r.unwrap_or(f32::NAN),
                })
            })
            .collect();
        Ok((due, None))
    }

    /// The review cards in their home deck, limited to the active decks of
    /// the current queue build with `active_only`.
    fn rwkv_candidates(&self, active_only: bool) -> Result<Vec<DueCard>> {
        let sql = format!(
            "select id, nid, due, mod, did, odid, reps from cards where queue = {} and odid = 0 {}",
            CardQueue::Review as i8,
            if active_only {
                "and did in (select id from active_decks)"
            } else {
                ""
            }
        );
        let candidates: Vec<DueCard> = self
            .storage
            .db
            .prepare(&sql)?
            .query_map([], |row| {
                Ok(DueCard {
                    id: row.get(0)?,
                    note_id: row.get(1)?,
                    due: row.get(2).ok().unwrap_or_default(),
                    mtime: row.get(3)?,
                    current_deck_id: row.get(4)?,
                    original_deck_id: row.get(5)?,
                    reps: row.get(6)?,
                    kind: DueCardKind::Review,
                })
            })?
            .collect::<std::result::Result<_, _>>()?;
        Ok(candidates)
    }

    /// The `candidates` the RWKV rule queues today, lowest predicted recall
    /// first. A card answered today comes back through the same-day guard
    /// with `same_day`, and not at all without it.
    #[allow(clippy::too_many_arguments)]
    fn rwkv_score(
        &mut self,
        engine: &mut Engine,
        timing: &SchedTimingToday,
        candidates: Vec<DueCard>,
        same_day: bool,
        decks: &HashMap<DeckId, Deck>,
        configs: &HashMap<DeckConfigId, DeckConfig>,
        max_target: f32,
    ) -> Result<(Vec<RwkvDueCard>, Option<i64>)> {
        let target_for = |deck_id: DeckId| -> f32 {
            decks
                .get(&deck_id)
                .and_then(|deck| {
                    let config = configs.get(&deck.config_id()?)?;
                    Some(deck.effective_desired_retention(config))
                })
                .unwrap_or(0.9)
        };

        if engine.answers_since_requery >= REQUERY_EVERY_ANSWERS {
            engine.evict_frontier_scores(max_target);
            engine.answers_since_requery = 0;
        }
        let today = timing.days_elapsed as i64;
        let day_start_ms = day_start_ms(timing);
        let end_of_day_ms = timing.next_day_at.0 * 1000 - 1;
        let now_ms = timing.now.0 * 1000;
        let min_day = engine
            .runtime
            .as_ref()
            .and_then(RwkvRuntime::last_day_offset);

        let mut due = Vec::new();
        let mut end_of_day_queries: Vec<(DueCard, ReviewInput, CardHistory)> = Vec::new();
        let mut now_queries: Vec<(DueCard, ReviewInput)> = Vec::new();
        let mut valid_before_secs: Option<i64> = None;

        for card in candidates {
            let Some(last) = engine.replayed.cards.get(&card.id.0).copied() else {
                // No replayable history: the model cannot score it, so the
                // stored due date decides, as upstream would.
                if card.due <= today as i32 {
                    due.push(RwkvDueCard {
                        card,
                        retrievability: f32::NAN,
                    });
                }
                continue;
            };
            if last.last_review_id >= day_start_ms {
                if !same_day {
                    continue;
                }
                let intervening = engine.replayed.rows.saturating_sub(last.last_index + 1);
                let elapsed = (now_ms - last.last_review_id) / 1000;
                if !same_day_guard_passes(intervening, elapsed) {
                    if intervening >= MIN_INTERVENING_REVIEWS {
                        let unlock_at = last.last_review_id / 1000 + MIN_ELAPSED_SECS;
                        valid_before_secs = Some(match valid_before_secs {
                            Some(prev) => prev.min(unlock_at),
                            None => unlock_at,
                        });
                    }
                    continue;
                }
                // Live same-day query depends on `now_ms`, so expire counts cache immediately.
                valid_before_secs = Some(timing.now.0);
                now_queries.push((
                    card,
                    history::query_input(card.id.0, &last, today, now_ms, min_day),
                ));
            } else {
                match engine.scores.get(&card.id.0) {
                    Some(score)
                        if score.day == today && score.last_review_id == last.last_review_id =>
                    {
                        if score.r <= target_for(card.current_deck_id) {
                            due.push(RwkvDueCard {
                                card,
                                retrievability: score.r,
                            });
                        }
                    }
                    _ => end_of_day_queries.push((
                        card,
                        history::query_input(card.id.0, &last, today, end_of_day_ms, min_day),
                        last,
                    )),
                }
            }
        }

        let now_gen = engine.replayed.rows;
        if !end_of_day_queries.is_empty() {
            let inputs: Vec<_> = end_of_day_queries.iter().map(|q| q.1.clone()).collect();
            let scores = engine
                .runtime
                .as_mut()
                .or_invalid("RWKV runtime missing")?
                .query(&inputs)
                .or_invalid("RWKV query")?;
            for ((card, _, last), r) in end_of_day_queries.into_iter().zip(scores) {
                if !r.is_finite() {
                    continue;
                }
                engine.insert_score(
                    card.id.0,
                    Score {
                        day: today,
                        last_review_id: last.last_review_id,
                        note_id: last.note_id,
                        r,
                        gen: now_gen,
                    },
                );
                if r <= target_for(card.current_deck_id) {
                    due.push(RwkvDueCard {
                        card,
                        retrievability: r,
                    });
                }
            }
        }
        if !now_queries.is_empty() {
            let inputs: Vec<_> = now_queries.iter().map(|q| q.1.clone()).collect();
            let scores = engine
                .runtime
                .as_mut()
                .or_invalid("RWKV runtime missing")?
                .query(&inputs)
                .or_invalid("RWKV query")?;
            for ((card, _), r) in now_queries.into_iter().zip(scores) {
                if r.is_finite() && r <= target_for(card.current_deck_id) {
                    due.push(RwkvDueCard {
                        card,
                        retrievability: r,
                    });
                }
            }
        }
        // Lowest recall first. Cards the model could not score sort last.
        due.sort_by(|a, b| {
            let key = |c: &RwkvDueCard| {
                if c.retrievability.is_finite() {
                    c.retrievability
                } else {
                    f32::INFINITY
                }
            };
            key(a).total_cmp(&key(b)).then(a.card.id.cmp(&b.card.id))
        });
        Ok((due, valid_before_secs))
    }

    /// Review counts per home deck under the RWKV rule, for the deck list.
    /// Cached against `(epoch, signature, today, daily_list, retentions_hash)`
    /// and exact same-day unlock timestamp so repeated deck-tree reads are O(1).
    pub(crate) fn rwkv_review_counts_by_deck(&mut self) -> Result<Option<HashMap<DeckId, u32>>> {
        self.with_ready_rwkv(|col, engine, timing| {
            let decks = col.storage.get_decks_map()?;
            let configs = col.storage.get_deck_config_map()?;
            let (retentions_hash, _) = retentions_hash_and_max(&decks, &configs);
            let key = CountsCacheKey {
                epoch: engine.epoch,
                signature: engine.replayed.signature,
                today: timing.days_elapsed as i64,
                daily_list: col.rwkv_daily_list(),
                retentions_hash,
            };
            if let Some(cached) = &engine.counts_cache {
                if cached.key == key
                    && cached
                        .valid_before_secs
                        .is_none_or(|deadline| timing.now.0 < deadline)
                {
                    return Ok(cached.counts.clone());
                }
            }
            let (cards, valid_before_secs) = col.rwkv_select(engine, timing, false)?;
            let mut counts = HashMap::new();
            for c in cards {
                *counts.entry(c.card.current_deck_id).or_insert(0) += 1;
            }
            if valid_before_secs.is_none_or(|deadline| timing.now.0 < deadline) {
                engine.counts_cache = Some(CountsCache {
                    key,
                    valid_before_secs,
                    counts: counts.clone(),
                });
            } else {
                engine.counts_cache = None;
            }
            Ok(counts)
        })
    }
}

#[cfg(test)]
mod test;
